#include "platform/win32_app.hpp"
#include "platform/editor_scale.hpp"
#include "platform/editor_shell_assets.h"
#include "platform/editor_window_messages.hpp"
#include "platform/inline_color_dialog.hpp"
#include "platform/inline_dropdown_popup.hpp"
#include "platform/single_instance.hpp"
#include "platform/stock_context_menu.hpp"
#include "platform/stock_icon_painter.hpp"
#include "platform/update_gate.hpp"
#include "platform/windows_wheel_delta.hpp"
#include <commctrl.h>
#include <dwmapi.h>

#include "core/app_log.hpp"
#include "core/app_version.hpp"
#include "core/backend_json.hpp"
#include "core/clipboard_image.hpp"
#include "core/path_field_display.hpp"
#include "core/sample_chain.hpp"
#include "core/editor_chain.hpp"
#include "core/save_file.hpp"
#include "core/viewer_keys.hpp"
#include "preview/wic_decoder.hpp"
#include "render/inline_node_fields.hpp"
#include "update/build_stamp.hpp"
#include "update/install_files.hpp"
#include "update/open_programs.hpp"
#include "update/release_source.hpp"
#include "update/update_choices.hpp"
#include "render/note_node.hpp"
#include "render/startup_splash.hpp"
#include "render/stock_icons.hpp"

#include <commdlg.h>
#include <windowsx.h>
#include <winreg.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <random>
#include <system_error>
#include <thread>
#include <iterator>
#include <type_traits>
#include <utility>

#include <limits>
#include <unordered_set>
#include <vector>

namespace cn::app {
namespace {

static_assert(
    kStockCmdSettings == kEditorShellSettingsCommand,
    "Reserved Settings WM_COMMAND ID (7202) must stay aligned between EditorShell and stock commands"
);

constexpr char kEditorZoomStorageKey[] = "nativeEditorZoomLevel";
constexpr char kSelectorCollapsedStorageKey[] = "nodeSelectorCollapsed";
constexpr int kMainWindowMinWidth = 720;
constexpr int kMainWindowMinHeight = 640;

void set_canvas_grab_cursor(bool grabbing) noexcept {
    const auto id = grabbing ? IDC_CANVAS_GRABBING : IDC_CANVAS_GRAB;
    const HCURSOR cursor = ::LoadCursorW(::GetModuleHandleW(nullptr), MAKEINTRESOURCEW(id));
    ::SetCursor(cursor ? cursor : ::LoadCursorW(nullptr, IDC_HAND));
}

std::array<double, 4> viewport_export_graph_bounds(const GraphSceneGeometry& geometry) noexcept {
    return {geometry.bounds_min_x(), geometry.bounds_min_y(), geometry.bounds_max_x(), geometry.bounds_max_y()};
}

bool is_editor_zoom_command(UINT id) noexcept {
    return id == kStockCmdViewResetZoom || id == kStockCmdViewZoomIn || id == kStockCmdViewZoomOut;
}

bool is_inline_image_output(const NodeSchema* schema, int output_id) noexcept {
    const auto* output = schema ? schema->find_output(output_id) : nullptr;
    return output && output->kind == "large-image";
}

std::string comparison_image_caption(const NodeSchema* schema, const NodeRecord* node, int id, char side) {
    std::string caption(1, side);
    caption += " \u00b7 ";
    const auto* input = schema ? schema->find_input(id) : nullptr;
    if (node && input && is_nameable_image_input(*schema, id)) {
        caption += generic_input_label(*schema, *node, *input);
    } else {
        caption += "Image " + std::to_string(id + 1);
    }
    return caption;
}

preview::PaneRect contain_preview(
    const preview::PaneRect& area, uint32_t source_width, uint32_t source_height, float limit
) {
    if (!area.valid() || source_width == 0u || source_height == 0u) return {};
    const float sw = static_cast<float>(source_width);
    const float sh = static_cast<float>(source_height);
    const float scale = std::min({area.width() / sw, area.height() / sh, limit});
    const float w = sw * scale;
    const float h = sh * scale;
    return {area.center_x() - w * 0.5f, area.center_y() - h * 0.5f,
        area.center_x() + w * 0.5f, area.center_y() + h * 0.5f};
}

ScenePreviewDraw preview_texture_draw(
    uint32_t slot, uint64_t generation, const preview::PreviewTextureMetadata& texture,
    const preview::PaneRect& pane, const preview::PaneRect& picture, const preview::PaneRect& clip,
    preview::PreviewBackdrop backdrop, bool inline_card, float projected_zoom, float logical_zoom,
    float inline_width_px, float opacity
) {
    preview::PreviewDrawParams draw{};
    draw.pane_rect = pane;
    draw.image_rect = picture;
    draw.scissor_rect = clip;
    draw.backdrop = backdrop;
    draw.image_has_alpha = texture.has_alpha;
    draw.nearest_filter = inline_card
        ? preview::inline_preview_is_pixelated(inline_width_px, texture.texture_width, logical_zoom)
        : picture.width() >= 2.0f * static_cast<float>(texture.texture_width);
    draw.layer = inline_card ? preview::PreviewLayer::InsideCanvasCard : preview::PreviewLayer::AboveCanvasBelowChrome;
    draw.corner_radius_px = inline_card ? 6.0f * projected_zoom : 0.0f;
    draw.opacity = opacity;
    return {slot, generation, draw};
}

bool provisional_superseded_by_committed(
    const preview::PreviewProducerIdentity& provisional,
    const preview::PreviewProducerIdentity& committed
) noexcept {
    if (provisional.document_revision < committed.document_revision) return true;
    if (provisional.document_revision != committed.document_revision
        || provisional.node_id != committed.node_id
        || provisional.output_id != committed.output_id) {
        return false;
    }
    if (provisional.run_revision != 0u && committed.run_revision != 0u
        && provisional.run_revision < committed.run_revision) {
        return true;
    }
    if (!provisional.preview_handle.empty() && provisional.same_output(committed)) {
        return true;
    }
    return false;
}

std::pair<uint32_t, uint32_t> effective_inline_source_dims(
    const preview::InlinePreviewFrame& frame,
    bool use_provisional
) noexcept {
    if (frame.source_width > 0u && frame.source_height > 0u) {
        return {frame.source_width, frame.source_height};
    }
    if (use_provisional && frame.provisional_texture.valid) {
        if (frame.provisional_texture.source_width > 0u && frame.provisional_texture.source_height > 0u) {
            return {frame.provisional_texture.source_width, frame.provisional_texture.source_height};
        }
        if (frame.provisional_texture.texture_width > 0u && frame.provisional_texture.texture_height > 0u) {
            return {frame.provisional_texture.texture_width, frame.provisional_texture.texture_height};
        }
    }
    if (frame.texture.valid) {
        if (frame.texture.source_width > 0u && frame.texture.source_height > 0u) {
            return {frame.texture.source_width, frame.texture.source_height};
        }
        if (frame.texture.texture_width > 0u && frame.texture.texture_height > 0u) {
            return {frame.texture.texture_width, frame.texture.texture_height};
        }
    }
    return {frame.source_width, frame.source_height};
}

// Strictly disjoint Win32 timer IDs (InlineNodeEditor uses 0x73E0; other platform helpers use 0x7413..0x7416).
constexpr UINT_PTR kTimerSettingsSave = 0x7410;
constexpr UINT_PTR kTimerChainAnim    = 0x7411;
constexpr UINT_PTR kTimerSplashAnim   = 0x7417;
constexpr UINT_PTR kTimerViewportZoomDeadline = 0x7419;
constexpr UINT_PTR kTimerNoteWheel    = 0x741A;
constexpr UINT_PTR kTimerNodeProgress = 0x741B;
constexpr UINT_PTR kTimerMaximizedViewerMotion = 0x741C;
constexpr UINT_PTR kTimerNodeSelection = 0x741D;
constexpr UINT_PTR kTimerControlMotion = 0x741E;
constexpr UINT_PTR kTimerUpdateCheck = 0x7434;
constexpr UINT_PTR kTimerFeatureRefresh = 0x7435;
constexpr auto kWheelDetentDuration = std::chrono::milliseconds(72);
constexpr auto kCanvasDoubleClickDuration = std::chrono::milliseconds(250);
constexpr auto kWheelBurstIdle = std::chrono::milliseconds(150);
constexpr UINT kSettingsSaveDebounceMs = 350;
constexpr auto kSurfaceReleaseTimeout = std::chrono::seconds(5);
// Stock CustomEdge.scss (0.5s steps(5)) and ValidityIndicator.tsx (1.2s steps(12))
// both advance at 10 steps/sec (100 ms per discrete step).
constexpr UINT kChainAnimIntervalMs    = 100;
// Stock global.scss logo-dashdraw (0.5s linear infinite) animated smoothly while splash is visible.
constexpr UINT kSplashAnimIntervalMs   = 33;

bool detect_windows_light_theme() noexcept {
    using RegGetValueWFn = LSTATUS(WINAPI*)(HKEY, LPCWSTR, LPCWSTR, DWORD, LPDWORD, PVOID, LPDWORD);
    bool loaded_here = false;
    HMODULE advapi = ::GetModuleHandleW(L"advapi32.dll");
    if (!advapi) {
        advapi = ::LoadLibraryW(L"advapi32.dll");
        loaded_here = (advapi != nullptr);
    }
    bool prefers_light = false;
    if (advapi) {
        const auto fn = reinterpret_cast<RegGetValueWFn>(
            reinterpret_cast<uintptr_t>(::GetProcAddress(advapi, "RegGetValueW"))
        );
        if (fn) {
            DWORD val = 0;
            DWORD sz = sizeof(val);
            const LSTATUS st = fn(
                HKEY_CURRENT_USER,
                L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                L"AppsUseLightTheme",
                RRF_RT_REG_DWORD,
                nullptr,
                &val,
                &sz
            );
            if (st == ERROR_SUCCESS) {
                prefers_light = (val != 0);
            }
        }
        if (loaded_here) {
            ::FreeLibrary(advapi);
        }
    }
    return prefers_light;
}

COLORREF to_colorref(RgbaColor c) noexcept {
    return RGB(c.r8(), c.g8(), c.b8());
}

EditorShellTheme make_editor_shell_theme(const ThemePalette& theme) noexcept {
    EditorShellTheme st{};
    st.window_bg = to_colorref(theme.window_bg);
    st.header_bg = to_colorref(theme.header_bg);
    st.node_selector_bg = to_colorref(theme.node_selector_bg);
    st.selector_node_bg = to_colorref(theme.selector_node_bg);
    st.selector_icon = to_colorref(theme.selector_icon);
    st.selector_icon_opacity = static_cast<BYTE>(std::lround(theme.selector_icon.a * 255.0f));
    st.pane_icon = to_colorref(theme.pane_icon);
    st.input_bg = to_colorref(theme.input_bg);
    st.bg_700 = to_colorref(theme.bg_700);
    st.fg_000 = to_colorref(theme.fg_000);
    st.fg_300 = to_colorref(theme.fg_300);
    st.body_ink = theme.is_light ? to_colorref(theme.shade_800) : RGB(255, 255, 255);
    st.neutral_100 = to_colorref(theme.shade_100);
    st.neutral_200 = to_colorref(theme.shade_200);
    st.neutral_300 = to_colorref(theme.shade_300);
    st.neutral_500 = to_colorref(theme.shade_500);
    st.neutral_700 = to_colorref(theme.shade_700);
    st.neutral_750 = to_colorref(theme.shade_750);
    st.neutral_900 = to_colorref(theme.shade_900);
    st.divider = to_colorref(theme.divider);
    st.subheading = to_colorref(theme.is_light ? theme.shade_500 : theme.shade_400);
    st.accent = to_colorref(theme.accent);
    st.is_light = theme.is_light;
    st.tooltip_bg = theme.is_light ? RGB(45, 55, 72) : RGB(203, 213, 224);
    st.tooltip_fg = theme.is_light ? RGB(255, 255, 255) : RGB(23, 25, 35);
    st.menu_bg = theme.is_light ? RGB(255, 255, 255) : to_colorref(theme.bg_700);
    st.menu_hover_bg = to_colorref(theme.is_light ? theme.shade_100 : theme.bg_600);
    st.menu_fg = to_colorref(theme.is_light ? theme.shade_800 : theme.fg_000);
    st.menu_border = to_colorref(theme.is_light ? theme.shade_200 : theme.divider);
    st.muted_icon = to_colorref(theme.shade_500);
    st.header_icon = theme.is_light ? to_colorref(theme.shade_800) : RGB(255, 255, 255);
    st.node_preview_bg = to_colorref(theme.node_bg_color);
    st.node_valid_bg = to_colorref(theme.node_valid_bg);
    st.node_valid_fg = to_colorref(theme.node_valid_fg);
    st.node_invalid_bg = to_colorref(theme.node_invalid_bg);
    st.node_invalid_fg = to_colorref(theme.node_invalid_fg);
    return st;
}

void apply_dwm_titlebar_theme(HWND hwnd, bool light, bool high_contrast) noexcept {
    if (!hwnd) return;
    const BOOL dark_title = !light && !high_contrast;
    ::DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark_title, sizeof(dark_title));
    const COLORREF caption_color = high_contrast ? DWMWA_COLOR_DEFAULT
        : light ? RGB(240, 240, 240) : RGB(31, 31, 31);
    const COLORREF caption_text = high_contrast ? DWMWA_COLOR_DEFAULT
        : light ? RGB(17, 24, 39) : RGB(248, 249, 250);
    ::DwmSetWindowAttribute(hwnd, DWMWA_CAPTION_COLOR, &caption_color, sizeof(caption_color));
    ::DwmSetWindowAttribute(hwnd, DWMWA_TEXT_COLOR, &caption_text, sizeof(caption_text));
}

// The Windows build number from ntdll's RtlGetVersion, which no compatibility manifest masks; 0 before Windows 10.
ULONG windows10_build() noexcept {
    using RtlGetVersionFn = LONG(WINAPI*)(RTL_OSVERSIONINFOW*);
    const HMODULE ntdll = ::GetModuleHandleW(L"ntdll.dll");
    if (!ntdll) return 0;
    const auto get_version = reinterpret_cast<RtlGetVersionFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(ntdll, "RtlGetVersion"))
    );
    RTL_OSVERSIONINFOW version{};
    version.dwOSVersionInfoSize = sizeof(version);
    if (!get_version || get_version(&version) != 0 || version.dwMajorVersion < 10) return 0;
    return version.dwBuildNumber;
}

// Windows 11 (build 22000) rounds a popup menu window (class #32768) when the compositor is asked to; Windows 10
// has no such attribute. The menu loop creates its popups, the menu bar's and their submenus, on this thread.
void round_menu_windows() noexcept {
    if (windows10_build() < 22000) return;
    ::EnumThreadWindows(::GetCurrentThreadId(), [](HWND window, LPARAM) -> BOOL {
        wchar_t class_name[16]{};
        if (::GetClassNameW(window, class_name, 16) != 0 && std::wcscmp(class_name, L"#32768") == 0) {
            const DWM_WINDOW_CORNER_PREFERENCE corner = DWMWCP_ROUND;
            ::DwmSetWindowAttribute(window, DWMWA_WINDOW_CORNER_PREFERENCE, &corner, sizeof(corner));
        }
        return TRUE;
    }, 0);
}

// Chromium's NativeThemeWin dark-mode switch: uxtheme's SetPreferredAppMode (ordinal 135) and FlushMenuThemes
// (ordinal 136), present from Windows 10 1903 (build 18362), give the process's popup menus the system's dark or
// light menu theme. Older systems keep the classic menus.
void apply_preferred_menu_mode(bool dark) noexcept {
    using SetPreferredAppModeFn = int(WINAPI*)(int);
    using FlushMenuThemesFn = void(WINAPI*)();
    constexpr int kForceDark = 2;
    constexpr int kForceLight = 3;
    if (windows10_build() < 18362) return;
    HMODULE uxtheme = ::GetModuleHandleW(L"uxtheme.dll");
    if (!uxtheme) uxtheme = ::LoadLibraryW(L"uxtheme.dll");
    if (!uxtheme) return;
    const auto set_preferred_app_mode = reinterpret_cast<SetPreferredAppModeFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(uxtheme, MAKEINTRESOURCEA(135)))
    );
    const auto flush_menu_themes = reinterpret_cast<FlushMenuThemesFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(uxtheme, MAKEINTRESOURCEA(136)))
    );
    if (!set_preferred_app_mode || !flush_menu_themes) return;
    set_preferred_app_mode(dark ? kForceDark : kForceLight);
    flush_menu_themes();
}

preview::PreviewBackdrop preview_backdrop_from_setting(std::string_view bg) noexcept {
    if (bg == "white") return preview::PreviewBackdrop::White;
    if (bg == "black") return preview::PreviewBackdrop::Black;
    return preview::PreviewBackdrop::Theme;
}

std::string setting_from_preview_backdrop(preview::PreviewBackdrop backdrop) {
    switch (backdrop) {
        case preview::PreviewBackdrop::White: return "white";
        case preview::PreviewBackdrop::Black: return "black";
        case preview::PreviewBackdrop::Theme:
        case preview::PreviewBackdrop::Checker:
        case preview::PreviewBackdrop::DarkChecker:
        case preview::PreviewBackdrop::Transparent:
            return "theme";
    }
    return "theme";
}

std::wstring quote_windows_cmdline_arg(std::wstring_view arg) {
    if (arg.empty()) {
        return L"\"\"";
    }
    const bool needs_quotes = (arg.find_first_of(L" \t\n\v\"") != std::wstring_view::npos);
    if (!needs_quotes) {
        return std::wstring(arg);
    }
    std::wstring out;
    out.reserve(arg.size() + 4u);
    out.push_back(L'"');
    size_t backslashes = 0;
    for (wchar_t ch : arg) {
        if (ch == L'\\') {
            ++backslashes;
        } else if (ch == L'"') {
            out.append(backslashes * 2u + 1u, L'\\');
            out.push_back(L'"');
            backslashes = 0;
        } else {
            if (backslashes > 0) {
                out.append(backslashes, L'\\');
                backslashes = 0;
            }
            out.push_back(ch);
        }
    }
    if (backslashes > 0) {
        out.append(backslashes * 2u, L'\\');
    }
    out.push_back(L'"');
    return out;
}

std::wstring format_win32_error_wide(DWORD err) {
    if (err == ERROR_SUCCESS) {
        return L"Unknown Windows error";
    }
    wchar_t* buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD len = ::FormatMessageW(
        flags, nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPWSTR>(&buf), 0, nullptr
    );
    if (len == 0 || !buf) {
        return L"Windows error " + std::to_wstring(err);
    }
    std::wstring text(buf, len);
    ::LocalFree(buf);
    while (!text.empty() && (text.back() == L'\r' || text.back() == L'\n' || text.back() == L' ')) {
        text.pop_back();
    }
    return text + L" (error " + std::to_wstring(err) + L")";
}

enum ContextMenuId : UINT {
    // Context menu ephemeral command IDs (disjoint from StockCommandId and kStockCmdSettings = 7202)
    kCtxNodeAddHere = 7002,
    kCtxEdgeDisconnect = 7010,
    kCtxPreviewOutputBase = 7100, // 7100 + index into available_outputs
};

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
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

bool same_path_key(const std::filesystem::path& a, const std::filesystem::path& b) noexcept {
    if (a.empty() || b.empty()) return false;
    const std::wstring na = a.lexically_normal().native();
    const std::wstring nb = b.lexically_normal().native();
    return ::CompareStringOrdinal(
        na.c_str(), static_cast<int>(na.size()),
        nb.c_str(), static_cast<int>(nb.size()),
        TRUE
    ) == CSTR_EQUAL;
}

std::filesystem::path canonical_save_path_key(const std::filesystem::path& p) {
    if (p.empty()) return {};
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
    if (!ec && !canon.empty()) {
        return canon;
    }
    ec.clear();
    std::filesystem::path abs = std::filesystem::absolute(p, ec);
    if (!ec && !abs.empty()) {
        return abs.lexically_normal();
    }
    return p.lexically_normal();
}

bool same_port_ref(const PortRef& a, const PortRef& b) noexcept {
    return a.port_id == b.port_id
        && a.direction == b.direction
        && a.node_id == b.node_id;
}

bool same_optional_port(const std::optional<PortRef>& a, const std::optional<PortRef>& b) noexcept {
    if (a.has_value() != b.has_value()) return false;
    return !a.has_value() || same_port_ref(*a, *b);
}

bool same_socket_validity(const ConnectionDraftVisual& a, const ConnectionDraftVisual& b) noexcept {
    if (a.active != b.active) return false;
    if (!a.active) return true;
    return same_port_ref(a.anchor, b.anchor) && a.compatible_ports == b.compatible_ports;
}

bool same_connection_draft(const ConnectionDraftVisual& a, const ConnectionDraftVisual& b) noexcept {
    return same_socket_validity(a, b) && (!a.active || (a.cursor_x == b.cursor_x && a.cursor_y == b.cursor_y));
}

bool same_selection_marquee(const SelectionMarqueeVisual& a, const SelectionMarqueeVisual& b) noexcept {
    if (a.active != b.active) return false;
    if (!a.active) return true;
    return a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1;
}

UINT chain_clipboard_format() noexcept {
    static const UINT fmt = ::RegisterClipboardFormatW(kChainClipboardFormatNameW);
    return fmt;
}

bool is_chain_clipboard_available() noexcept {
    const UINT fmt = chain_clipboard_format();
    return fmt != 0 && ::IsClipboardFormatAvailable(fmt) != FALSE;
}

bool write_chain_to_win32_clipboard(HWND owner, std::string_view utf8_json) noexcept {
    const UINT fmt = chain_clipboard_format();
    if (fmt == 0 || utf8_json.empty() || utf8_json.size() > kMaxChainClipboardBytes) {
        return false;
    }
    if (utf8_json.find('\0') != std::string_view::npos) {
        return false;
    }

    // Allocate and populate the clipboard payload BEFORE opening or clearing the OS clipboard
    // so allocation/validation failures preserve existing system clipboard contents untouched.
    // GMEM_ZEROINIT ensures any OS heap-alignment padding beyond utf8_json.size() is NUL-padded
    // and stripped cleanly by read_chain_from_win32_clipboard().
    HGLOBAL hmem = ::GlobalAlloc(GMEM_MOVEABLE | GMEM_ZEROINIT, utf8_json.size());
    if (!hmem) return false;

    void* dst = ::GlobalLock(hmem);
    if (!dst) {
        ::GlobalFree(hmem);
        return false;
    }
    std::memcpy(dst, utf8_json.data(), utf8_json.size());
    ::GlobalUnlock(hmem);

    if (!::OpenClipboard(owner)) {
        ::GlobalFree(hmem);
        return false;
    }
    if (!::EmptyClipboard()) {
        ::CloseClipboard();
        ::GlobalFree(hmem);
        return false;
    }
    if (!::SetClipboardData(fmt, hmem)) {
        ::CloseClipboard();
        ::GlobalFree(hmem);
        return false;
    }
    // Clipboard now owns hmem; never call GlobalFree(hmem) on success.
    ::CloseClipboard();
    return true;
}

std::pair<double, double> stock_copy_offset() {
    // reactFlowUtil.ts copyNodes uses one independently sampled X and Y for the whole set.
    static thread_local std::mt19937 random(std::random_device{}());
    std::uniform_real_distribution<double> offset(150.0, 250.0);
    return {offset(random), offset(random)};
}

std::optional<std::string> read_chain_from_win32_clipboard(HWND owner) {
    const UINT fmt = chain_clipboard_format();
    if (fmt == 0 || !::IsClipboardFormatAvailable(fmt)) {
        return std::nullopt;
    }
    if (!::OpenClipboard(owner)) {
        return std::nullopt;
    }
    std::optional<std::string> out;
    HANDLE hdata = ::GetClipboardData(fmt);
    if (hdata) {
        // Allow small Windows GlobalSize heap-alignment/trailing-NUL slack above kMaxChainClipboardBytes,
        // then enforce the exact shared kMaxChainClipboardBytes cap after trimming trailing NUL bytes.
        constexpr SIZE_T kMaxRawGlobalBytes = kMaxChainClipboardBytes + 4096u;
        const SIZE_T raw_size = ::GlobalSize(hdata);
        if (raw_size > 0 && raw_size <= kMaxRawGlobalBytes) {
            if (const void* src = ::GlobalLock(hdata)) {
                const char* ptr = static_cast<const char*>(src);
                SIZE_T len = raw_size;
                while (len > 0 && ptr[len - 1] == '\0') {
                    --len;
                }
                if (len > 0 && len <= kMaxChainClipboardBytes) {
                    const std::string_view sv(ptr, len);
                    if (sv.find('\0') == std::string_view::npos) {
                        out.emplace(sv);
                    }
                }
                ::GlobalUnlock(hdata);
            }
        }
    }
    ::CloseClipboard();
    return out;
}

// Shared mixed-state lock target used by BOTH context menu label and toggle action:
// locks all selected nodes if any selected node is unlocked; unlocks all only when all are locked.
bool compute_selection_lock_target(
    const GraphStore& store,
    const std::vector<std::string>& selected
) noexcept {
    for (const auto& id : selected) {
        if (const NodeRecord* n = store.find_node(id); n && !is_breakpoint_node(*n) && !n->is_locked) {
            return true;
        }
    }
    return false;
}

struct SelectionDisableTarget {
    bool has_eligible = false;
    bool has_unlocked = false;
    bool target_disable = false; // true => Disable, false => Enable
};

// Shared mixed-state disable target used by BOTH context menu label and toggle action:
// disables all unlocked selected nodes if any unlocked selected node is enabled;
// enables all unlocked selected nodes when all unlocked selected nodes are already disabled.
// Note nodes are excluded (they cannot be disabled in stock chaiNNer).
SelectionDisableTarget compute_selection_disable_target(
    const GraphStore& store,
    const std::vector<std::string>& selected
) noexcept {
    SelectionDisableTarget res;
    bool any_enabled = false;
    for (const auto& id : selected) {
        if (const NodeRecord* n = store.find_node(id)) {
            if (is_note_schema(n->schema_id) || is_breakpoint_node(*n)) continue;
            res.has_eligible = true;
            if (!n->is_disabled) {
                any_enabled = true;
            }
            if (!n->is_locked) {
                res.has_unlocked = true;
                if (!n->is_disabled) {
                    res.target_disable = true;
                }
            }
        }
    }
    if (!res.has_unlocked) {
        res.target_disable = any_enabled;
    }
    return res;
}

std::string resolve_node_title(const GraphStore& store, const SchemaCatalog& catalog, std::string_view node_id) {
    if (node_id.empty()) return {};
    if (const NodeRecord* n = store.find_node(node_id)) {
        if (!n->node_name.empty()) return n->node_name;
        if (const NodeSchema* s = catalog.find(n->schema_id); s && !s->name.empty()) {
            return s->name;
        }
        return SchemaCatalog::fallback_display_name(n->schema_id);
    }
    return {};
}

std::string format_run_diagnostics_notice(const BackendRunDiagnostics& diag) {
    if (diag.dropped_edges == 0u && diag.repaired_inputs.empty() && diag.warnings.empty()) {
        return {};
    }

    std::string out = "Run projection adjusted: ";
    bool need_sep = false;

    if (diag.dropped_edges > 0u) {
        out += std::to_string(diag.dropped_edges)
            + (diag.dropped_edges == 1u ? " invalid edge removed" : " invalid edges removed");
        need_sep = true;
    }

    if (!diag.repaired_inputs.empty()) {
        if (need_sep) out += "; ";
        const RepairedInputDiagnostic& first = diag.repaired_inputs.front();
        const std::string node_lbl = !first.node_name.empty() ? first.node_name : first.node_id;
        const std::string inp_lbl = !first.input_label.empty()
            ? first.input_label
            : ("input #" + std::to_string(first.input_id));
        const std::string target = node_lbl.empty() ? inp_lbl : (node_lbl + " / " + inp_lbl);

        if (diag.repaired_inputs.size() == 1u) {
            out += "1 input repaired (" + target;
            if (!first.reason.empty()) {
                out += ": " + first.reason;
            }
            out += ")";
        } else {
            out += std::to_string(diag.repaired_inputs.size())
                + " inputs repaired (first: " + target + ")";
        }
        need_sep = true;
    }

    if (!need_sep && !diag.warnings.empty()) {
        out += diag.warnings.front();
        if (diag.warnings.size() > 1u) {
            out += " (+" + std::to_string(diag.warnings.size() - 1u) + " more)";
        }
    }

    return out;
}

// Prevents re-entrant modal file prompts while a Win32 file/save/message/context dialog is active
// and wakes deferred file or fatal-render finalization as soon as the modal dialog closes.
struct ModalDialogGuard {
    bool& flag;
    const bool was_modal;
    bool& pending_file_drain;
    bool& pending_fatal_finalize;
    HWND hwnd;
    ModalDialogGuard(bool& f, bool& file_drain, bool& fatal_finalize, HWND w) noexcept
        : flag(f), was_modal(f), pending_file_drain(file_drain), pending_fatal_finalize(fatal_finalize), hwnd(w) {
        flag = true;
    }
    ~ModalDialogGuard() {
        flag = was_modal;
        if (was_modal) return;
        if (pending_file_drain && hwnd) {
            ::PostMessageW(hwnd, kWmAppFileEvent, 0, 0);
        }
        if (pending_fatal_finalize && hwnd) {
            ::PostMessageW(hwnd, kWmAppRenderEvent, 0, 0);
        }
    }
    ModalDialogGuard(const ModalDialogGuard&) = delete;
    ModalDialogGuard& operator=(const ModalDialogGuard&) = delete;
};

class ScopedDisabledWindow {
public:
    explicit ScopedDisabledWindow(HWND window) noexcept : window_(::IsWindowEnabled(window) ? window : nullptr) {
        if (window_) ::EnableWindow(window_, FALSE);
    }
    ~ScopedDisabledWindow() {
        if (window_ && ::IsWindow(window_)) ::EnableWindow(window_, TRUE);
    }
    ScopedDisabledWindow(const ScopedDisabledWindow&) = delete;
    ScopedDisabledWindow& operator=(const ScopedDisabledWindow&) = delete;

private:
    HWND window_;
};

struct ScopedBoolGuard {
    bool& flag;
    bool prev;
    explicit ScopedBoolGuard(bool& f, bool value = true) noexcept : flag(f), prev(f) {
        flag = value;
    }
    ~ScopedBoolGuard() {
        flag = prev;
    }
    ScopedBoolGuard(const ScopedBoolGuard&) = delete;
    ScopedBoolGuard& operator=(const ScopedBoolGuard&) = delete;
};

} // namespace

Win32App::~Win32App() {
    release_run_power_request();
    revoke_explorer_drop_target();
    settings_observers_.clear();
    cleanup_fullscreen_detached_menu(fullscreen_state_);
    if (detached_editor_menu_ && menu_handles_.bar) {
        shell_.destroy_menu_bar();
        ::DestroyMenu(menu_handles_.bar);
    }
    canvas_authoring_.unbind_scene_geometry();
    node_docs_.destroy();
    authoring_panel_.destroy();
    backend_.set_broadcast_listener({});
    preview_host_.set_release_callback({});
    preview_host_.set_notify_callback({});
    render_worker_.set_notify_callback({});
    file_worker_.set_notify_callback({});
    backend_.set_notify_callback({});
    render_worker_.request_shutdown();
    render_worker_.join();
    preview_host_.shutdown();
    file_worker_.shutdown();
    backend_.shutdown();
}

HMENU Win32App::build_menu_bar() {
    // Open Recent loads asynchronously on FileWorker (zero UI-thread disk I/O on startup or menu open).
    menu_handles_ = build_stock_menu_bar(recent_files_, stock_renderer_menu_enabled(), translator_);
    styled_recent_menu_rev_ = recent_files_.revision();
    return menu_handles_.bar;
}

bool Win32App::stock_renderer_menu_enabled() const noexcept {
    // Stock enables its renderer commands when the editor owns the menu. The
    // startup editor may be usable from the staged catalog before Run is ready.
    return startup_editor_ready_
        && !maximized_preview_
        && !editor_alert_hwnd_
        && !close_after_editor_alert_
        && !closing_for_render_release_
        && !destroy_window_called_
        && !fatal_exit_pending_
        && !startup_failure_exit_pending_
        && (!hwnd_ || ::IsWindowEnabled(hwnd_) != FALSE);
}

void Win32App::refresh_open_recent_menu() {
    if (!menu_handles_.open_recent_menu) {
        return;
    }
    const uint64_t rev = recent_files_.revision();
    if (styled_recent_menu_rev_ == rev) {
        return;
    }
    rebuild_open_recent_submenu(menu_handles_.open_recent_menu, recent_files_, stock_renderer_menu_enabled(), translator_);
    styled_recent_menu_rev_ = rev;
    if (menu_handles_.bar && shell_.active()) {
        // Re-styles only the newly added non-owner-drawn items in the Open Recent submenu.
        shell_.style_menu(menu_handles_.bar);
    }
}

void Win32App::update_menu_states(HMENU menu) {
    if (!menu_handles_.bar) return;
    if (!menu || menu == menu_handles_.file_menu || menu == menu_handles_.open_recent_menu) {
        refresh_open_recent_menu();
    }
    update_stock_menu_states(menu_handles_, menu, stock_renderer_menu_enabled());
}

void Win32App::update_native_chrome() {
    if (!hwnd_) return;
    const bool light = detect_windows_light_theme();
    HIGHCONTRASTW contrast{};
    contrast.cbSize = sizeof(contrast);
    const bool high_contrast = ::SystemParametersInfoW(SPI_GETHIGHCONTRAST, contrast.cbSize, &contrast, 0)
        && (contrast.dwFlags & HCF_HIGHCONTRASTON) != 0;
    apply_dwm_titlebar_theme(hwnd_, light, high_contrast);
    // The menus follow the program's theme, so a theme picked in Settings recolours them too.
    apply_preferred_menu_mode(!resolved_theme_.is_light && !high_contrast);
    shell_.update_menu_appearance(menu_handles_.bar, resolved_theme_.is_light, high_contrast);
    if (detached_editor_menu_) {
        const unsigned previous_height = shell_.menu_bar_height();
        shell_.layout_menu_bar(client_w_, client_h_, !fullscreen_state_.active && !preview_fullscreen_);
        if (shell_.menu_bar_height() != previous_height) {
            update_shell_layout();
            settings_dialog_.sync_owner_bounds();
            dependency_dialog_.sync_owner_bounds();
            filter_library_dialog_.sync_owner_bounds();
            node_docs_.sync_owner_bounds();
            sync_chakra_alert_owner_bounds(editor_alert_hwnd_);
            force_present_ = true;
        }
    }
}

void Win32App::update_window_title() {
    if (!hwnd_) return;
    if (startup_splash_active_) {
        ::SetWindowTextW(hwnd_, L"chaiNNer");
        return;
    }
    const auto& env = controller_.store().envelope();
    std::wstring title = L"chaiNNer - ";
    title += env.source_path.empty() ? L"Untitled" : utf8_to_wide(env.source_path);
    if (env.read_only) title += L" [View-only]";
    else if (controller_.store().is_dirty()) title += L" \u2022";
    ::SetWindowTextW(hwnd_, title.c_str());
}

void Win32App::set_notice(std::string msg, bool is_error) {
    const bool prev_banner = has_active_error_banner();
    chrome_.local_notice = std::move(msg);
    chrome_.has_local_error = is_error;
    if (prev_banner != has_active_error_banner()) {
        update_preview_pane_layout();
    }
}

void Win32App::clear_notices() {
    const bool prev_banner = has_active_error_banner();
    chrome_.local_notice.clear();
    chrome_.has_local_error = false;
    // Clear only save failures that were actually presented in a rendered error banner before
    // this explicit dismissal/clear; retain any unpresented failure and reset its target seq.
    const uint64_t presented_seq = render_worker_.last_presented_frame_seq();
    unrendered_save_failures_.erase(
        std::remove_if(
            unrendered_save_failures_.begin(),
            unrendered_save_failures_.end(),
            [presented_seq](const UnreportedSaveFailure& f) noexcept {
                return f.presented_target_frame_seq != 0u
                    && presented_seq >= f.presented_target_frame_seq;
            }
        ),
        unrendered_save_failures_.end()
    );
    for (auto& f : unrendered_save_failures_) {
        f.presented_target_frame_seq = 0u;
    }
    const bool had_backend_msg = !cached_exec_snap_.last_error.empty();
    backend_.clear_error();
    if (had_backend_msg) {
        refresh_backend_state();
    }
    if (prev_banner != has_active_error_banner()) {
        update_preview_pane_layout();
    }
}

bool Win32App::has_active_error_banner() const noexcept {
    return cached_exec_snap_.has_global_error()
        || (chrome_.has_local_error && !chrome_.local_notice.empty());
}

bool Win32App::is_any_modal_open() const noexcept {
    return in_modal_dialog_
        || authoring_panel_.is_modal_dialog_open()
        || settings_dialog_.is_open()
        || node_docs_.is_open()
        || dependency_dialog_.is_open()
        || filter_library_dialog_.is_open();
}

void Win32App::queue_editor_error(std::string message, std::string trace) {
    if (message.empty()) message = translator_.translate("execution.unexpectedError", "An unexpected error occurred.");
    editor_errors_.push_back({controller_.store().document_id(), std::move(message), std::move(trace), false,
        next_editor_alert_arrival_++});
}

void Win32App::enqueue_document_warnings(std::vector<DocumentOpenWarning> warnings) {
    if (warnings.empty()) return;
    const uint64_t document_id = controller_.store().document_id();
    if (!document_open_warnings_ || document_open_warnings_->document_id != document_id) {
        document_open_warnings_ = DocumentWarningQueue{document_id, std::move(warnings), next_editor_alert_arrival_++};
    } else {
        for (auto& warning : warnings) document_open_warnings_->warnings.push_back(std::move(warning));
    }
}

void Win32App::set_preview_failure(const std::string& node_id, std::string message) {
    const auto& store = controller_.store();
    if (!store.find_node(node_id) || message.empty()) return;
    if (preview_failure_content_ != store.content_revision()) {
        chrome_.clear_preview_failures();
        preview_failure_content_ = store.content_revision();
    }
    chrome_.set_preview_failure(node_id, std::move(message));
    force_present_ = true;
}

void Win32App::report_run_failure(const std::optional<ScopedRunRequest>& scoped, std::string message) {
    if (scoped && scoped->frame_preview() && !controller_.store().find_node(scoped->part.node_id)) return;
    if (scoped) {
        const bool owns_interim = scoped->preview_mode == BackendPreviewMode::InterimSeek
            && ((frame_seek_steps_ && frame_seek_steps_->gesture == scoped->seek_gesture)
                || (frame_seek_press_ && frame_seek_press_->gesture == scoped->seek_gesture));
        if (scoped->preview_mode == BackendPreviewMode::TerminalSeek || owns_interim) {
            force_present_ |= preview_host_.restore_sized_preview(scoped->part.node_id, preview_host_.document_revision());
        }
        fail_frame_seek_gesture(scoped->seek_gesture);
    }
    queue_editor_error(std::move(message));
}

void Win32App::observe_run_failure() {
    const auto& failure = cached_exec_snap_.run_failure;
    if (!failure || failure->run_revision <= last_observed_run_failure_) return;
    last_observed_run_failure_ = failure->run_revision;
    if (failure->document_revision != preview_host_.document_revision()) return;
    const auto& store = controller_.store();
    if (failure->frame_preview) {
        if (!frame_preview_owner_ || frame_preview_owner_->run_revision != failure->run_revision
            || !store.find_node(frame_preview_owner_->node_id)) return;
        if (frame_preview_owner_->mode != BackendPreviewMode::Ordinary) {
            force_present_ |= preview_host_.restore_sized_preview(frame_preview_owner_->node_id, failure->document_revision);
        }
        fail_frame_seek_gesture(frame_preview_owner_->seek_gesture);
        frame_preview_owner_.reset();
    }
    queue_editor_error(failure->request_error
            ? translate_format("execution.unexpectedErrorDetail", "An unexpected error occurred: {{error}}",
                {{"error", *failure->request_error}})
            : format_execution_failure(*failure, editor_catalog(), store, ExecutionFailureForm::Window),
        failure->trace);
}

namespace {

ChakraAlertPage document_warning_page(const DocumentOpenWarning& warning, const I18nTranslator& translator) {
    switch (warning.kind) {
        case DocumentOpenWarningKind::InvalidConnections:
            return {
                utf8_to_wide(translator.translate("chain.fileInvalidConnectionsTitle", "File contains invalid connections")),
                utf8_to_wide(translator.translate_format("chain.fileInvalidConnections",
                    "The file you are trying to open contains {{count}} connection(s) that do not fit their nodes: "
                    "an input or output that the node does not have, a second connection into one input, or a loop. "
                    "The file will now be loaded without them and is marked as unsaved, so saving it removes them from the file.",
                    {{"count", std::to_string(warning.count)}})),
            };
        case DocumentOpenWarningKind::InvalidatedConnections:
            return {
                utf8_to_wide(translator.translate("chain.invalidConnectionsTitle", "Chain contains invalid connections")),
                utf8_to_wide(translator.translate_format("chain.invalidConnections",
                    "The chain contains {{count}} connection(s) that do not fit their nodes now "
                    "(an input or output that the node no longer has). The chain is now without them and is marked "
                    "as unsaved, so saving it removes them from the file.", {{"count", std::to_string(warning.count)}})),
            };
        case DocumentOpenWarningKind::UnknownNodes:
            return {
                utf8_to_wide(translator.translate("chain.fileInvalidNodesTitle", "File contains invalid nodes")),
                utf8_to_wide(translator.translate_format("chain.fileInvalidNodes",
                    "The file you are trying to open contains {{count}} node(s) that are unavailable on your system:\n\n{{nodes}}\n\n"
                    "Check the dependency manager to see if you are missing any dependencies; nodes from another "
                    "version of chaiNNer may not exist here. The file will now be loaded without these nodes and "
                    "is marked as unsaved, so saving it removes them from the file.",
                    {{"count", std::to_string(warning.count)}, {"nodes", warning.details}})),
            };
        case DocumentOpenWarningKind::ClipboardUnknownNodes:
            return {
                utf8_to_wide(translator.translate("chain.clipboardInvalidNodesTitle", "Clipboard contains invalid nodes")),
                utf8_to_wide(translator.translate_format("chain.clipboardInvalidNodes",
                    "The copied chain contains {{count}} node(s) that are unavailable on your system:\n\n{{nodes}}\n\n"
                    "Check the dependency manager to see if you are missing any dependencies; nodes from another "
                    "version of chaiNNer may not exist here. The chain was pasted without these nodes.",
                    {{"count", std::to_string(warning.count)}, {"nodes", warning.details}})),
            };
        case DocumentOpenWarningKind::InvalidInputs:
            return {
                L"File contains invalid values",
                utf8_to_wide("The file you are trying to open contains " + std::to_string(warning.count)
                    + " value(s) that their inputs cannot take:\n\n" + warning.details
                    + "\n\nThese inputs have their default values now. The file will now be loaded with them and is "
                    "marked as unsaved, so saving it replaces those values in the file."),
            };
        case DocumentOpenWarningKind::InvalidatedInputs:
            return {
                L"Chain contains invalid values",
                utf8_to_wide("The chain contains " + std::to_string(warning.count)
                    + " value(s) that their inputs cannot take now:\n\n" + warning.details
                    + "\n\nThese inputs have their default values now. The chain is marked as unsaved, "
                    "so saving it replaces those values in the file."),
            };
        case DocumentOpenWarningKind::ModifiedChecksum:
            return {
                L"File has been modified",
                L"The file you are trying to open has been modified outside of chaiNNer. The modifications may "
                L"cause chaiNNer to behave incorrectly or in unexpected ways. The file will now be loaded with "
                L"the modifications.",
            };
        case DocumentOpenWarningKind::DeprecatedNodes:
            return {
                L"File contains deprecated nodes",
                utf8_to_wide("This file contains the following deprecated node(s):\n\n" + warning.details
                    + "\n\nThis chain will still work right now, but these nodes will stop working in future versions of Chainner."),
            };
    }
    return {};
}

} // namespace

void Win32App::present_editor_alerts() {
    const auto has_pending_alert = [this] {
        return document_open_warnings_ || !editor_errors_.empty() || pending_canvas_drop_warning_document_;
    };
    if (close_after_editor_alert_ || !has_pending_alert()) return;
    const uint64_t document_id = controller_.store().document_id();
    if (document_open_warnings_ && document_open_warnings_->document_id != document_id) {
        document_open_warnings_.reset();
    }
    while (!editor_errors_.empty() && editor_errors_.front().document_id != document_id) {
        editor_errors_.pop_front();
    }
    if (pending_canvas_drop_warning_document_ && *pending_canvas_drop_warning_document_ != document_id) {
        pending_canvas_drop_warning_document_.reset();
    }
    if (!has_pending_alert()) editor_alerts_shown_ = 0;
    if (!has_pending_alert() || !hwnd_ || startup_splash_active_
        || startup_failure_exit_pending_
        || is_any_modal_open()
        || modal_loop_depth_ > 0 || !::IsWindowEnabled(hwnd_) || ::IsIconic(hwnd_)
        || !::IsWindowVisible(hwnd_) || closing_after_saves_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) return;

    cancel_active_interaction(true, true);
    pane_search_.dismiss();
    // AlertBoxContext.tsx: the oldest alert first, titled "(i/n)" while more than one is counted.
    constexpr uint64_t kNone = std::numeric_limits<uint64_t>::max();
    const uint64_t warnings_at = document_open_warnings_ ? document_open_warnings_->arrival : kNone;
    const uint64_t error_at = editor_errors_.empty() ? kNone : editor_errors_.front().arrival;
    const uint64_t drop_at = pending_canvas_drop_warning_document_ ? pending_canvas_drop_warning_arrival_ : kNone;
    const size_t total = editor_alerts_shown_ + editor_errors_.size() + (document_open_warnings_ ? 1u : 0u)
        + (pending_canvas_drop_warning_document_ ? 1u : 0u);
    const size_t current = ++editor_alerts_shown_;
    if (warnings_at < error_at && warnings_at < drop_at) {
        std::vector<ChakraAlertPage> pages;
        pages.reserve(document_open_warnings_->warnings.size());
        for (const auto& warning : document_open_warnings_->warnings) {
            pages.push_back(document_warning_page(warning, translator_));
        }
        document_open_warnings_.reset();
        shell_.dismiss_popups();
        // Publish the accepted chain behind the overlay before entering its modal loop.
        submit_frame_if_changed(false);
        const auto keep_open = [this, document_id] {
            return controller_.store().document_id() == document_id
                && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_;
        };
        bool presented;
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            presented = prompt_document_warnings_chakra_alert(
                hwnd_, hinstance_, resolved_theme_, renderer_zoom_factor(), editor_alert_window_changed(), pages,
                utf8_to_wide(translator_.translate("alert.button.ok", "OK")),
                utf8_to_wide(translator_.translate("alert.button.copyToClipboard", "Copy to Clipboard")),
                keep_open
            );
        }
        if (!presented && keep_open()) set_notice("Could not open the file warning dialog.", true);
    } else if (error_at < drop_at) {
        EditorErrorAlert alert = std::move(editor_errors_.front());
        editor_errors_.pop_front();
        bool presented;
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            presented = prompt_error_chakra_alert(hwnd_, hinstance_, resolved_theme_, renderer_zoom_factor(),
                editor_alert_window_changed(), utf8_to_wide(alert.message), utf8_to_wide(alert.trace),
                utf8_to_wide(translator_.translate("alert.stackTrace", "Stack Trace")),
                utf8_to_wide(translator_.translate("alert.button.ok", "OK")),
                utf8_to_wide(translator_.translate("alert.button.copyToClipboard", "Copy to Clipboard")),
                total > 1u ? L" (" + std::to_wstring(current) + L"/" + std::to_wstring(total) + L")" : std::wstring{});
        }
        if (!presented) set_notice(std::move(alert.message), true);
    } else {
        pending_canvas_drop_warning_document_.reset();
        constexpr auto message = "Unable to transfer dragged item(s).";
        present_help_alert(ChakraAlertKind::Warning, {L"Warning", utf8_to_wide(message)}, message);
    }
    // The count starts again once no alert is shown or waiting; an alert that arrived meanwhile continues it.
    if (!has_pending_alert()) editor_alerts_shown_ = 0;
    else if (hwnd_) ::PostMessageW(hwnd_, WM_NULL, 0, 0);
    force_present_ = true;
}

ChakraAlertWindowChanged Win32App::editor_alert_window_changed() {
    return [this](HWND alert) {
        editor_alert_hwnd_ = alert;
        shell_.set_client_enabled(!alert);
        if (alert) {
            editor_alert_disabled_panels_ = {authoring_panel_.palette_hwnd(), authoring_panel_.inspector_hwnd()};
            for (HWND& panel : editor_alert_disabled_panels_) {
                if (panel && ::IsWindowEnabled(panel)) ::EnableWindow(panel, FALSE);
                else panel = nullptr;
            }
        } else {
            for (HWND& panel : editor_alert_disabled_panels_) {
                if (const HWND window = std::exchange(panel, nullptr); window && ::IsWindow(window)) {
                    ::EnableWindow(window, TRUE);
                }
            }
            if (authoring_panel_.is_created()) ::PostMessageW(hwnd_, kWmAppAuthoringEvent, 0, 0);
            if (close_after_editor_alert_) ::PostMessageW(hwnd_, WM_CLOSE, 0, 0);
        }
        update_menu_states(nullptr);
    };
}

void Win32App::request_close_during_editor_alert() {
    const HWND alert = editor_alert_hwnd_;
    if (close_after_editor_alert_ || !::IsWindowEnabled(alert) || !::IsWindowEnabled(hwnd_)
        || closing_after_saves_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || startup_failure_exit_pending_ || pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow) return;

    const auto& store = controller_.store();
    EditorAlertCloseRequest request{store.document_id(), store.current_state_token(), {}};
    uint64_t save_request = has_save_for_current_state() ? latest_save_req_id_ : 0u;
    if (store.is_dirty() && save_request == 0u) {
        UnsavedChangesChoice choice;
        {
            ScopedDisabledWindow disable_alert(alert);
            choice = prompt_unsaved_changes_task_dialog(hwnd_);
            if (choice == UnsavedChangesChoice::Save) {
                save_request = enqueue_save_current(false, &request);
            }
        }
        if (choice == UnsavedChangesChoice::Cancel || (choice == UnsavedChangesChoice::Save && save_request == 0u)
            || fatal_exit_pending_ || destroy_window_called_) {
            relaunch_after_close_ = false;
            restore_chakra_alert_focus(alert);
            return;
        }
        request.choice = choice;
    }
    if (save_request != 0u) {
        defer_document_transition_until_save(PendingAfterSave::Kind::CloseWindow, save_request,
            latest_save_doc_id_, latest_save_state_token_);
        restore_chakra_alert_focus(alert);
        // A completion notification may already have arrived while the native picker was open.
        ::PostMessageW(hwnd_, kWmAppFileEvent, 0, 0);
        return;
    }
    // Resume on the normal close path after the editor alert has returned to its caller.
    close_after_editor_alert_ = request;
    cancel_chakra_alert(alert);
}

void Win32App::refresh_io_status() {
    if (startup_failure_exit_pending_ || closing_after_saves_
        || pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow) {
        chrome_.io_status = "Finishing save before closing...";
    } else if (closing_for_render_release_) {
        chrome_.io_status = "Closing...";
    } else if (pending_viewport_export_.active) {
        chrome_.io_status = (pending_viewport_export_.target == PendingViewportExport::Target::Clipboard)
            ? "Exporting viewport to clipboard..."
            : "Exporting viewport PNG...";
    } else if (has_unacknowledged_saves()) {
        if (pending_save_dest_.doc_id == controller_.store().document_id() && !pending_save_dest_.path.empty()) {
            chrome_.io_status = "Saving " + path_to_utf8(pending_save_dest_.path.filename()) + "...";
        } else {
            chrome_.io_status = "Saving...";
        }
    } else if (file_worker_.has_pending_opens()) {
        chrome_.io_status = "Opening...";
    } else if (pending_run_.active) {
        if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready && is_waiting_for_run_prerequisites()) {
            chrome_.io_status = "Run queued (loading local catalog/settings)...";
        } else {
            chrome_.io_status = "Run queued (starting backend)...";
        }
    } else if (editor_catalog_source_ == CatalogSource::LiveBackend) {
        const size_t edit_only = editor_catalog().edit_only_node_count();
        if (edit_only > 0u) {
            chrome_.io_status = "Editor: +" + std::to_string(edit_only) + " edit-only schemas";
        } else {
            chrome_.io_status.clear();
        }
    } else if (offline_catalog_ready_) {
        if (offline_staged_edit_only_count_ > 0u) {
            chrome_.io_status = "Catalog: " + std::to_string(offline_catalog_node_count_)
                + " nodes offline (" + std::to_string(offline_staged_edit_only_count_) + " schema-only)";
        } else {
            chrome_.io_status = "Catalog: " + std::to_string(offline_catalog_node_count_) + " nodes (offline)";
        }
    } else if (offline_catalog_load_pending_ || file_worker_.has_pending_catalog_load()) {
        chrome_.io_status = "Loading offline catalog...";
    } else if (isolated_settings_load_pending_ || file_worker_.has_pending_settings_load()) {
        chrome_.io_status = "Loading local settings...";
    } else {
        chrome_.io_status.clear();
    }
}

void Win32App::sync_run_power_request() {
    // Running, paused or stopping, as the Electron app's status !== READY, which a frame preview never leaves.
    const bool run_active = cached_exec_snap_.exec_status != ExecutionStatus::Ready && !cached_exec_snap_.frame_preview;
    if (!run_active) {
        release_run_power_request();
        return;
    }
    if (run_power_request_) return;
    // A refused request is tried again on the next backend update of the run.
    run_power_request_ = begin_system_required_request(utf8_to_wide(translator_.translate("header.run", "Run")));
}

// BackendContext.tsx re-reads the feature states every minute and on window focus, quietly; the Dependency
// Manager's Refresh shows its read. A reading of the installed packages or a package change shares the
// request's worker, so neither is cut short for it.
void Win32App::refresh_feature_states(bool quiet) {
    if (cached_exec_snap_.lifecycle != BackendLifecycle::Ready || !cached_exec_snap_.owned_backend
        || cached_dep_snap_.installed_loading || cached_dep_snap_.features_refreshing
        || cached_dep_snap_.mutation_in_progress) return;
    backend_.request_refresh_features(quiet);
}

void Win32App::release_run_power_request() noexcept {
    end_system_required_request(run_power_request_);
    run_power_request_ = nullptr;
}

void Win32App::sync_taskbar_progress() {
    const ExecutionStatus status = cached_exec_snap_.exec_status;
    const bool shown = (status == ExecutionStatus::Running || status == ExecutionStatus::Paused)
        && !cached_exec_snap_.frame_preview;
    if (!taskbar_progress_) {
        if (!shown || !hwnd_) return;
        Microsoft::WRL::ComPtr<ITaskbarList3> list;
        if (FAILED(::CoCreateInstance(CLSID_TaskbarList, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&list)))
            || FAILED(list->HrInit())) {
            return; // Tried again on the next backend update of the run.
        }
        taskbar_progress_ = std::move(list);
    }
    if (!shown) {
        taskbar_progress_->SetProgressState(hwnd_, TBPF_NOPROGRESS);
        return;
    }
    constexpr ULONGLONG kProgressSteps = 1000;
    const double fraction = std::clamp(cached_exec_snap_.total_progress, 0.0, 1.0);
    taskbar_progress_->SetProgressValue(hwnd_, static_cast<ULONGLONG>(fraction * kProgressSteps), kProgressSteps);
    taskbar_progress_->SetProgressState(hwnd_, status == ExecutionStatus::Paused ? TBPF_PAUSED : TBPF_NORMAL);
}

void Win32App::refresh_backend_state() {
    const bool prev_banner = has_active_error_banner();
    backend_notify_pending_.store(false, std::memory_order_seq_cst);
    auto next_exec = backend_.snapshot();
    notify_graph_progress_values(cached_exec_snap_, next_exec);
    cached_exec_snap_ = std::move(next_exec);
    sync_run_power_request();
    sync_taskbar_progress();
    if (backend_start_after_revision_ && *backend_start_after_revision_ != cached_exec_snap_.revision) {
        backend_start_after_revision_.reset();
    }
    if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready) {
        initial_backend_ready_ = true;
    }
    if (cached_dep_snap_.revision != backend_.dependency_revision()
        || cached_dep_snap_.lifecycle != cached_exec_snap_.lifecycle
        || dependency_dialog_.is_open()) {
        auto next = backend_.dependency_snapshot();
        const bool update_badge = next.lifecycle != cached_dep_snap_.lifecycle
            || next.packages_loaded != cached_dep_snap_.packages_loaded
            || next.installed_loaded != cached_dep_snap_.installed_loaded
            || next.packages != cached_dep_snap_.packages
            || next.installed_pypi != cached_dep_snap_.installed_pypi;
        cached_dep_snap_ = std::move(next);
        pane_search_.set_feature_states(cached_dep_snap_.lifecycle == BackendLifecycle::Ready
            ? cached_dep_snap_.feature_states : nullptr);
        if (update_badge) shell_.set_dependency_updates(available_dependency_updates());
    }
    node_footer_input_.observe_times(*this, cached_exec_snap_);
    sync_live_backend_catalog();
    drain_runtime_output_types();
    sync_automatic_source_previews();
    observe_run_failure();
    for (std::string& warning : backend_.take_warnings()) show_editor_toast(std::move(warning), EditorToastKind::Warning);
    const auto& store = controller_.store();
    for (const auto& [id, update] : backend_.take_seek_videos(preview_host_.document_revision())) {
        const auto index = store.find_node_index(id);
        if (!index || (update.source_file && (update.source_file->empty()
            || effective_source_file(store, editor_catalog(), *index) != update.source_file))) continue;
        const auto& topology = store.topology_index();
        if (update.run_revision && topology.in_offset[*index] != topology.in_offset[*index + 1u]) {
            const auto binding = connected_preview_sources_.find(id);
            if (binding == connected_preview_sources_.end() || binding->second.run_revision != update.run_revision)
                continue;
        }
        if (const auto source = automatic_sources_.find(id); source != automatic_sources_.end()) {
            if (update.source_ticket ? source->second.ticket != update.source_ticket
                                     : update.run_revision < source->second.minimum_run_revision) continue;
        } else if (update.source_ticket) {
            continue;
        }
        if (update.video) {
            (void)chrome_.set_seek_video(id, *update.video);
            force_present_ = true;
        } else if (chrome_.erase_seek_video(id)) {
            force_present_ = true;
        }
    }
    if (!chrome_.individual_output_sources.empty() && backend_.automatic_sources_idle()) {
        chrome_.individual_output_sources.clear();
        force_present_ = true;
    }
    for (auto& result : backend_.take_automatic_source_results()) {
        if (result.document_revision != preview_host_.document_revision()) continue;
        const auto source = automatic_sources_.find(result.node_id);
        if (source == automatic_sources_.end() || source->second.ticket != result.ticket) continue;
        if (const auto* seconds = std::get_if<double>(&result.outcome)) {
            node_footer_input_.set_execution_time(*this, result.node_id, *seconds);
        } else {
            set_individual_output_loading(result.node_id, false);
            if (auto* error = std::get_if<std::string>(&result.outcome)) {
                if (!error->empty()) set_preview_failure(result.node_id, std::move(*error));
            } else if (auto* rejection = std::get_if<AutomaticSourceResult::Rejection>(&result.outcome)) {
                show_editor_error_toast(std::move(rejection->message), "Error");
            } else {
                source->second.ticket = 0;
            }
        }
    }
    const uint64_t latest_pkg_rev = backend_.packages_revision();
    if (latest_pkg_rev != live_backend_packages_rev_) {
        live_packages_ = backend_.live_packages();
        live_backend_packages_rev_ = latest_pkg_rev;
    }
    if (settings_dialog_.is_open()) {
        settings_dialog_.notify_backend_updated(cached_exec_snap_.lifecycle, live_packages_);
    }
    if (dependency_dialog_.is_open()) {
        dependency_dialog_.notify_state_updated(cached_dep_snap_);
    }
    if (filter_library_dialog_.is_open()) {
        filter_library_dialog_.notify_backend_updated(backend_.filter_job_revision(),
            cached_dep_snap_.lifecycle == BackendLifecycle::Ready && cached_dep_snap_.owned_backend);
    }
    update_chain_animation_timer();
    sync_startup_splash_state();
    sync_shell_header();
    sync_shell_usage_source();
    if (prev_banner != has_active_error_banner()) {
        update_preview_pane_layout();
    }
}

bool Win32App::is_startup_editor_usable() const noexcept {
    if (startup_editor_ready_) return true;
    if (!initial_locale_ready_) return false;
    if (editor_catalog_ && !editor_catalog_->empty()) return true;
    // Preserve --no-backend / SW_HIDE usability when no live backend will start and
    // the offline catalog check has already settled (missing or invalid).
    if (!backend_autostart_enabled_ && !offline_catalog_load_pending_) return true;
    return false;
}

std::string Win32App::localized_backend_startup_status() const {
    const auto& s = cached_exec_snap_.startup;
    if (s.is_live_backend_message && !s.status_fallback.empty()) {
        return s.status_fallback;
    }
    if (!s.status_i18n_key.empty()) {
        return translator_.translate(
            s.status_i18n_key,
            s.status_fallback.empty() ? std::string_view("Loading...") : std::string_view(s.status_fallback)
        );
    }
    if (!s.status_fallback.empty()) {
        return s.status_fallback;
    }
    return translator_.translate("setup.loading", "Loading...");
}

std::string Win32App::current_splash_status_text() const {
    if (!initial_locale_ready_) {
        return translator_.translate("setup.loading", "Loading...");
    }
    const auto& s = cached_exec_snap_.startup;
    if (s.stage == BackendStartupStage::Idle || s.stage == BackendStartupStage::Failed) {
        return translator_.translate("setup.loading", "Loading...");
    }
    return localized_backend_startup_status();
}

void Win32App::ensure_splash_logo_textures() {
    if (splash_logo_decode_attempted_) return;
    splash_logo_decode_attempted_ = true;

    preview::WicDecoderSession decoder;
    std::string err;
    if (!decoder.initialize(err)) {
        return;
    }
    const preview::PreviewLimits limits{};
    auto decode_and_queue = [&](std::span<const uint8_t> bytes, uint32_t slot, uint64_t& out_gen) {
        if (bytes.empty()) return;
        uint32_t w = 0u;
        uint32_t h = 0u;
        bool has_alpha = true;
        std::vector<uint8_t> rgba;
        std::string decode_err;
        if (!decoder.decode_encoded_bytes(
                bytes.data(), bytes.size(), preview::PreviewImageFormat::Png,
                limits, w, h, has_alpha, rgba, decode_err)) {
            return;
        }
        preview::DecodedPreviewImage img{};
        img.format = preview::PreviewImageFormat::Png;
        img.source_width = w;
        img.source_height = h;
        img.source_channels = 4u;
        img.tier_width = w;
        img.tier_height = h;
        img.decoded_width = w;
        img.decoded_height = h;
        img.has_alpha = true;
        img.pixels = std::move(rgba);
        if (!img.valid()) return;
        out_gen = ++next_inline_texture_generation_;
        queue_preview_texture_update(slot, {PreviewTextureOpKind::Upload, out_gen, std::move(img)});
    };

    decode_and_queue(load_splash_logo_background(hinstance_), preview::kSplashBgTextureSlot, splash_bg_texture_gen_);
    decode_and_queue(load_splash_logo_front(hinstance_), preview::kSplashFrontTextureSlot, splash_front_texture_gen_);
}

void Win32App::release_splash_logo_textures() {
    if (splash_bg_texture_gen_ != 0u) {
        const uint64_t gen = ++next_inline_texture_generation_;
        queue_preview_texture_update(preview::kSplashBgTextureSlot, {PreviewTextureOpKind::Clear, gen, {}});
        splash_bg_texture_gen_ = 0u;
    }
    if (splash_front_texture_gen_ != 0u) {
        const uint64_t gen = ++next_inline_texture_generation_;
        queue_preview_texture_update(preview::kSplashFrontTextureSlot, {PreviewTextureOpKind::Clear, gen, {}});
        splash_front_texture_gen_ = 0u;
    }
}

void Win32App::update_splash_animation_timer() {
    const bool want = startup_splash_active_
        && hwnd_ != nullptr
        && client_w_ > 0u && client_h_ > 0u
        && !::IsIconic(hwnd_)
        && cached_exec_snap_.startup.stage != BackendStartupStage::Failed
        && !startup_failure_exit_pending_
        && !is_any_modal_open()
        && !closing_for_render_release_
        && !destroy_window_called_
        && !fatal_exit_pending_;
    if (want) {
        if (!splash_anim_timer_active_) {
            splash_anim_origin_ms_ = ::GetTickCount64();
            if (::SetTimer(hwnd_, kTimerSplashAnim, kSplashAnimIntervalMs, nullptr) != 0) {
                splash_anim_timer_active_ = true;
            }
        }
    } else if (splash_anim_timer_active_ && hwnd_) {
        ::KillTimer(hwnd_, kTimerSplashAnim);
        splash_anim_timer_active_ = false;
    }
}

void Win32App::sync_startup_splash_state() {
    if (!startup_editor_ready_ && is_startup_editor_usable()) {
        startup_editor_ready_ = true;
        update_menu_states(nullptr);
    }
    const bool want_splash = !startup_editor_ready_;
    if (want_splash == startup_splash_active_) {
        if (startup_splash_active_) {
            update_splash_animation_timer();
        }
        return;
    }

    startup_splash_active_ = want_splash;
    if (startup_splash_active_) {
        ensure_splash_logo_textures();
        shell_.set_overlay_active(true);
        sync_shell_usage_source();
        update_splash_animation_timer();
    } else {
        update_splash_animation_timer();
        release_splash_logo_textures();
        shell_.set_overlay_active(maximized_preview_.has_value());
        update_shell_layout();
        sync_shell_header();
        sync_shell_usage_source();
        update_chain_animation_timer();
        schedule_automatic_source_previews();
        on_update_window_ready();
    }
    update_window_title();
    graph_accessibility_.structure_changed();
    force_present_ = true;
}

void Win32App::present_startup_failure_if_needed() {
    if (!hwnd_
        || show_cmd_ == SW_HIDE
        || offline_catalog_load_pending_
        || !initial_locale_ready_
        || is_any_modal_open()
        || modal_loop_depth_ > 0u
        || closing_after_saves_
        || startup_failure_exit_pending_
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_) {
        return;
    }

    const auto& startup = cached_exec_snap_.startup;
    // Exact src/main/gui/backendFailure.ts lifecycle:
    //   - Only applies to the initial autostart owned backend before initial backend-ready.
    //   - Preserves --no-backend (never sets is_initial_startup) and normal later restarts.
    if (initial_backend_ready_
        || !startup.is_initial_startup
        || startup.stage != BackendStartupStage::Failed
        || startup.attempt_id == 0u
        || startup.attempt_id <= last_handled_startup_failure_attempt_) {
        return;
    }

    // Genuine child-process spawn error or startup process exit before initial backend-ready
    // triggers the fatal native error box BOTH on splash AND when the cache-ready editor has
    // already opened. Other terminal setup failures (e.g. missing resources / timeout / invalid
    // /nodes) only trigger fatal exit while splash is still blocking the editor, so offline/dev
    // cached setups without staged Python remain usable.
    // A failed install of the integrated Python asks to retry or exit (src/main/backend/setup.ts), also
    // when the cache-ready editor has opened: without it the backend cannot start.
    const bool fatal_child_failure = startup.spawn_error || startup.exited_during_startup || startup.python_setup_failed;
    if (!fatal_child_failure && !startup_splash_active_) {
        // With the editor open, a node list that could not be read gets the stock critical alert
        // (BackendContext.tsx); the editor stays usable with the node list it has.
        if (startup.node_list_unreadable || startup.node_list_unfetched) {
            last_handled_startup_failure_attempt_ = startup.attempt_id;
            show_node_list_failure(startup.failure_reason, startup.node_list_unfetched);
        }
        return;
    }

    last_handled_startup_failure_attempt_ = startup.attempt_id;
    update_splash_animation_timer();
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    pane_search_.dismiss();
    shell_.dismiss_popups();
    submit_frame_if_changed(false);

    const std::filesystem::path logs_dir = resolve_isolated_logs_dir(
        startup_opts_.backend.exe_dir,
        startup_opts_.backend.explicit_storage_dir
    );
    const std::string logs_utf8 = path_to_utf8(logs_dir);

    if (startup.python_setup_failed) {
        // Exact src/main/backend/setup.ts getIntegratedPythonInfo interrupt, then its CriticalError on Exit.
        const std::string message =
            "chaiNNer needs a stable internet connection to install its integrated Python environment. Please make sure you have a stable internet connection and try again. "
            + translator_.translate("setup.proxyHint", "The download uses your system's proxy settings, or HTTPS_PROXY if it is set.")
            + "\n\n" + translator_.translate("setup.errorLabel", "Error:") + " " + startup.failure_reason
            + "\n\nchaiNNer requires a valid Python environment to run. Please choose one of the following options:";
        bool retry = false;
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            retry = prompt_python_setup_retry(hwnd_, L"Unable to install integrated Python", utf8_to_wide(message));
            if (!retry) {
                show_startup_backend_failure_box(hwnd_, L"Unable to install integrated Python",
                    L"chaiNNer was unable to install its integrated Python environment. Please ensure that your computer is connected to the internet and that chaiNNer has access to the network.");
            }
        }
        if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
            return;
        }
        if (retry) {
            BackendLaunchOptions launch = startup_opts_.backend;
            launch.is_initial_startup = true;
            start_backend(std::move(launch));
            update_splash_animation_timer();
            return;
        }
    } else {
        // The message box is the only other report of these (a failed Python install is logged where it fails);
        // the backend's own output stays in its log.
        write_app_log(startup_failure_log_line(startup));
        std::string title;
        std::string body;
        if (startup.spawn_error) {
            // Exact src/main/gui/backendFailure.ts addErrorListener message box:
            title = translator_.translate("backendFailure.unexpectedErrorTitle", "Unexpected Error");
            body = translator_.translate_format(
                "backendFailure.unexpectedError",
                "The Python backend encountered an unexpected error. ChaiNNer will now exit. Error: {{error}}",
                {{"error", startup.failure_reason.empty() ? std::string("Unknown error") : startup.failure_reason}}
            );
        } else if (startup.exited_during_startup && startup.exit_code.has_value()) {
            // Exact src/main/gui/backendFailure.ts addExitListener message box. A Windows process has an exit code
            // and no signal; Node reports the code unsigned (3221225477, not -1073741819). Without a code read, the
            // reason below is shown instead.
            title = translator_.translate("backendFailure.unableToStart", "Unable to start the backend");
            const std::string exit_status = translator_.translate_format(
                "backendFailure.exitCode",
                "exit code {{code}}",
                {{"code", std::to_string(static_cast<uint32_t>(*startup.exit_code))}}
            );
            body = translator_.translate_format(
                "backendFailure.stoppedWhileStarting",
                "The Python backend stopped while chaiNNer was starting ({{status}}). ChaiNNer will now exit.",
                {{"status", exit_status}}
            );
            if (!startup.failure_log_tail.empty()) {
                body += "\n\n";
                body += translator_.translate("backendFailure.lastOutput", "Its last output:");
                body += "\n";
                body += startup.failure_log_tail;
            }
            if (!logs_utf8.empty()) {
                body += "\n\n";
                body += translator_.translate_format(
                    "backendFailure.fullLog",
                    "The full log is in {{folder}}.",
                    {{"folder", logs_utf8}}
                );
            }
        } else {
            title = translator_.translate("backendFailure.unableToStart", "Unable to start the backend");
            body = startup.failure_reason.empty()
                ? title
                : translator_.translate_format(
                    "backendFailure.unexpectedError",
                    "The Python backend encountered an unexpected error. ChaiNNer will now exit. Error: {{error}}",
                    {{"error", startup.failure_reason}}
                );
            if (!startup.failure_log_tail.empty()) {
                body += "\n\n";
                body += translator_.translate("backendFailure.lastOutput", "Its last output:");
                body += "\n";
                body += startup.failure_log_tail;
            }
            if (!logs_utf8.empty()) {
                body += "\n\n";
                body += translator_.translate_format(
                    "backendFailure.fullLog",
                    "The full log is in {{folder}}.",
                    {{"folder", logs_utf8}}
                );
            }
        }

        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            show_startup_backend_failure_box(hwnd_, utf8_to_wide(title), utf8_to_wide(body));
        }

        if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
            return;
        }
    }

    // Match stock backendFailure.ts exitAfterFailure: flush settings and exit with code 1,
    // while keeping the owner clean until any concurrent in-flight chain/settings save finishes.
    exit_code_ = 1;
    startup_failure_exit_pending_ = true;
    relaunch_after_close_ = false;
    closing_after_saves_ = false;
    close_approved_doc_id_ = 0;
    close_approved_state_token_ = 0;
    pending_after_save_ = {};
    pending_run_ = {};
    pending_dropped_open_path_.reset();
    pending_canvas_drop_warning_document_.reset();
    editor_errors_.clear();
    document_open_warnings_.reset();
    cancel_format_chain();
    sync_shell_usage_source();
    remember_main_window_size();
    flush_pending_settings_save();
    drain_file_work_results();
    if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
        if (!has_unacknowledged_saves()
            && !file_worker_.has_pending_saves()
            && !file_worker_.has_pending_settings_saves()) {
            begin_render_release_for_close();
        } else {
            refresh_io_status();
            force_present_ = true;
        }
    }
}

void Win32App::surface_startup_install_warning_if_needed() {
    if (!hwnd_
        || !initial_locale_ready_
        || is_any_modal_open()
        || modal_loop_depth_ > 0u
        || startup_failure_exit_pending_
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_) {
        return;
    }
    const auto& startup = cached_exec_snap_.startup;
    if (startup.attempt_id == 0u
        || startup.attempt_id <= startup_install_warning_shown_attempt_
        || (startup.install_failed_packages.empty() && startup.install_failed_error.empty())) {
        return;
    }
    startup_install_warning_shown_attempt_ = startup.attempt_id;

    std::string pkg_list;
    for (size_t i = 0; i < startup.install_failed_packages.size(); ++i) {
        if (i > 0u) pkg_list += ", ";
        pkg_list += startup.install_failed_packages[i];
    }
    const std::string title = translator_.translate(
        "setup.installFailedTitle",
        "A package could not be updated"
    );
    std::string body = translator_.translate_format(
        "setup.installFailed",
        "{{packages}} could not be installed, so chaiNNer runs with the older version: models that need the new one (such as RSR) will not load. The next start tries again.",
        {{"packages", pkg_list}}
    );
    body += " ";
    body += translator_.translate(
        "setup.installProxyHint",
        "It needs internet access; a proxy must be set in HTTPS_PROXY."
    );
    if (!startup.install_failed_error.empty()) {
        body += "\n\n";
        body += translator_.translate("setup.errorLabel", "Error:");
        body += " ";
        body += startup.install_failed_error;
    }

    if (show_cmd_ == SW_HIDE) {
        set_notice(title + ": " + body, true);
        return;
    }

    // Exact src/main/gui/main-window.ts startup-install-failed warning: single OK button,
    // non-fatal, chaiNNer continues running with the existing package version.
    submit_frame_if_changed(false);
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        show_startup_install_warning_box(hwnd_, utf8_to_wide(title), utf8_to_wide(body));
    }
    force_present_ = true;
}

void Win32App::rebuild_editor_catalog() {
    clear_input_hint();
    const bool has_live = (live_catalog_ != nullptr && !live_catalog_->empty());
    const bool has_offline = (offline_catalog_ != nullptr && !offline_catalog_->empty());

    // Keep `offline_catalog_` immutable as origin across all backend resets while composing
    // the active editor view by sharing immutable NodeSchema/CategoryInfo/NodeGroupInfo records.
    editor_catalog_ = SchemaCatalog::compose_editor_catalog(
        has_live ? live_catalog_ : nullptr,
        has_offline ? offline_catalog_ : nullptr
    );
    if (!editor_catalog_) {
        editor_catalog_ = std::make_shared<const SchemaCatalog>();
    }
    if (has_live) {
        editor_catalog_source_ = CatalogSource::LiveBackend;
    } else if (has_offline) {
        editor_catalog_source_ = CatalogSource::OfflineManifest;
    } else {
        editor_catalog_source_ = CatalogSource::None;
    }
    ++editor_catalog_rev_;
    shell_.set_catalog(editor_catalog_);
    node_docs_.set_catalog(editor_catalog_);
    probe_missing_ncnn_companions();
    refresh_io_status();
    sync_authoring_panel_if_visible();
    sync_startup_splash_state();
}

void Win32App::sync_live_backend_catalog() {
    const uint64_t latest_cat_rev = backend_.catalog_revision();
    if (latest_cat_rev != live_backend_catalog_rev_) {
        // The first full catalog confirms previews already produced by this worker.
        // A replaced or disconnected worker invalidates the previous worker's output types.
        if (live_catalog_) controller_.clear_runtime_output_types();
        live_catalog_ = backend_.live_catalog();
        live_backend_catalog_rev_ = latest_cat_rev;
        rebuild_editor_catalog();
    }
}

void Win32App::start_backend(BackendLaunchOptions options) {
    backend_start_requested_ = true;
    backend_start_after_revision_ = cached_exec_snap_.revision;
    backend_.start_async(std::move(options));
}

const RunSemanticsManifest* Win32App::offline_run_semantics() const noexcept {
    if (offline_catalog_ && !offline_catalog_->run_semantics().empty()) {
        return &offline_catalog_->run_semantics();
    }
    return nullptr;
}

bool Win32App::is_waiting_for_run_prerequisites() const noexcept {
    return offline_catalog_load_pending_ || isolated_settings_load_pending_
        || (catalog_revalidation_doc_id_ != 0 && catalog_revalidation_doc_id_ == controller_.store().document_id());
}

std::string Win32App::unavailable_run_semantics_detail() const {
    if (offline_catalog_state_ == OfflineCatalogState::Invalid) {
        return !offline_catalog_error_.empty()
            ? offline_catalog_error_
            : "Offline node catalog could not be loaded.";
    }
    const std::string path_suffix = !offline_catalog_path_.empty()
        ? (" (" + path_to_utf8(offline_catalog_path_) + ")")
        : std::string{};
    if (offline_catalog_state_ == OfflineCatalogState::Missing) {
        return "Packaged offline node catalog with embedded runSemantics is missing" + path_suffix + ".";
    }
    if (run_semantics_state_ == RunSemanticsStatus::Invalid) {
        return !run_semantics_error_.empty()
            ? run_semantics_error_
            : ("Embedded runSemantics in packaged node catalog is invalid" + path_suffix + ".");
    }
    return "Embedded runSemantics is missing from packaged node catalog" + path_suffix + ".";
}

void Win32App::cancel_pending_run_if_stale() {
    if (!pending_run_.active) return;
    if (controller_.store().document_id() != pending_run_.expected_doc_id
        || controller_.store().current_state_token() != pending_run_.expected_state_token) {
        const bool preview = pending_run_.scoped && pending_run_.scoped->frame_preview();
        if (pending_run_.scoped) abandon_frame_seek_preview(pending_run_.scoped->seek_gesture);
        pending_run_ = {};
        const bool backend_ready = (cached_exec_snap_.lifecycle == BackendLifecycle::Ready);
        if (!preview) set_notice(
            backend_ready
                ? "Queued Run canceled because the chain changed before dispatch."
                : "Queued Run canceled because the chain changed while backend was starting.",
            false
        );
        refresh_io_status();
    }
}

std::optional<BackendRunPayloadResult> Win32App::build_run_payload_for_dispatch(
    const SchemaCatalog& editor_catalog,
    const SchemaCatalog& live_catalog,
    const std::optional<ScopedRunRequest>& scoped,
    BackendPreviewMode preview_mode
) const {
    // Always ground runtime execution in the authoritative live backend catalog while passing:
    //   - current combined editor catalog (for optional schema-only role awareness)
    //   - original immutable offline catalog's embedded run_semantics() (preserved across resets)
    //   - opt-in isolated packageSettings and session execution_number
    BackendRunOptions options;
    options.editor_catalog = &editor_catalog;
    options.semantics_manifest = offline_run_semantics();
    if (isolated_settings_error_.empty() && settings_.package_settings.is_object()) {
        options.package_settings = settings_.package_settings;
    }
    options.execution_number = execution_number_;
    options.translator = &translator_;
    if (cached_dep_snap_.features_loaded) {
        options.feature_states = cached_dep_snap_.feature_states.get();
        options.packages = cached_dep_snap_.packages.get();
    }
    if (scoped) {
        const auto& store = controller_.store();
        options.preview_mode = preview_mode;
        const bool interim_seek = preview_mode == BackendPreviewMode::InterimSeek;
        if (interim_seek) options.preview_sizes = frame_seek_preview_sizes(scoped->part.node_id);
        if (scoped->preview_clip_output) {
            options.run_part = scoped->part;
            options.preview_clip_output = scoped->preview_clip_output;
            return build_backend_run_payload(store, live_catalog, options);
        }
        const auto* node = store.find_node(scoped->part.node_id);
        const auto* schema = node ? editor_catalog.find(node->schema_id) : nullptr;
        const auto* seek = schema ? find_video_seek_input(*schema) : nullptr;
        if (interim_seek && scoped->seek_order == SeekPreviewOrder::TryInterimFirst
            && (!schema || seek || !is_seek_viewer(*schema))) return std::nullopt;
        if (seek && scoped->preview_frame) {
            options.input_overrides.push_back({node->id, seek->id, JsonValue(*scoped->preview_frame)});
            if (!scoped->individual_preview) append_frame_range(options.input_overrides, node->id, *seek, *scoped->preview_frame);
        } else if (!scoped->individual_preview) {
            options.input_overrides = one_frame_run_overrides(store, editor_catalog, chrome_.seek_videos());
            // A viewer moves its upstream seek bars transiently before their values are committed.
            if (schema && is_seek_viewer(*schema) && scoped->preview_frame) {
                const auto index = store.find_node_index(node->id);
                const auto target = index ? inspect_frame_seek(store, editor_catalog, chrome_.seek_videos(), *index)
                                          : std::nullopt;
                if (interim_seek) {
                    if (!target || !target->can_seek()) return std::nullopt;
                    const auto omitted = interim_viewer_omissions(editor_catalog, *index, *schema);
                    if (!omitted) return std::nullopt;
                    for (const int input : *omitted) {
                        options.input_overrides.push_back({node->id, input, std::nullopt});
                    }
                }
                if (target && (interim_seek || target->can_run())) {
                    const int64_t requested = clamp_seek_frame(*scoped->preview_frame, target->video);
                    for (const auto& seek_source : target->sources) {
                        const auto& source = store.nodes()[seek_source.node_index];
                        const auto& videos = chrome_.seek_videos();
                        const auto video = videos.find(source.id);
                        const int64_t source_frame = clamp_seek_frame(requested,
                            video == videos.end() ? std::nullopt : std::optional<SeekVideo>{video->second});
                        append_frame_range(options.input_overrides, source.id, *seek_source.input, source_frame);
                    }
                }
            }
        }
        if (scoped->individual_preview) {
            return build_video_source_preview_payload(store, live_catalog, scoped->part.node_id, options);
        }
        options.run_part = scoped->part;
    }
    auto result = build_backend_run_payload(controller_.store(), live_catalog, options);
    result.frame_preview = scoped && scoped->frame_preview();
    return result;
}

void Win32App::dispatch_backend_run(const std::optional<ScopedRunRequest>& scoped) {
    const bool frame_preview = scoped && scoped->frame_preview();
    if (cached_dep_snap_.mutation_in_progress) {
        report_run_failure(scoped, "Cannot run chain while installing or uninstalling dependencies.");
        return;
    }
    // Always execute against the runtime's authoritative live /nodes catalog, never offline-only schemas.
    const SchemaCatalog* live_cat = live_catalog();
    if (cached_exec_snap_.lifecycle != BackendLifecycle::Ready || !live_cat) {
        report_run_failure(scoped, "Authoritative live backend /nodes catalog is not loaded yet.");
        return;
    }
    if (cached_exec_snap_.exec_status == ExecutionStatus::Paused) {
        if (!scoped) backend_.request_resume();
        return;
    }
    if (cached_exec_snap_.exec_status != ExecutionStatus::Ready) {
        report_run_failure(scoped, cached_exec_snap_.exec_status == ExecutionStatus::Killing
            ? "Cannot start because a previous executor is still stopping."
            : translator_.translate(
                "execution.previousStillRunning", "Cannot start because a previous executor is still running."));
        return;
    }
    if (!isolated_settings_error_.empty()) {
        report_run_failure(scoped, isolated_settings_error_);
        return;
    }

    const uint64_t doc_rev = preview_host_.document_revision();
    const bool already_started = scoped && frame_preview_owner_
        && frame_preview_owner_->mode != BackendPreviewMode::Ordinary
        && frame_preview_owner_->document_revision == doc_rev
        && frame_preview_owner_->node_id == scoped->part.node_id
        && frame_preview_owner_->view_ticket == scoped->maximized_view_ticket
        && frame_preview_owner_->started_frame == scoped->preview_frame;
    auto mode = scoped ? scoped->preview_mode : BackendPreviewMode::Ordinary;
    bool complete_after_interim = false;
    std::optional<BackendRunPayloadResult> projected;
    if (scoped && scoped->seek_order == SeekPreviewOrder::TryInterimFirst && !already_started) {
        // A comparison can show the released frame on side A while its other inputs still await a full render.
        projected = build_run_payload_for_dispatch(editor_catalog(), *live_cat, scoped, BackendPreviewMode::InterimSeek);
        if (projected) {
            mode = BackendPreviewMode::InterimSeek;
            complete_after_interim = true;
        }
    }
    if (!projected) projected = build_run_payload_for_dispatch(editor_catalog(), *live_cat, scoped, mode);
    if (!projected) return;
    auto& payload = *projected;
    if (!payload.ok) {
        // Core owns all graph/passthrough/sink preflight decisions (including shape mismatch and
        // lost enabled sinks). Append packaged-asset detail only when core reports no manifest loaded.
        std::string err = std::move(payload.error);
        if (offline_run_semantics() == nullptr
            && live_cat->run_semantics().empty()
            && err.find("no run-semantics manifest is loaded") != std::string::npos) {
            if (const std::string detail = unavailable_run_semantics_detail(); !detail.empty()) {
                err += "\n" + detail;
            }
        }
        report_run_failure(scoped, std::move(err));
        return;
    }

    BackendRunDiagnostics run_diags = std::move(payload.diagnostics);
    auto connected_sources = capture_connected_preview_sources(payload, scoped.has_value());
    std::vector<std::string> previewed_sources;
    if (!automatic_sources_.empty()) {
        for (const auto& id : payload.runnable_node_ids) {
            const bool canonical = !payload.frame_preview && !payload.runtime_type_exclusions.contains(id);
            if ((canonical || payload.individual_preview_node == id) && automatic_sources_.contains(id)) {
                previewed_sources.push_back(id);
            }
        }
    }
    std::string diag_notice = format_run_diagnostics_notice(run_diags);

    if (!frame_preview) clear_notices();
    for (const auto& id : payload.runnable_node_ids) chrome_.erase_preview_failure(id);
    if (frame_preview) chrome_.erase_preview_failure(scoped->part.node_id);

    // Acquire no locks across backend_ and preview_host_; each call completes independently.
    // Keep UI-thread mutations bounded, followed by one run acknowledgement.
    const uint64_t prev_run_rev = backend_.active_run_revision();
    const uint64_t prev_preview_run_rev = preview_host_.run_revision();
    if (!payload.frame_preview) bind_runtime_output_types(payload);
    bind_preview_input_signatures(payload);
    uint64_t seek_input_signature = 0u;
    if (scoped && scoped->individual_preview && scoped->preview_frame) {
        const auto signature = payload.preview_input_signatures.find(scoped->part.node_id);
        if (signature != payload.preview_input_signatures.end()) seek_input_signature = signature->second;
    }
    if (backend_.execution_revision() != cached_exec_snap_.revision) {
        node_footer_input_.observe_times(*this, backend_.snapshot());
    }
    if (mode == BackendPreviewMode::InterimSeek) {
        // A single prequeue arm accepts only newer runs for this document and node.
        if (!preview_host_.expect_sized_preview({scoped->part.node_id, doc_rev, 0u, 0u, std::nullopt})) return;
    } else if (mode == BackendPreviewMode::TerminalSeek) {
        const bool keep_interim = already_started && frame_preview_owner_->mode == BackendPreviewMode::InterimSeek
            && frame_preview_owner_->run_revision != 0u
            && frame_preview_owner_->seek_gesture == scoped->seek_gesture
            && preview_host_.retain_sized_preview_for_terminal(
                scoped->part.node_id, doc_rev, frame_preview_owner_->run_revision);
        if (!keep_interim) preview_host_.clear_sized_preview(scoped->part.node_id);
    }
    std::string rejection;
    std::shared_ptr<const AutomaticSourceTickets> adopted_sources;
    if (backend_.start_run(std::move(payload), doc_rev, &rejection, scoped ? nullptr : &adopted_sources)) {
        const uint64_t run_rev = backend_.active_run_revision();
        if (run_rev != 0 && run_rev != prev_run_rev) {
            if (!frame_preview) connected_preview_sources_.clear();
            for (auto& [id, inputs] : connected_sources) {
                connected_preview_sources_.insert_or_assign(id, ConnectedPreviewBinding{std::move(inputs), run_rev});
            }
            frame_preview_owner_.reset();
            if (frame_preview) {
                frame_preview_owner_ = FramePreviewOwner{
                    run_rev, doc_rev, scoped->part.node_id, seek_input_signature,
                    scoped->seek_gesture, mode, scoped->maximized_view_ticket, scoped->preview_frame};
            }
            if (complete_after_interim) {
                // Keep the remaining phase in the same replaceable, document-bound queue slot.
                auto completion = *scoped;
                completion.seek_order = SeekPreviewOrder::FinishAfterInterim;
                queue_run_request(std::move(completion));
                refresh_io_status();
            }
            if (scoped && maximized_preview_
                && scoped->maximized_view_ticket != 0 && scoped->maximized_view_ticket == maximized_view_ticket_
                && maximized_preview_->document_revision == doc_rev
                && maximized_preview_->run_revision == prev_preview_run_rev
                && maximized_preview_->node_id == scoped->part.node_id) {
                maximized_preview_->run_revision = run_rev;
                maximized_preview_->output_version = 0;
                maximized_preview_->broadcast_sequence = 0;
                maximized_preview_->preview_handle.clear();
            }
            if ((!scoped || !scoped->frame_preview()) && execution_number_ < std::numeric_limits<int>::max()) {
                ++execution_number_;
            }
            last_run_diagnostics_ = std::move(run_diags);
            preview_host_.on_run_started(run_rev, frame_preview, mode != BackendPreviewMode::Ordinary, adopted_sources.get());
            for (const auto& id : previewed_sources) {
                if (!adopted_sources || !adopted_sources->contains(id)) consume_automatic_source(id);
            }
            poll_preview_updates_for_render();
            if (!diag_notice.empty() && !chrome_.has_local_error) {
                set_notice(std::move(diag_notice), false);
            }
            update_preview_pane_layout();
        } else if (mode == BackendPreviewMode::InterimSeek) {
            preview_host_.clear_sized_preview(scoped->part.node_id);
        }
    } else {
        if (mode == BackendPreviewMode::InterimSeek) preview_host_.clear_sized_preview(scoped->part.node_id);
        report_run_failure(scoped, rejection.empty() ? "The backend could not start the run." : std::move(rejection));
    }
}

void Win32App::queue_run_request(std::optional<ScopedRunRequest> scoped) {
    const auto& store = controller_.store();
    pending_run_ = PendingRunRequest{true, store.document_id(), store.current_state_token(),
        cached_exec_snap_.revision, std::move(scoped)};
}

void Win32App::check_pending_run() {
    if (!pending_run_.active) return;
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_ || exiting_message_loop_) {
        pending_run_ = {};
        return;
    }
    if (cached_dep_snap_.mutation_in_progress) {
        if (pending_run_.scoped) abandon_frame_seek_preview(pending_run_.scoped->seek_gesture);
        pending_run_ = {};
        set_notice("Queued Run canceled because a dependency update is in progress.", false);
        refresh_io_status();
        return;
    }

    cancel_pending_run_if_stale();
    if (!pending_run_.active) return;

    if (!isolated_settings_load_pending_ && !isolated_settings_error_.empty()) {
        report_run_failure(pending_run_.scoped, isolated_settings_error_);
        pending_run_ = {};
        refresh_io_status();
        return;
    }

    const ExecutionSnapshot& snap = cached_exec_snap_;
    if (snap.lifecycle == BackendLifecycle::Starting || snap.lifecycle == BackendLifecycle::LoadingNodes) {
        return;
    }

    if (snap.lifecycle == BackendLifecycle::Offline || snap.lifecycle == BackendLifecycle::Error) {
        // Ignore the pre-start revision before BackendManager::control_thread_ picks up Start.
        if (snap.revision != pending_run_.armed_exec_rev) {
            const bool fatal_initial_startup = !initial_backend_ready_
                && snap.startup.is_initial_startup
                && snap.startup.stage == BackendStartupStage::Failed
                && (snap.startup.spawn_error || snap.startup.exited_during_startup || snap.startup.python_setup_failed
                    || startup_splash_active_);
            if (fatal_initial_startup) {
                pending_run_ = {};
                refresh_io_status();
                return;
            }
            report_run_failure(pending_run_.scoped, snap.last_error.empty()
                ? "The packaged backend could not start." : snap.last_error);
            pending_run_ = {};
            if (!snap.last_error.empty()) {
                cached_exec_snap_.last_error.clear();
                backend_.clear_error();
            }
            if (!chrome_.has_local_error) {
                chrome_.local_notice.clear();
            }
            refresh_io_status();
            update_preview_pane_layout();
        }
        return;
    }

    if (snap.lifecycle == BackendLifecycle::Ready) {
        if (snap.exec_status != ExecutionStatus::Ready) return;
        // Engage preflight only after one-shot background manifest & isolated settings loads settle
        // so live-first arrival never bypasses/misses embedded runSemantics or isolated options.
        if (is_waiting_for_run_prerequisites()) {
            refresh_io_status();
            return;
        }
        if ((!pending_run_.scoped || !pending_run_.scoped->preserve_focused_edit)
            && !inline_node_editor_.flush(*this, /*snapshot=*/true)) {
            pending_run_ = {};
            refresh_io_status();
            return;
        }
        if (!pending_run_.active) return;
        const PendingRunRequest req = std::move(pending_run_);
        pending_run_ = {};
        refresh_io_status();

        if (controller_.store().document_id() != req.expected_doc_id
            || controller_.store().current_state_token() != req.expected_state_token) {
            set_notice("Backend is ready, but queued Run was canceled because the chain changed.", false);
            return;
        }
        dispatch_backend_run(req.scoped);
    }
}

// ---------------------------------------------------------------------------
// Shared Scene Geometry & Active Interaction Cancel / Finalize
// ---------------------------------------------------------------------------

const GraphSceneGeometry& Win32App::synced_scene_geometry() {
    refresh_inline_image_inventory();
    scene_geometry_.sync(controller_.store(), editor_catalog(), chrome_.display_grid_spacing(),
        output_activity(), shell_scale(), chrome_.renaming_header_id());
    return scene_geometry_;
}

void Win32App::cancel_active_interaction(bool release_capture, bool restore_selection_and_sync) {
    if (canceling_interaction_) {
        return;
    }
    ScopedBoolGuard guard(canceling_interaction_, true);
    stop_viewport_zoom_motion();
    stop_canvas_drag_auto_pan();
    stop_note_wheel_scroll();
    finish_widget_resize(false);
    if (!restore_selection_and_sync) cancel_frame_seek(false);

    const DragMode prev_mode = drag_mode_;
    pane_click_pending_ = false;
    node_footer_input_.cancel_press(*this);
    pressed_edge_unlink_.reset();
    if (chrome_.pressed_output_eye) {
        chrome_.pressed_output_eye.reset();
        force_present_ = true;
    }
    set_output_eye_hover({});
    set_inline_control_hover({});
    set_preview_button_hover({});
    if (!restore_selection_and_sync) node_footer_input_.reset(*this);
    std::vector<std::string> restored_marquee_sel = std::move(marquee_initial_selection_);
    std::vector<std::string> restored_marquee_edges = std::move(marquee_initial_edge_selection_);
    if (prev_mode == DragMode::CanvasControlButton) {
        chrome_.pressed_canvas_control = CanvasControlAction::None;
        force_present_ = true;
    }

    drag_mode_ = DragMode::None;
    drag_start_mx_ = 0.0f;
    drag_start_my_ = 0.0f;
    drag_last_mx_ = 0.0f;
    drag_last_my_ = 0.0f;
    drag_start_world_x_ = 0.0;
    drag_start_world_y_ = 0.0;
    drag_start_viewport_ = {};
    drag_moved_ = false;
    drag_from_marquee_ = false;
    node_drag_started_with_control_ = false;
    node_drag_selection_.reset();
    marquee_initial_selection_.clear();
    marquee_initial_edge_selection_.clear();
    marquee_last_node_indices_.clear();
    marquee_selection_synced_ = false;
    active_drag_session_id_ = 0;
    resize_note_id_.clear();
    resize_note_orig_node_width_.reset();
    resize_note_orig_input_height_ = JsonValue::make_object();
    resize_note_coalesce_id_ = 0;
    resize_note_changed_ = false;
    scroll_note_id_.clear();
    scroll_note_start_my_ = 0.0f;
    scroll_note_start_y_css_ = 0.0f;
    scroll_note_track_span_px_ = 1.0f;
    scroll_note_max_y_css_ = 0.0f;
    if (!chrome_.scrolling_note_node_id.empty()) {
        chrome_.scrolling_note_node_id.clear();
        force_present_ = true;
    }

    canvas_authoring_.cancel_drag(chrome_);
    clear_socket_tooltip();
    clear_input_hint();
    clear_edge_routing_transient_state();
    chrome_.pressed_action = ToolbarAction::None;
    chrome_.selection_marquee = {};
    if (maximized_preview_) {
        set_maximized_viewer_button_hover(PreviewDockButton::None);
        force_present_ |= preview_pressed_btn_ != PreviewDockButton::None
            || comparison_pressed_btn_ == PreviewDockButton::Swap;
    }
    preview_pressed_btn_ = PreviewDockButton::None;
    pressed_preview_maximize_.reset();
    comparison_drag_node_.clear();
    comparison_pressed_btn_ = PreviewDockButton::None;
    if (comparison_split_draft_) {
        comparison_split_draft_.reset();
        force_present_ = true;
    }

    if (prev_mode == DragMode::DragNode || controller_.has_active_move_gesture()) {
        if (restore_selection_and_sync) {
            // Finalize an interrupted drag consistently: commits one undo entry if displaced,
            // or preserves redo/saved-token untouched if net-zero.
            if (controller_.finish_move_gesture(true)) {
                record_edge_selection_checkpoint();
                cancel_pending_run_if_stale();
            }
            update_window_title();
        } else {
            // Document switch / teardown: discard tentative gesture cleanly.
            controller_.discard_move_gesture();
        }
    }

    if (release_capture && hwnd_ && ::GetCapture() == hwnd_) {
        ::ReleaseCapture();
    }

    if (restore_selection_and_sync) {
        if (prev_mode == DragMode::MarqueeSelect) {
            const auto& store = controller_.store();
            GraphCommand sel_cmd;
            sel_cmd.type = GraphCommand::Type::SelectNodes;
            sel_cmd.old_selection = store.selected_node_ids();
            sel_cmd.new_selection = std::move(restored_marquee_sel);
            controller_.dispatch(sel_cmd);
            chrome_.set_selected_edges(std::move(restored_marquee_edges));
            chrome_.marquee_selection_revision = marquee_started_with_outline_ && store.has_selection()
                ? std::optional{store.selection_revision()} : std::nullopt;
        }
        if (prev_mode == DragMode::MarqueeSelect || prev_mode == DragMode::DragNode
            || prev_mode == DragMode::ResizeNote) {
            if (preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog())) {
                poll_preview_updates_for_render();
                update_preview_pane_layout();
            }
            update_window_title();
            sync_authoring_panel_if_visible();
        }
    }
}

bool Win32App::marquee_selection_contains(float mx, float my) {
    const auto& store = controller_.store();
    if (chrome_.marquee_selection_revision != store.selection_revision()
        || chrome_.selection_marquee.active || chrome_.canvas_interaction_locked || maximized_preview_
        || !canvas_bounds().contains(mx, my) || canvas_control_at(mx, my) != CanvasControlAction::None
        || minimap_at(mx, my)) return false;
    const auto bounds = project_selected_nodes_bounds(synced_scene_geometry(), store, canvas_screen_viewport());
    return bounds.valid() && bounds.contains(mx, my);
}

void Win32App::update_marquee_selection(float cmx, float cmy) {
    const auto& store = controller_.store();
    const auto& geom = synced_scene_geometry();
    std::vector<size_t> next_indices = CanvasAuthoringController::query_marquee_node_indices(
        geom, store, canvas_screen_viewport(),
        chrome_.selection_marquee.x0, chrome_.selection_marquee.y0, cmx, cmy
    );
    if (marquee_selection_synced_ && next_indices == marquee_last_node_indices_) {
        return;
    }
    marquee_selection_synced_ = true;
    marquee_last_node_indices_ = next_indices;

    if (next_indices != store.selected_node_indices()) {
        std::vector<std::string> next_node_ids;
        next_node_ids.reserve(next_indices.size());
        const auto& store_nodes = store.nodes();
        for (const size_t idx : next_indices) {
            next_node_ids.push_back(store_nodes[idx].id);
        }
        GraphCommand sel_cmd;
        sel_cmd.type = GraphCommand::Type::SelectNodes;
        sel_cmd.old_selection = store.selected_node_ids();
        sel_cmd.new_selection = std::move(next_node_ids);
        controller_.dispatch(sel_cmd);
    }

    // Stock React Flow selects every wire incident to any marquee-selected node (source or target).
    set_selected_edges(
        CanvasAuthoringController::collect_incident_edge_ids(store, store.selected_node_indices())
    );
}

void Win32App::select_canvas_node(std::string_view node_id, bool control) {
    const auto& store = controller_.store();
    const auto* node = store.find_node(node_id);
    if (!node || (!control && node->selected)) return;
    const bool deselect = node->selected;
    GraphCommand select;
    select.type = GraphCommand::Type::SelectNodes;
    select.old_selection = store.selected_node_ids();
    if (control) {
        select.new_selection = select.old_selection;
        if (deselect) std::erase(select.new_selection, node_id);
        else select.new_selection.emplace_back(node_id);
    } else {
        chrome_.clear_edge_selection();
        select.new_selection.emplace_back(node_id);
    }
    controller_.dispatch(select);
    if (deselect && graph_accessibility_focus_ && graph_accessibility_focus_->id == node_id
        && graph_accessibility_focus_->document == store.document_id()) {
        (void)focus_graph_accessibility({}, false);
    }
    if (preview_host_.sync_selection_from_graph(store, editor_catalog())) {
        poll_preview_updates_for_render();
        update_preview_pane_layout();
    }
    sync_authoring_panel_if_visible();
}

bool Win32App::commit_node_drag_selection(bool starting_motion) {
    const auto selection = std::exchange(node_drag_selection_, std::nullopt);
    if (!selection) return true;
    const auto& store = controller_.store();
    if (selection->document != store.document_id() || !store.find_node(selection->node)) return false;
    const bool control = query_key_modifiers().command_ctrl();
    select_canvas_node(selection->node, control);
    if (!starting_motion || !control) return true;

    node_drag_started_with_control_ = true;
    // Replace the untouched gesture with the actual Ctrl group after its selection changes.
    const auto movable = collect_movable_selected_node_ids(store, selection->node);
    return controller_.begin_move_gesture(movable, active_drag_session_id_, chrome_.display_grid_spacing());
}

bool Win32App::begin_selected_nodes_drag(
    float mx, float my, bool from_marquee, std::string_view pressed_node, bool control
) {
    const auto& store = controller_.store();
    if (!store.envelope().can_edit_and_save()) return false;
    INPUT_MESSAGE_SOURCE source{};
    const bool touch_or_pen = ::GetCurrentInputMessageSource(&source)
        && (source.deviceType == IMDT_TOUCH || source.deviceType == IMDT_PEN);
    if (control && touch_or_pen) return false;
    const auto* node = pressed_node.empty() ? nullptr : store.find_node(pressed_node);
    const auto movable = node && !node->selected ? std::vector{node->id}
        : collect_movable_selected_node_ids(store);
    if (movable.empty()) return false;
    const uint64_t session_id = next_drag_session_id_++;
    if (!controller_.begin_move_gesture(movable, session_id, chrome_.display_grid_spacing())) return false;

    drag_mode_ = DragMode::DragNode;
    drag_moved_ = false;
    drag_from_marquee_ = from_marquee;
    node_drag_started_with_control_ = false;
    node_drag_uses_css_mouse_coordinates_ = !touch_or_pen;
    drag_start_mx_ = drag_last_mx_ = mx;
    drag_start_my_ = drag_last_my_ = my;
    drag_start_viewport_ = canvas_screen_viewport();
    const auto [world_x, world_y] = node_drag_world_point(mx, my, drag_start_viewport_);
    drag_start_world_x_ = world_x;
    drag_start_world_y_ = world_y;
    active_drag_session_id_ = session_id;
    ::SetCapture(hwnd_);
    if (::GetCapture() == hwnd_) {
        if (node_drag_uses_css_mouse_coordinates_) {
            if (node) {
                node_drag_selection_.emplace(PendingNodeDragSelection{
                    store.document_id(), std::string(pressed_node)});
            }
            if (from_marquee) set_canvas_grab_cursor(false);
            else ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
        } else if (node) {
            select_canvas_node(pressed_node);
        }
        return true;
    }
    cancel_active_interaction(/*release_capture=*/false, /*restore_selection_and_sync=*/true);
    return false;
}

std::pair<double, double> Win32App::node_drag_world_point(
    float mx, float my, const Viewport& vp
) const noexcept {
    if (!node_drag_uses_css_mouse_coordinates_) {
        return {vp.screen_to_world_x(mx), vp.screen_to_world_y(my)};
    }
    // d3-drag receives Blink's integer CSS client coordinates below the menu bar.
    const double scale = shell_scale();
    const double content_top = editor_content_area().y0;
    const double x = std::floor(mx / scale);
    const double y = std::floor((my - content_top) / scale);
    // React Flow applies its viewport transform directly to browser client coordinates.
    // The canvas origin does not cancel from a drag delta when zoom changes mid-gesture.
    const auto& view = controller_.viewport();
    return {view.screen_to_world_x(x), view.screen_to_world_y(y)};
}

bool Win32App::update_active_node_drag_to_screen(float mx, float my) {
    if (drag_mode_ != DragMode::DragNode || !controller_.has_active_move_gesture()) {
        return false;
    }
    if (!drag_moved_ && !node_drag_uses_css_mouse_coordinates_
        && std::hypot(mx - drag_start_mx_, my - drag_start_my_) <= shell_scale()) {
        return false;
    }

    const Viewport vp = canvas_screen_viewport();
    if (!drag_moved_ && node_drag_uses_css_mouse_coordinates_) {
        if (mx == drag_start_mx_ && my == drag_start_my_) return false;
        auto [x, y] = node_drag_world_point(mx, my, vp);
        if (const int grid = chrome_.display_grid_spacing(); grid > 0) {
            x = round_coordinate_to_grid(x, grid);
            y = round_coordinate_to_grid(y, grid);
        }
        if (std::hypot(x - drag_start_world_x_, y - drag_start_world_y_) <= 1.0) return false;

        // React Flow records the pointer-to-node offsets on the crossing move.
        if (!commit_node_drag_selection(/*starting_motion=*/true)) {
            cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
            return false;
        }
        const auto selected_viewport = canvas_screen_viewport();
        const auto [world_x, world_y] = node_drag_world_point(mx, my, selected_viewport);
        drag_moved_ = true;
        drag_start_mx_ = drag_last_mx_ = mx;
        drag_start_my_ = drag_last_my_ = my;
        drag_start_world_x_ = world_x;
        drag_start_world_y_ = world_y;
        drag_start_viewport_ = selected_viewport;
        return false;
    }

    const auto [world_x, world_y] = node_drag_world_point(mx, my, vp);
    double total_dx = world_x - drag_start_world_x_;
    double total_dy = world_y - drag_start_world_y_;
    const bool exact_return_to_start =
        (mx == drag_start_mx_ && my == drag_start_my_ && vp == drag_start_viewport_);
    if (exact_return_to_start) {
        total_dx = 0.0;
        total_dy = 0.0;
    }
    if (mx != drag_start_mx_ || my != drag_start_my_) {
        drag_moved_ = true;
    }
    drag_last_mx_ = mx;
    drag_last_my_ = my;

    if (controller_.update_move_gesture(total_dx, total_dy)) {
        cancel_pending_run_if_stale();
        update_window_title();
        return true;
    }
    return false;
}

bool Win32App::update_active_note_resize_to_screen(float mx, float my) {
    if (drag_mode_ != DragMode::ResizeNote || resize_note_id_.empty()) {
        return false;
    }
    const NodeRecord* node = controller_.store().find_node(resize_note_id_);
    if (!node || !is_note_schema(node->schema_id) || node->is_locked
        || !controller_.store().envelope().can_edit_and_save()) {
        return false;
    }

    const Viewport vp = canvas_screen_viewport();
    const double dw = vp.screen_to_world_x(static_cast<double>(mx)) - drag_start_world_x_;
    const double dh = vp.screen_to_world_y(static_cast<double>(my)) - drag_start_world_y_;
    drag_last_mx_ = mx;
    drag_last_my_ = my;

    const double target_w = std::clamp(std::round(resize_note_start_w_ + dw), kNoteMinWidth, kNoteMaxWidth);
    const double target_h = std::clamp(std::round(resize_note_start_h_ + dh), kNoteMinBodyHeight, kNoteMaxBodyHeight);

    JsonValue next_ih = node->input_height.is_object() ? node->input_height : JsonValue::make_object();
    next_ih.set("0", target_h);

    const bool width_matches = node->node_width.has_value() && *node->node_width == target_w;
    const bool height_matches = (node->input_height == next_ih);
    if (width_matches && height_matches) {
        return false;
    }

    std::vector<AuthoringEdit> subs;
    subs.reserve(2u);
    if (!width_matches) {
        subs.push_back(AuthoringEdit::make_set_node_property(
            resize_note_id_, NodeAuthoringProperty::NodeWidth, JsonValue(target_w)
        ));
    }
    if (!height_matches) {
        subs.push_back(AuthoringEdit::make_set_node_property(
            resize_note_id_, NodeAuthoringProperty::InputHeight, std::move(next_ih)
        ));
    }
    const AuthoringApplyResult res = controller_.apply_authoring(
        AuthoringEdit::make_batch(std::move(subs), resize_note_coalesce_id_),
        editor_catalog(),
        true
    );
    if (res.ok && res.changed) {
        resize_note_changed_ = true;
        on_graph_mutated(false);
        return true;
    }
    return false;
}

void Win32App::finish_or_cancel_note_resize(bool cancel) {
    const std::string node_id = std::exchange(resize_note_id_, {});
    const std::optional<double> orig_nw = std::exchange(resize_note_orig_node_width_, std::nullopt);
    const JsonValue orig_ih = std::exchange(resize_note_orig_input_height_, JsonValue::make_object());
    const uint64_t cid = std::exchange(resize_note_coalesce_id_, 0u);
    const bool changed = std::exchange(resize_note_changed_, false);

    drag_mode_ = DragMode::None;
    drag_start_mx_ = 0.0f;
    drag_start_my_ = 0.0f;
    drag_last_mx_ = 0.0f;
    drag_last_my_ = 0.0f;
    drag_start_world_x_ = 0.0;
    drag_start_world_y_ = 0.0;
    drag_start_viewport_ = {};

    if (cancel && changed && !node_id.empty() && controller_.store().find_node(node_id)) {
        std::vector<AuthoringEdit> revert;
        revert.reserve(2u);
        revert.push_back(AuthoringEdit::make_set_node_property(
            node_id, NodeAuthoringProperty::NodeWidth,
            orig_nw.has_value() ? JsonValue(*orig_nw) : JsonValue(nullptr)
        ));
        revert.push_back(AuthoringEdit::make_set_node_property(
            node_id, NodeAuthoringProperty::InputHeight,
            orig_ih.is_object() ? orig_ih : JsonValue::make_object()
        ));
        (void)controller_.apply_authoring(
            AuthoringEdit::make_batch(std::move(revert), cid),
            editor_catalog(),
            true
        );
        on_graph_mutated(false);
    }

    if (hwnd_ && ::GetCapture() == hwnd_) {
        ScopedBoolGuard guard(canceling_interaction_, true);
        ::ReleaseCapture();
    }
    update_window_title();
    sync_authoring_panel_if_visible();
}

void Win32App::stop_note_wheel_scroll() noexcept {
    note_wheel_scroll_.cancel();
    note_wheel_target_.reset();
}

bool Win32App::note_wheel_target_is_current() const noexcept {
    const auto& store = controller_.store();
    return note_wheel_target_
        && note_wheel_target_->document == store.document_id()
        && note_wheel_target_->layout_revision == store.layout_revision()
        && note_wheel_target_->zoom == controller_.viewport().zoom
        && note_wheel_target_->page_scale == shell_scale();
}

void Win32App::set_note_wheel_offset(float& scroll_css, double position_px) {
    const auto& target = *note_wheel_target_;
    const float next = std::clamp(static_cast<float>(position_px / target.page_scale), 0.0f, target.limit_css);
    if (next == scroll_css) return;
    scroll_css = next;
    if (chrome_.hovered_note_link && chrome_.hovered_note_link->node_id == target.node_id) {
        chrome_.hovered_note_link.reset();
    }
    force_present_ = true;
}

void Win32App::scroll_note_with_wheel(
    const NodeRecord& node, const NodeGeometryEntry& entry, const Viewport& viewport, int delta
) {
    if (chrome_.editing_note_node_id == node.id) {
        stop_note_wheel_scroll();
        return;
    }
    float& scroll_css = chrome_.note_scroll_offsets[node.id];
    const auto scrollbar = compute_note_scrollbar_layout(
        entry, node, viewport, editor_catalog(), font_atlas_, scroll_css, false
    );
    if (scrollbar.max_scroll_css <= 0.0f) {
        stop_note_wheel_scroll();
        if (scroll_css != 0.0f) {
            scroll_css = 0.0f;
            force_present_ = true;
        }
        return;
    }
    if (!note_wheel_target_is_current() || note_wheel_target_->node_id != node.id
        || note_wheel_target_->limit_css != scrollbar.max_scroll_css) {
        stop_note_wheel_scroll();
        const auto& store = controller_.store();
        note_wheel_target_ = NoteWheelTarget{node.id, store.document_id(), store.layout_revision(),
            controller_.viewport().zoom, shell_scale(), scrollbar.max_scroll_css};
    }
    // Chromium applies wheel movement in the scroller's local space. The React Flow
    // CSS transform scales the painted movement without changing the scroll offset.
    const double scale = note_wheel_target_->page_scale;
    const double position = note_wheel_scroll_.wheel_subpixel(hwnd_, kTimerNoteWheel, scrollbar.clamped_scroll_css * scale,
        scrollbar.max_scroll_css * scale, scrollbar.visible_height_css * scale, delta);
    set_note_wheel_offset(scroll_css, position);
}

bool Win32App::on_note_wheel_timer(UINT_PTR timer) {
    if (timer != kTimerNoteWheel) return false;
    if (!note_wheel_target_is_current() || client_w_ == 0 || client_h_ == 0 || closing_for_render_release_
        || fatal_exit_pending_ || is_any_modal_open() || maximized_preview_
        || drag_mode_ != DragMode::None || widget_resize_
        || chrome_.editing_note_node_id == note_wheel_target_->node_id) {
        stop_note_wheel_scroll();
        return true;
    }
    const auto& target = *note_wheel_target_;
    const auto it = chrome_.note_scroll_offsets.find(target.node_id);
    if (it == chrome_.note_scroll_offsets.end()) {
        stop_note_wheel_scroll();
        return true;
    }
    const double position = note_wheel_scroll_.advance_subpixel(
        it->second * target.page_scale, target.limit_css * target.page_scale
    );
    set_note_wheel_offset(it->second, position);
    return true;
}

bool Win32App::update_active_note_scroll_thumb(float my) {
    if (drag_mode_ != DragMode::ScrollNoteThumb || scroll_note_id_.empty()) {
        return false;
    }
    const float dy = my - scroll_note_start_my_;
    const float span = std::max(1.0f, scroll_note_track_span_px_);
    const float next_y = std::clamp(
        scroll_note_start_y_css_ + (dy / span) * scroll_note_max_y_css_,
        0.0f,
        scroll_note_max_y_css_
    );
    float& cur = chrome_.note_scroll_offsets[scroll_note_id_];
    if (std::abs(next_y - cur) > 0.01f
        || (next_y == 0.0f && cur != 0.0f)
        || (next_y == scroll_note_max_y_css_ && cur != scroll_note_max_y_css_)) {
        cur = next_y;
        force_present_ = true;
        return true;
    }
    return false;
}

void Win32App::finish_note_scroll_thumb() {
    drag_mode_ = DragMode::None;
    scroll_note_id_.clear();
    scroll_note_start_my_ = 0.0f;
    scroll_note_start_y_css_ = 0.0f;
    scroll_note_track_span_px_ = 1.0f;
    scroll_note_max_y_css_ = 0.0f;
    if (!chrome_.scrolling_note_node_id.empty()) {
        chrome_.scrolling_note_node_id.clear();
        force_present_ = true;
    }
    if (hwnd_ && ::GetCapture() == hwnd_) {
        ScopedBoolGuard guard(canceling_interaction_, true);
        ::ReleaseCapture();
    }
}

void Win32App::activate_note_link(const NoteLinkTarget& link) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (link.kind == NoteLinkKind::NodeSchemaDocs) {
        request_node_documentation(link.target);
        return;
    }
    const auto safe_url = sanitize_approved_http_url(link.target);
    if (!safe_url.has_value()) {
        set_notice("Blocked unsafe link in Note (only http:// and https:// URLs are allowed).", true);
        return;
    }
    const std::wstring wurl = utf8_to_wide(*safe_url);
    if (wurl.empty()) {
        set_notice("Could not decode URL from Note.", true);
        return;
    }
    action_help_open_url(wurl.c_str());
}

// ---------------------------------------------------------------------------
// Authoring Panel Lazy Creation, Visibility-Gated Sync & Action Dispatch
// ---------------------------------------------------------------------------

bool Win32App::ensure_authoring_panel_created() {
    if (authoring_panel_.is_created()) {
        return true;
    }
    if (!hwnd_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return false;
    }
    // Pass explicit disjoint WM_APP+4 (RenderWorker owns WM_APP+3).
    if (!authoring_panel_.create(hinstance_, hwnd_, kWmAppAuthoringEvent)) {
        set_notice("Could not initialize native authoring panels.", true);
        return false;
    }
    authoring_panel_.set_open_dialog_host(
        &open_dialog_session_,
        [this](std::string_view key) { return last_input_directory(key); },
        [this](std::string key, std::string directory) {
            if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
            remember_input_directory(std::move(key), std::move(directory));
        }
    );
    return true;
}

void Win32App::sync_authoring_panel_if_visible() {
    if (!authoring_panel_.is_created()) {
        return;
    }
    // Strictly skip syncing while both modeless tool windows are hidden (zero hidden work).
    if (!authoring_panel_.is_palette_visible() && !authoring_panel_.is_inspector_visible()) {
        return;
    }
    authoring_panel_.sync_state(controller_.store(), editor_catalog_, editor_catalog_rev_);
}

void Win32App::open_palette_at(std::optional<std::pair<double, double>> world_pos, std::optional<PortRef> anchor) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || maximized_preview_ || is_any_modal_open() || !editor_catalog_
        || !controller_.store().envelope().can_edit_and_save()) {
        return;
    }
    inline_node_editor_.finish(*this, true);
    shell_.dismiss_popups();
    clear_socket_tooltip();
    clear_input_hint();
    const auto rect = canvas_bounds();
    if (!rect.valid()) return;
    const Viewport vp = canvas_screen_viewport();
    const std::pair<double, double> drop_client = world_pos.has_value()
        ? std::make_pair(vp.world_to_screen_x(world_pos->first), vp.world_to_screen_y(world_pos->second))
        : std::make_pair(static_cast<double>(rect.center_x()), static_cast<double>(rect.center_y()));
    const double open_scale = static_cast<double>(shell_scale());
    const POINT point{static_cast<LONG>(std::lround(drop_client.first)),
                      static_cast<LONG>(std::lround(drop_client.second))};
    const auto doc = controller_.store().document_id();
    auto choices = pane_palette_candidates(controller_.store(), *editor_catalog_, anchor);
    pane_search_anchor_ = anchor;
    pane_search_runtime_revision_ = controller_.store().runtime_output_revision();
    pane_search_catalog_revision_ = editor_catalog_rev_;
    pane_search_.set_translator(translator_);
    if (anchor) {
        pane_search_.set_filter_library(nullptr, {});
    } else {
        // An empty canvas's search also offers the Filter Library: "Add filter..." and, once the library has
        // loaded the catalog, the entries that can be installed. The window opens after the popup has gone.
        pane_search_.set_filter_library(backend_.filter_job_snapshot().catalog, [this](std::string identifier) {
            filter_library_request_entry_ = std::move(identifier);
            ::PostMessageW(hwnd_, WM_COMMAND, kEditorShellFilterLibraryCommand, 0);
        });
    }
    pane_search_.show(hwnd_, hinstance_, point, rect, shell_scale(), shell_.theme(), editor_catalog_,
        std::move(choices), shell_.favorites(),
        [this, doc, drop_client, open_scale, anchor = std::move(anchor)](PanePaletteRow row) {
            if (controller_.store().document_id() != doc || closing_for_render_release_
                || destroy_window_called_ || fatal_exit_pending_) return;
            // Stock usePaneNodeSearchMenu.tsx projects the saved drop point at selection time via
            // screenToFlowPosition({ x, y }) with current snap-to-grid, independent of popup shifts.
            const double current_scale = static_cast<double>(shell_scale());
            const double scale_ratio = (open_scale > 0.0 && current_scale > 0.0 && current_scale != open_scale)
                ? (current_scale / open_scale) : 1.0;
            const Viewport select_vp = canvas_screen_viewport();
            const int grid = chrome_.display_grid_spacing();
            const double world_x = snap_coordinate_to_grid(
                select_vp.screen_to_world_x(drop_client.first * scale_ratio), grid);
            const double world_y = snap_coordinate_to_grid(
                select_vp.screen_to_world_y(drop_client.second * scale_ratio), grid);
            std::string error;
            auto edit = pane_palette_edit(controller_.store(), editor_catalog(), anchor, row,
                                          world_x, world_y, error);
            if (!edit) {
                set_notice(std::move(error), true);
                return;
            }
            AuthoringAction action;
            action.kind = AuthoringAction::Kind::ApplyEdit;
            action.edit = std::move(*edit);
            dispatch_authoring_actions({std::move(action)});
        });
}

void Win32App::open_inspector() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (!ensure_authoring_panel_created()) {
        return;
    }
    // Synchronize state right before showing so inspector reflects current node, inputs & dirty state.
    authoring_panel_.sync_state(controller_.store(), editor_catalog_, editor_catalog_rev_);
    authoring_panel_.show_inspector();
}

void Win32App::drain_authoring_actions() {
    if (!authoring_panel_.is_created()) {
        return;
    }
    const auto actions = authoring_panel_.take_actions();
    if (!actions.empty()) {
        dispatch_authoring_actions(actions);
    }
    // Also honors AuthoringPanel's force_inspector_resync_ when switching input slots while visible.
    sync_authoring_panel_if_visible();
}

void Win32App::on_graph_mutated(bool selection_may_have_changed) {
    observe_authored_graph_change();
    if (!maximized_preview_ && input_hint_ && !input_hint_->from_focus) clear_input_hint();
    if (maximized_preview_) layout_maximized_frame_seek(preview_modal_.outer_rect, shell_scale());
    canvas_authoring_.reconcile_chrome(controller_.store(), chrome_);
    record_edge_selection_checkpoint();
    if (source_content_ != controller_.store().content_revision()) discard_changed_connected_previews();
    if (preview_failure_content_ != controller_.store().content_revision()) {
        chrome_.clear_preview_failures();
    }
    if (selection_may_have_changed && controller_.store().topology_revision() != ncnn_probe_topology_revision_)
        probe_missing_ncnn_companions();
    if (chrome_.erase_seek_videos_if([&](const auto& value) {
        const auto& store = controller_.store();
        const auto index = store.find_node_index(value.first);
        if (index && (!value.second.source_file
            || effective_source_file(store, editor_catalog(), *index) == value.second.source_file)) return false;
        backend_.clear_node_cache(value.first);
        preview_host_.invalidate_source_preview(value.first);
        cancel_seeks_for_source_change(value.first);
        return true;
    }) > 0u) {
        force_present_ = true;
    }
    std::erase_if(chrome_.note_scroll_offsets, [&](const auto& kv) {
        return controller_.store().find_node(kv.first) == nullptr;
    });
    auto reconcile_note_link = [&](std::optional<UiChromeState::NoteLinkRef>& ref) {
        if (!ref.has_value()) return;
        const NodeRecord* n = controller_.store().find_node(ref->node_id);
        if (!n || !is_note_schema(n->schema_id) || resolve_note_mode(*n) != NoteEditorMode::Markdown) {
            ref.reset();
            force_present_ = true;
        }
    };
    reconcile_note_link(chrome_.hovered_note_link);
    reconcile_note_link(chrome_.focused_note_link);
    cancel_pending_run_if_stale();
    sync_automatic_source_previews();
    if (!chrome_.individual_output_sources.empty() || cached_exec_snap_.exec_status == ExecutionStatus::Paused) {
        update_chain_animation_timer();
    }
    update_window_title();
    if (selection_may_have_changed) {
        if (preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog())) {
            poll_preview_updates_for_render();
            update_preview_pane_layout();
        }
    }
    sync_authoring_panel_if_visible();
}

void Win32App::dispatch_authoring_actions(const std::vector<AuthoringAction>& actions) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    for (const auto& act : actions) {
        switch (act.kind) {
            case AuthoringAction::Kind::None:
                break;
            case AuthoringAction::Kind::ApplyEdit: {
                if (!controller_.store().envelope().can_edit_and_save()) {
                    const auto& reason = controller_.store().envelope().read_only_reason;
                    set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
                    break;
                }
                if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
                    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
                }
                const auto checkpoint_selection = edge_selection_checkpoint_token_ == controller_.store().current_state_token()
                    ? std::span<const std::string>{edge_selection_checkpoint_} : std::span<const std::string>{};
                const AuthoringApplyResult res = controller_.apply_authoring(act.edit, editor_catalog(), true, checkpoint_selection);
                if (!res.ok) {
                    set_notice(res.error.empty() ? "Could not apply graph edit." : res.error, true);
                } else if (res.changed) {
                    const bool sel_changed = (act.edit.kind == AuthoringEdit::Kind::AddNode
                        || act.edit.kind == AuthoringEdit::Kind::ExtractInputValue
                        || act.edit.kind == AuthoringEdit::Kind::DeleteNodes
                        || act.edit.kind == AuthoringEdit::Kind::DuplicateNodes
                        || act.edit.kind == AuthoringEdit::Kind::PasteClipboardChain
                        || act.edit.kind == AuthoringEdit::Kind::AddEdgeBreakpoint
                        || act.edit.kind == AuthoringEdit::Kind::RemoveEdgeBreakpoint
                        || act.edit.kind == AuthoringEdit::Kind::InsertNodeOnEdge
                        || act.edit.kind == AuthoringEdit::Kind::Batch);
                    on_graph_mutated(sel_changed);
                }
                if (res.ok && (act.edit.kind == AuthoringEdit::Kind::SetNodeInput
                    || act.edit.kind == AuthoringEdit::Kind::ResetNodeInput
                    || act.edit.kind == AuthoringEdit::Kind::ClearStoredPath)) {
                    const bool picked = act.edit.value && act.edit.value->is_string();
                    probe_ncnn_companion(act.edit.target_node_id, picked ? std::optional{act.edit.input_id} : std::nullopt);
                }
                break;
            }
            case AuthoringAction::Kind::SelectNodes: {
                const auto prev_sel = controller_.store().selected_node_ids();
                if (prev_sel != act.node_ids) {
                    GraphCommand cmd;
                    cmd.type = GraphCommand::Type::SelectNodes;
                    cmd.old_selection = prev_sel;
                    cmd.new_selection = act.node_ids;
                    controller_.dispatch(cmd);
                    if (preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog())) {
                        poll_preview_updates_for_render();
                        update_preview_pane_layout();
                    }
                    sync_authoring_panel_if_visible();
                }
                break;
            }
            case AuthoringAction::Kind::SelectEdge:
                if (act.edge_id.empty()) chrome_.clear_edge_selection();
                else set_selected_edges({act.edge_id});
                break;
            case AuthoringAction::Kind::SelectEdges:
                set_selected_edges(act.edge_ids);
                break;
            case AuthoringAction::Kind::OpenPalette:
                if (act.has_world_pos) {
                    open_palette_at(std::make_pair(act.world_x, act.world_y), act.palette_anchor);
                } else {
                    open_palette_at(std::nullopt);
                }
                break;
            case AuthoringAction::Kind::OpenInspector:
                open_inspector();
                break;
            case AuthoringAction::Kind::DismissPanel:
                if (hwnd_ && ::IsWindow(hwnd_)) {
                    ::SetFocus(hwnd_);
                }
                break;
            case AuthoringAction::Kind::Undo:
                action_undo();
                break;
            case AuthoringAction::Kind::Redo:
                action_redo();
                break;
            case AuthoringAction::Kind::Save:
                action_save();
                break;
            case AuthoringAction::Kind::StatusNotice:
                set_notice(act.message, act.is_error);
                break;
            case AuthoringAction::Kind::Cut:
                action_cut();
                break;
            case AuthoringAction::Kind::Copy:
                action_copy();
                break;
            case AuthoringAction::Kind::Paste:
                action_paste();
                break;
            case AuthoringAction::Kind::Duplicate:
                action_duplicate(false);
                break;
            case AuthoringAction::Kind::DuplicateWithInputs:
                action_duplicate(true);
                break;
            case AuthoringAction::Kind::SelectAll:
                action_select_all();
                break;
        }
    }
}

// ---------------------------------------------------------------------------
// Docked Zoomable Preview Pane Lifecycle & Layout
// ---------------------------------------------------------------------------

bool Win32App::is_preview_pane_open() const noexcept {
    if (preview_user_hidden_) {
        return false;
    }
    return preview_user_requested_dock_ || (!inline_preview_layout_
        && (preview_has_ready_image_ || provisional_dock_has_image_ || preview_has_available_preview_));
}

float Win32App::shell_scale() const noexcept {
    return shell_.active() ? monitor_scale_ * renderer_zoom_factor_ : 1.0f;
}

preview::PaneRect Win32App::canvas_area() const noexcept {
    if (shell_.active()) {
        return layout_editor_shell(client_w_, client_h_, shell_scale(),
            shell_.selector_width(), shell_.menu_bar_height()).graph_area;
    }
    return {0.0f, kTopBarHeight, static_cast<float>(client_w_),
            std::max(kTopBarHeight, static_cast<float>(client_h_) - kBottomBarHeight)};
}

preview::PaneRect Win32App::editor_content_area() const noexcept {
    return {0.0f, static_cast<float>(shell_.menu_bar_height()),
            static_cast<float>(client_w_), static_cast<float>(client_h_)};
}

preview::PaneRect Win32App::canvas_bounds() const noexcept {
    auto rect = canvas_area();
    if (preview_dock_.visible) rect.x1 = std::max(rect.x0, preview_dock_.splitter_rect.x0);
    return rect;
}

preview::PaneRect Win32App::canvas_overlay_bounds(preview::PaneRect bounds) const noexcept {
    const float dx = static_cast<float>(canvas_scroll_.first * shell_scale());
    const float dy = static_cast<float>(canvas_scroll_.second * shell_scale());
    return {bounds.x0 - dx, bounds.y0 - dy, bounds.x1 - dx, bounds.y1 - dy};
}

Viewport Win32App::canvas_screen_viewport() const noexcept {
    Viewport local = controller_.viewport();
    // The outer canvas scroll is independent of the saved graph transform.
    local.pan_by(-canvas_scroll_.first, -canvas_scroll_.second);
    if (!shell_.active()) return local;
    const auto area = canvas_area();
    const double scale = shell_scale();
    return {area.x0 + local.x * scale, area.y0 + local.y * scale, local.zoom * scale};
}

void Win32App::reveal_graph_keyboard_bounds(const preview::PaneRect& bounds) {
    const auto canvas = canvas_bounds();
    if (!bounds.valid() || !canvas.valid()) return;
    const auto nearest_edge = [](float start, float end, float clip_start, float clip_end) {
        const double leading = static_cast<double>(start) - clip_start;
        const double trailing = static_cast<double>(end) - clip_end;
        // Keep the scroll when the target fits or spans both sides of the clip.
        if ((leading <= 0.0 && trailing >= 0.0) || (leading >= 0.0 && trailing <= 0.0)) return 0.0;
        return std::abs(leading) <= std::abs(trailing) ? leading : trailing;
    };
    const double scale = shell_scale();
    const double x = canvas_scroll_.first + nearest_edge(bounds.x0, bounds.x1, canvas.x0, canvas.x1) / scale;
    const double y = canvas_scroll_.second + nearest_edge(bounds.y0, bounds.y1, canvas.y0, canvas.y1) / scale;
    const std::pair next{std::max(0.0, std::round(x)), std::max(0.0, std::round(y))};
    if (next != canvas_scroll_) stop_viewport_zoom_motion();
    set_canvas_scroll(next);
}

void Win32App::set_canvas_scroll(std::pair<double, double> scroll) {
    if (scroll == canvas_scroll_) return;
    canvas_scroll_ = scroll;
    clear_input_hint();
    clear_socket_tooltip();
    chrome_.hovered_canvas_control = CanvasControlAction::None;
    force_present_ = true;
    graph_accessibility_.structure_changed();
}

void Win32App::clamp_canvas_scroll() {
    if (canvas_scroll_ == std::pair{0.0, 0.0}) return;
    const auto canvas = canvas_bounds();
    if (!canvas.valid()) return;
    const auto& geometry = synced_scene_geometry();
    if (geometry.empty()) {
        set_canvas_scroll({});
        return;
    }
    const auto viewport = canvas_screen_viewport();
    const double scale = shell_scale();
    const double right = viewport.world_to_screen_x(geometry.bounds_max_x());
    const double bottom = viewport.world_to_screen_y(geometry.bounds_max_y());
    const double max_x = std::max(0.0, std::round(canvas_scroll_.first + (right - canvas.x1) / scale));
    const double max_y = std::max(0.0, std::round(canvas_scroll_.second + (bottom - canvas.y1) / scale));
    set_canvas_scroll({std::min(canvas_scroll_.first, max_x), std::min(canvas_scroll_.second, max_y)});
}

float Win32App::visible_canvas_width() const noexcept {
    return canvas_bounds().width();
}

float Win32App::canvas_hit_height() const noexcept {
    // The retained graph helpers still use their legacy bottom inset.
    return canvas_bounds().y1 + kBottomBarHeight;
}

std::optional<size_t> Win32App::canvas_node_at(float x, float y) {
    if (!canvas_bounds().contains(x, y)) return std::nullopt;
    const auto& geometry = synced_scene_geometry();
    const auto& store = controller_.store();
    const auto viewport = canvas_screen_viewport();
    const float height = canvas_hit_height();
    return hit_test_visible_node(geometry, store, viewport, x, y, height, chrome_);
}

Viewport Win32App::fit_canvas_viewport() {
    if (!shell_.active()) {
        return compute_fit_viewport(synced_scene_geometry(), visible_canvas_width(), static_cast<float>(client_h_));
    }
    const auto rect = canvas_bounds();
    return compute_fit_viewport(synced_scene_geometry(), rect.width() / shell_scale(),
                                rect.height() / shell_scale(), 0.0f, 0.0f);
}

bool Win32App::zoom_canvas_at(double x, double y, double factor, ViewportZoomInput input) {
    pane_search_.dismiss(true);
    if (shell_.active()) {
        const auto area = canvas_area();
        const double scale = shell_scale();
        x = (x - area.x0) / scale;
        y = (y - area.y0) / scale;
    }
    return zoom_view_at(x + canvas_scroll_.first, y + canvas_scroll_.second, factor, input);
}

Win32App::ViewportZoomInput Win32App::wheel_zoom_input(int delta, bool ctrl) {
    const auto now = ViewportMotionClock::now();
    const bool fractional = delta % WHEEL_DELTA != 0;
    if (fractional) precise_wheel_until_ = now + kWheelBurstIdle;
    INPUT_MESSAGE_SOURCE source{};
    // Only confirmed whole-notch hardware mouse messages get synthesized motion.
    const bool detent = !ctrl && !fractional && now >= precise_wheel_until_
        && drag_mode_ == DragMode::None && !::GetCapture() && ::GetCurrentInputMessageSource(&source)
        && source.deviceType == IMDT_MOUSE && source.originId == IMO_HARDWARE;
    return detent ? ViewportZoomInput::Detent : ViewportZoomInput::Wheel;
}

bool Win32App::zoom_view_at(double x, double y, double factor, ViewportZoomInput input, std::optional<uint64_t> view_ticket) {
    const auto& view = view_ticket ? modal_preview_viewport_.view() : controller_.viewport();
    const bool wheel = input == ViewportZoomInput::Wheel || input == ViewportZoomInput::Detent;
    const bool compound = wheel && viewport_zoom_motion_ && viewport_zoom_motion_->input == ViewportZoomInput::Detent
        && viewport_zoom_motion_->view_ticket == view_ticket;
    // Accumulate wheel messages at their exact destination even when the last detent is still easing.
    Viewport target = compound ? viewport_zoom_motion_->target : view;
    const bool changed = view_ticket ? preview::MaximizedPreviewViewport::zoom_around(target, x, y, factor)
        : target.zoom_around(x, y, factor);
    if (!changed) return false;
    const auto now = ViewportMotionClock::now();
    if (compound && input == ViewportZoomInput::Detent) advance_viewport_zoom_motion(now);
    if ((input == ViewportZoomInput::Detent || input == ViewportZoomInput::DoubleClick)
        && begin_viewport_zoom_motion(view, target, input, now, view_ticket)) return true;
    stop_viewport_zoom_motion();
    return view_ticket ? modal_preview_viewport_.set_view(target)
        : controller_.set_viewport(target, /*interactive=*/input != ViewportZoomInput::Direct);
}

bool Win32App::can_animate_viewport(std::optional<uint64_t> view_ticket) const noexcept {
    const bool same_view = view_ticket
        ? maximized_preview_ && *view_ticket == maximized_view_ticket_ && modal_preview_info_.has_image
        : !maximized_preview_;
    return same_view && hwnd_ && render_lifecycle_ == RenderLifecycle::Ready && client_w_ > 0 && client_h_ > 0
        && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_
        && drag_mode_ == DragMode::None && !is_any_modal_open()
        && modal_loop_depth_ == 0 && ::GetForegroundWindow() == hwnd_ && ::IsWindowVisible(hwnd_) && !::IsIconic(hwnd_);
}

bool Win32App::begin_viewport_zoom_motion(
    const Viewport& start, const Viewport& target, ViewportZoomInput input,
    ViewportMotionClock::time_point now, std::optional<uint64_t> view_ticket
) {
    if (!can_animate_viewport(view_ticket) || start == target) return false;
    BOOL enabled = TRUE;
    (void)::SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &enabled, 0);
    if (!enabled) return false;
    const auto duration = input == ViewportZoomInput::DoubleClick ? kCanvasDoubleClickDuration : kWheelDetentDuration;
    // Present completion normally paces sampling. This timer also completes the exact
    // endpoint if the surface cannot present an intermediate frame.
    if (!::SetTimer(hwnd_, kTimerViewportZoomDeadline, static_cast<UINT>(duration.count()), nullptr)) return false;
    viewport_zoom_motion_ = ViewportZoomMotion{start, target, now, duration, input, view_ticket, 0u};
    render_worker_.set_present_wake_enabled(true);
    force_present_ = true;
    return true;
}

void Win32App::advance_viewport_zoom_motion(ViewportMotionClock::time_point now) {
    if (!viewport_zoom_motion_) return;
    const auto& motion = *viewport_zoom_motion_;
    const bool maximized = motion.view_ticket.has_value();
    if (!can_animate_viewport(motion.view_ticket)) {
        stop_viewport_zoom_motion();
        return;
    }
    const double t = std::clamp(std::chrono::duration<double>(now - motion.began) / motion.duration, 0.0, 1.0);
    const double tail = 1.0 - t;
    const double eased = motion.input == ViewportZoomInput::Detent ? 1.0 - tail * tail * tail
        : t < 0.5 ? 4.0 * t * t * t : 1.0 - 4.0 * tail * tail * tail;
    const auto next = interpolate_viewport_zoom(motion.start, motion.target, eased);
    if (t >= 1.0) stop_viewport_zoom_motion();
    if (maximized) {
        force_present_ |= modal_preview_viewport_.set_view(next);
        return;
    }
    if (!controller_.set_viewport(next, /*interactive=*/true)) return;
    force_present_ = true;
    if (chrome_.hovered_port) {
        POINT pointer{};
        if (::GetCursorPos(&pointer) && ::WindowFromPoint(pointer) == hwnd_ && ::ScreenToClient(hwnd_, &pointer)) {
            on_mouse_move(static_cast<float>(pointer.x), static_cast<float>(pointer.y));
        }
    }
}

void Win32App::stop_viewport_zoom_motion() noexcept {
    if (!viewport_zoom_motion_) return;
    viewport_zoom_motion_.reset();
    render_worker_.set_present_wake_enabled(maximized_viewer_motion_.has_value());
    if (hwnd_) ::KillTimer(hwnd_, kTimerViewportZoomDeadline);
}

void Win32App::update_shell_layout() {
    stop_viewport_zoom_motion();
    // The viewer reanchors open hints to its presented buttons after a resize.
    if (!maximized_preview_ || !client_w_ || !client_h_) clear_input_hint();
    if (shell_.active()) {
        const float scale = shell_scale();
        shell_.layout_menu_bar(client_w_, client_h_, !fullscreen_state_.active && !preview_fullscreen_);
        shell_.layout(layout_editor_shell(client_w_, client_h_, scale,
            shell_.selector_width(), shell_.menu_bar_height()), scale);
        sync_shell_usage_source();
    }
    node_docs_.set_editor_scale(shell_scale());
    update_preview_pane_layout();
    if (client_w_ > 0 && client_h_ > 0) {
        if (maximized_preview_) {
            layout_maximized_frame_seek(editor_content_area(), shell_scale());
        }
        inline_node_editor_.synchronize(*this);
    }
}

void Win32App::sync_shell_header(std::optional<unsigned> stop_spinner_step) {
    if (!shell_.active()) return;
    const auto& exec = cached_exec_snap_;
    const bool ready = exec.lifecycle == BackendLifecycle::Ready;
    const bool running = exec.exec_status == ExecutionStatus::Running;
    const bool paused = exec.exec_status == ExecutionStatus::Paused;
    const bool stopping = exec.exec_status == ExecutionStatus::Killing;
    const bool offline = exec.lifecycle == BackendLifecycle::Offline || exec.lifecycle == BackendLifecycle::Error;
    const bool dep_mutating = cached_dep_snap_.mutation_in_progress;
    const bool can_run = !dep_mutating && (!running || exec.frame_preview) && !stopping
        && (ready || (offline && !controller_.store().nodes().empty()));
    std::string startup_status_buf;
    std::string_view status = chrome_.io_status;
    if (chrome_.has_local_error && !chrome_.local_notice.empty()) status = chrome_.local_notice;
    else if (!exec.last_error.empty()) status = exec.last_error;
    else if (dep_mutating && !cached_dep_snap_.last_status_message.empty()) status = cached_dep_snap_.last_status_message;
    else if (stopping) status = exec.status_text;
    else if (!chrome_.has_local_error && !chrome_.local_notice.empty()) status = chrome_.local_notice;
    else if (exec.lifecycle == BackendLifecycle::Starting || exec.lifecycle == BackendLifecycle::LoadingNodes) {
        startup_status_buf = localized_backend_startup_status();
        status = startup_status_buf;
    } else if (running || paused) status = exec.status_text;
    const bool active_full_run = ready && !exec.frame_preview && (running || paused);
    const unsigned step = stopping
        ? stop_spinner_step.value_or(
            static_cast<unsigned>((::GetTickCount64() / static_cast<uint64_t>(kChainAnimIntervalMs)) % 12u))
        : 0u;
    shell_.set_header(can_run, active_full_run && running, active_full_run, paused && !exec.frame_preview,
        status, stopping, step);
}

void Win32App::sync_shell_usage_source(std::optional<bool> visible_override) {
    if (!shell_.active()) return;
    const bool alive = hwnd_ != nullptr
        && !startup_failure_exit_pending_
        && !closing_for_render_release_
        && !destroy_window_called_
        && !fatal_exit_pending_;
    const bool shown = visible_override.has_value()
        ? *visible_override
        : (alive && ::IsWindowVisible(hwnd_) != FALSE);
    const bool active = alive
        && shown
        && !::IsIconic(hwnd_)
        && client_w_ > 0u
        && client_h_ > 0u
        && !startup_splash_active_
        && !maximized_preview_.has_value();
    const bool ready = cached_exec_snap_.lifecycle == BackendLifecycle::Ready
        && cached_exec_snap_.owned_backend
        && cached_exec_snap_.port != 0u;
    shell_.set_usage_source(ready ? cached_exec_snap_.port : 0u, active && ready);
}

void Win32App::add_sidebar_node(std::string_view schema, std::optional<EditorShell::Drop> drop) {
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) return;
    inline_node_editor_.finish(*this);
    const auto rect = canvas_bounds();
    if (!rect.valid()) return;
    const Viewport vp = canvas_screen_viewport();
    double x = vp.screen_to_world_x(rect.center_x());
    double y = vp.screen_to_world_y(rect.center_y());
    if (drop) {
        const float mx = static_cast<float>(drop->client.x);
        const float my = static_cast<float>(drop->client.y);
        if (!rect.contains(mx, my)) return;
        const int grid = chrome_.display_grid_spacing();
        x = round_coordinate_to_grid(vp.screen_to_world_x(mx) - drop->grab_x, grid);
        y = round_coordinate_to_grid(vp.screen_to_world_y(my) - drop->grab_y, grid);
    }
    AuthoringAction action;
    action.kind = AuthoringAction::Kind::ApplyEdit;
    action.edit = AuthoringEdit::make_add_node(std::string(schema), x, y);
    dispatch_authoring_actions({std::move(action)});
    ::SetFocus(hwnd_);
}

preview::PreviewDisplayInfo Win32App::update_preview_pane_layout() {
    if (maximized_preview_
        && (maximized_preview_->document_revision != preview_host_.document_revision()
            || maximized_preview_->run_revision != preview_host_.run_revision()
            || !controller_.store().find_node(maximized_preview_->node_id))) {
        close_maximized_preview();
    }

    preview::PreviewDisplayInfo info = preview_host_.display_info();
    preview_has_available_preview_ = info.has_available_preview;
    inline_preview_layout_.reset();
    if (!info.node_id.empty()) {
        inline_preview_layout_ = resolve_inline_preview_layout(
            synced_scene_geometry(), controller_.store(), editor_catalog(), canvas_screen_viewport(),
            info.node_id, info.has_image || info.has_available_preview || info.showing_provisional
                ? std::optional<int>{info.output_id} : std::nullopt);
    }

    const bool open = is_preview_pane_open();
    preview_dock_ = compute_preview_dock_layout(
        canvas_area(),
        open,
        preview_pane_width_dip_,
        has_active_error_banner(),
        info,
        shell_scale()
    );
    const auto canvas = canvas_bounds();
    if (shell_.active()) chrome_.canvas_bounds = canvas;
    chrome_.canvas_overlay_bounds = canvas_scroll_ == std::pair{0.0, 0.0}
        ? std::nullopt : std::optional{canvas_overlay_bounds(canvas)};
    chrome_.dpi_scale = shell_scale();
    if (maximized_preview_) pane_search_.dismiss();
    else pane_search_.layout(canvas, shell_scale());

    const bool dock_visible = preview_dock_.visible && (!maximized_preview_ || maximized_viewer_motion_);
    if (dock_visible) preview_host_.set_pane_rect(preview_dock_.image_rect, 1.0);
    preview_host_.set_visible(dock_visible);
    preview_host_.set_user_hidden(!dock_visible);
    if (!dock_visible && !maximized_preview_) {
        preview_hovered_btn_ = PreviewDockButton::None;
        preview_pressed_btn_ = PreviewDockButton::None;
    }
    return info;
}

const PreviewDockLayout& Win32App::active_preview_layout() const noexcept {
    return maximized_preview_ ? preview_modal_ : preview_dock_;
}

bool Win32App::owns_uploaded_preview(const preview::PreviewDisplayInfo& info) const noexcept {
    return preview_has_ready_image_ && preview_texture_producer_ && info.displayed_producer
        && preview_texture_producer_->same_output(*info.displayed_producer);
}

bool Win32App::owns_uploaded_provisional_dock(const preview::PreviewDisplayInfo& info) const noexcept {
    if (!provisional_dock_has_image_ || !provisional_dock_producer_
        || !info.showing_provisional
        || info.provisional_slot != preview::kProvisionalDockTextureSlot
        || !info.provisional_producer
        || !provisional_dock_producer_->same_output(*info.provisional_producer)) {
        return false;
    }
    if (preview_has_ready_image_ && preview_texture_producer_
        && provisional_superseded_by_committed(*provisional_dock_producer_, *preview_texture_producer_)) {
        return false;
    }
    return true;
}

bool Win32App::owns_uploaded_provisional_inline(const preview::InlinePreviewFrame& frame) const noexcept {
    if (!provisional_inline_has_image_ || !provisional_inline_producer_
        || !frame.provisional_texture.valid
        || frame.clear_provisional_texture
        || frame.provisional_slot != preview::kProvisionalInlineTextureSlot
        || !provisional_inline_producer_->same_output(frame.provisional_texture.producer)) {
        return false;
    }
    if (frame.texture.valid
        && provisional_superseded_by_committed(frame.provisional_texture.producer, frame.texture.producer)) {
        return false;
    }
    return true;
}

bool Win32App::clear_provisional_dock_texture() {
    const bool has_pending_upload =
        preview::kProvisionalDockTextureSlot < pending_render_preview_updates_.size()
        && pending_render_preview_updates_[preview::kProvisionalDockTextureSlot].kind == PreviewTextureOpKind::Upload;
    if (!provisional_dock_has_image_ && !provisional_dock_producer_ && !has_pending_upload) {
        return false;
    }
    ++provisional_dock_texture_gen_;
    provisional_dock_has_image_ = false;
    provisional_dock_producer_.reset();
    queue_preview_texture_update(
        preview::kProvisionalDockTextureSlot,
        {PreviewTextureOpKind::Clear, provisional_dock_texture_gen_, {}}
    );
    force_present_ = true;
    return true;
}

bool Win32App::clear_provisional_inline_texture() {
    const bool has_pending_upload =
        preview::kProvisionalInlineTextureSlot < pending_render_preview_updates_.size()
        && pending_render_preview_updates_[preview::kProvisionalInlineTextureSlot].kind == PreviewTextureOpKind::Upload;
    if (!provisional_inline_has_image_ && !provisional_inline_producer_ && !has_pending_upload) {
        return false;
    }
    ++provisional_inline_texture_gen_;
    provisional_inline_has_image_ = false;
    provisional_inline_producer_.reset();
    queue_preview_texture_update(
        preview::kProvisionalInlineTextureSlot,
        {PreviewTextureOpKind::Clear, provisional_inline_texture_gen_, {}}
    );
    force_present_ = true;
    return true;
}

const Win32App::InlineCard* Win32App::find_inline_card(size_t node_index) const noexcept {
    if (inline_cards_.empty()) return nullptr;
    const auto& nodes = controller_.store().nodes();
    if (node_index >= nodes.size()) return nullptr;
    const auto it = std::lower_bound(inline_cards_.begin(), inline_cards_.end(), node_index,
        [](const InlineCard& card, size_t target) { return card.layout.node_index < target; });
    if (it == inline_cards_.end() || it->layout.node_index != node_index || it->node_id != nodes[node_index].id) {
        return nullptr;
    }
    return &*it;
}

const preview::PreviewProducerIdentity* Win32App::inline_preview_maximize_source(const InlineCard& card) const noexcept {
    if (!card.picture.valid() || !card.maximize_button().valid() || card.slot_a >= inline_frames_.size()) {
        return nullptr;
    }
    const auto& frame = inline_frames_[card.slot_a];
    const auto& texture = owns_uploaded_provisional_inline(frame) ? frame.provisional_texture : frame.texture;
    const auto& producer = texture.producer;
    return texture.valid && producer.document_revision == preview_host_.document_revision()
        && producer.node_id == card.node_id && producer.output_id == card.primary ? &producer : nullptr;
}

const preview::PreviewProducerIdentity* Win32App::inline_preview_maximize_on_node(
    size_t node_index, float x, float y
) const noexcept {
    const auto* card = find_inline_card(node_index);
    return card && card->maximize_button().contains(x, y) ? inline_preview_maximize_source(*card) : nullptr;
}

const preview::PreviewProducerIdentity* Win32App::inline_preview_maximize_at(float x, float y) {
    if (maximized_preview_ || inline_cards_.empty() || !canvas_bounds().contains(x, y)
        || minimap_at(x, y) || marquee_selection_contains(x, y)
        || canvas_control_at(x, y) != CanvasControlAction::None || active_preview_layout().contains_outer(x, y)) {
        return nullptr;
    }
    const auto hit = canvas_node_at(x, y);
    return hit ? inline_preview_maximize_on_node(*hit, x, y) : nullptr;
}

bool Win32App::inline_preview_has_image(const InlineCard& card) const noexcept {
    if (card.slot_a >= inline_frames_.size()) return false;
    const auto& frame = inline_frames_[card.slot_a];
    const auto& texture = frame.texture.valid ? frame.texture
        : (owns_uploaded_provisional_inline(frame) ? frame.provisional_texture : frame.texture);
    return texture.valid;
}

preview::PaneRect Win32App::inline_preview_backdrop_rect_for_card(const InlineCard& card) const noexcept {
    if (card.secondary) return card.controls.backdrop;
    return inline_preview_has_image(card) ? card.layout.backdrop_button : preview::PaneRect{};
}

const Win32App::InlineCard* Win32App::inline_preview_backdrop_on_node(
    size_t node_index, float x, float y, bool include_comparison
) const noexcept {
    if (maximized_preview_ || inline_cards_.empty()) return nullptr;
    const auto* card = find_inline_card(node_index);
    if (!card || (!include_comparison && card->secondary)) return nullptr;
    const auto rect = inline_preview_backdrop_rect_for_card(*card);
    return rect.valid() && rect.contains(x, y) ? card : nullptr;
}

const Win32App::InlineCard* Win32App::inline_preview_backdrop_at(float x, float y, bool include_comparison) {
    if (maximized_preview_ || inline_cards_.empty() || minimap_at(x, y)
        || canvas_control_at(x, y) != CanvasControlAction::None
        || active_preview_layout().contains_outer(x, y)) return nullptr;
    const auto hit = canvas_node_at(x, y);
    return hit ? inline_preview_backdrop_on_node(*hit, x, y, include_comparison) : nullptr;
}

template <class T>
float Win32App::ControlMotion<T>::progress(editor_modal_motion::Clock::time_point now,
    const ControlMotionTiming& timing) const noexcept {
    if (duration_ms <= 0.0f) return 1.0f;
    const float elapsed = std::chrono::duration<float, std::milli>(now - started).count();
    return editor_modal_motion::bezier_ease(std::clamp(elapsed / duration_ms, 0.0f, 1.0f),
        timing.x1, timing.y1, timing.x2, timing.y2);
}

template <class T>
T Win32App::ControlMotion<T>::value(float eased) const noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return std::lerp(from, target, eased);
    } else if constexpr (std::is_same_v<T, PreviewButtonTint>) {
        return {std::lerp(from.hover, target.hover, eased), std::lerp(from.active, target.active, eased)};
    } else if constexpr (std::is_same_v<T, RgbaColor>) {
        if (eased == 0.0f) return from;
        if (eased == 1.0f) return target;
        // CSS interpolates sRGB colors with premultiplied alpha.
        const float alpha = std::lerp(from.a, target.a, eased);
        const float to = alpha > 0.0f ? eased * target.a / alpha : eased;
        return {std::lerp(from.r, target.r, to), std::lerp(from.g, target.g, to),
            std::lerp(from.b, target.b, to), alpha};
    } else {
        return {std::lerp(from.hover, target.hover, eased), std::lerp(from.focus, target.focus, eased)};
    }
}

template <class T>
void Win32App::ControlMotion<T>::retarget(T to, editor_modal_motion::Clock::time_point now,
    bool animate, const ControlMotionTiming& timing) noexcept {
    if (to == target) return;
    const float eased = progress(now, timing);
    const auto current = value(eased);
    const bool reversed = eased < 1.0f && to == reversing_start;
    // A reversal shortens by the unused progress of the previous eased transition.
    const float next_duration = reversed ? timing.duration_ms - duration_ms * (1.0f - eased) : timing.duration_ms;
    from = current;
    reversing_start = reversed ? target : current;
    target = to;
    started = now;
    duration_ms = animate && current != to ? next_duration : 0.0f;
}

void Win32App::clear_inline_preview_button_motion() noexcept {
    force_present_ |= !inline_preview_button_motions_.empty();
    inline_preview_button_motions_.clear();
    hovered_inline_preview_button_.reset();
    inline_preview_button_pressed_ = false;
}

void Win32App::reset_viewer_button_motion() noexcept {
    viewer_button_motions_ = {};
    viewer_button_tints_ = {};
    viewer_button_halos_ = {};
    viewer_button_targets_ = {};
    viewer_button_animating_ = false;
    viewer_comparison_select_tints_ = {};
    std::erase_if(comparison_select_motions_, [](const auto& motion) { return motion.select.maximized; });
    cancel_viewer_button_space();
}

void Win32App::clear_socket_hover_motion() noexcept {
    socket_hover_target_.reset();
    socket_hover_motions_.clear();
    chrome_.socket_hover_poses.clear();
}

void Win32App::clear_edge_collision_motion() noexcept {
    edge_collision_motion_target_.clear();
    edge_collision_motions_.clear();
    chrome_.edge_collision_poses.clear();
}

void Win32App::finish_socket_validity_motion() noexcept {
    socket_validity_motions_.clear();
    chrome_.socket_validity_poses.clear();
    chrome_.socket_invalidity_amounts.clear();
    if (!socket_validity_target_.active) socket_validity_nodes_.clear();
}

void Win32App::clear_note_mode_button_motion() noexcept {
    hovered_note_mode_button_.reset();
    note_mode_button_motions_.clear();
    chrome_.note_mode_button_tints.clear();
}

void Win32App::clear_grouped_choice_motion() noexcept {
    grouped_choice_motions_.clear();
    chrome_.grouped_choice_poses.clear();
}

void Win32App::stop_control_motion() noexcept {
    control_motion_tick_.stop();
    clear_socket_hover_motion();
    clear_edge_collision_motion();
    socket_validity_target_ = {};
    finish_socket_validity_motion();
    clear_note_mode_button_motion();
    clear_grouped_choice_motion();
    clear_inline_preview_button_motion();
    comparison_select_motions_.clear();
    reset_viewer_button_motion();
}

void Win32App::synchronize_control_motion_scope() {
    const auto& store = controller_.store();
    const std::array scope{store.instance_id(), store.document_id(), store.topology_revision()};
    if (control_motion_scope_ != scope) {
        // A fresh document or recreated node can reuse a previously animated ID.
        clear_socket_hover_motion();
        clear_edge_collision_motion();
        // An edge-only edit can finish a drag without changing any socket's node index.
        if (!socket_validity_nodes_.empty()
            && (control_motion_scope_[0] != scope[0] || control_motion_scope_[1] != scope[1]
                || !std::ranges::equal(socket_validity_nodes_, store.nodes(), {}, std::identity{}, &NodeRecord::id))) {
            socket_validity_target_ = {};
            finish_socket_validity_motion();
        }
        clear_note_mode_button_motion();
        clear_grouped_choice_motion();
        clear_inline_preview_button_motion();
        comparison_select_motions_.clear();
        control_motion_scope_ = scope;
    }
}

void Win32App::set_preview_button_hover(std::string_view node_id, InlinePreviewButtonKind kind, bool pressed) {
    if (node_id.empty() && !hovered_inline_preview_button_) return;
    synchronize_control_motion_scope();
    const auto index = !node_id.empty() ? controller_.store().find_node_index(node_id) : std::nullopt;
    const auto* card = index ? find_inline_card(*index) : nullptr;
    const bool over_picture = card && !card->controls.pick_a.valid();
    if (card && hovered_inline_preview_button_ && hovered_inline_preview_button_->node_id == node_id
        && hovered_inline_preview_button_->layout_output_id == card->layout.layout_output_id
        && hovered_inline_preview_button_->kind == kind
        && hovered_inline_preview_button_->over_picture == over_picture
        && inline_preview_button_pressed_ == pressed) return;
    if (!card && !hovered_inline_preview_button_) return;

    const auto now = editor_modal_motion::Clock::now();
    const bool animate = hwnd_ && client_w_ && client_h_ && render_lifecycle_ == RenderLifecycle::Ready
        && editor_modal_motion::enabled();
    std::erase_if(inline_preview_button_motions_, [now](const InlinePreviewButtonMotion& entry) {
        return entry.motion.target == PreviewButtonTint{} && entry.motion.progress(now) == 1.0f;
    });
    const auto retarget = [&](const InlinePreviewButton& button, const PreviewButtonTint& to) {
        if (inline_comparison_select(button.kind) != PreviewDockButton::None) return;
        auto& motions = inline_preview_button_motions_;
        auto it = std::ranges::find(motions, button, &InlinePreviewButtonMotion::button);
        if (it == motions.end()) {
            if (to == PreviewButtonTint{}) return;
            it = motions.insert(motions.end(), InlinePreviewButtonMotion{.button = button, .motion = {}});
        }
        it->motion.retarget(to, now, animate);
    };
    std::optional<InlinePreviewButton> next;
    if (card) next = InlinePreviewButton{std::string(node_id), card->layout.layout_output_id, kind, over_picture};
    if (hovered_inline_preview_button_ && hovered_inline_preview_button_ != next)
        retarget(*hovered_inline_preview_button_, {});
    if (next) retarget(*next, pressed ? PreviewButtonTint{0.0f, 1.0f} : PreviewButtonTint{1.0f, 0.0f});
    if (!hovered_inline_preview_button_ && next) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
    }
    hovered_inline_preview_button_ = std::move(next);
    inline_preview_button_pressed_ = card && pressed;
    force_present_ = true;
}

bool Win32App::sample_socket_hover_motion(editor_modal_motion::Clock::time_point now) {
    auto& motions = socket_hover_motions_;
    const auto& target = chrome_.hovered_port;
    if (socket_hover_target_ != target) {
        if (editor_modal_motion::enabled()) {
            const auto retarget = [&](const PortRef& port, float to) {
                const auto index = controller_.store().find_node_index(port.node_id);
                if (!index) return;
                const auto same_node = std::ranges::equal_range(motions, *index, {}, &SocketHoverMotion::node_index);
                auto found = std::ranges::find_if(same_node, [&](const auto& entry) {
                    return entry.port_id == port.port_id && entry.direction == port.direction;
                });
                if (found == same_node.end()) {
                    const float from = 1.0f - to;
                    found = motions.insert(found, SocketHoverMotion{
                        .node_index = *index, .port_id = port.port_id, .direction = port.direction,
                        .motion = {.from = from, .target = from, .reversing_start = from},
                    });
                }
                found->motion.retarget(to, now, true, kCanvasFeedbackTiming);
            };
            if (socket_hover_target_) retarget(*socket_hover_target_, 0.0f);
            if (target) retarget(*target, 1.0f);
        } else {
            motions.clear();
        }
        socket_hover_target_ = target;
    }

    auto& poses = chrome_.socket_hover_poses;
    poses.clear();
    std::erase_if(motions, [&](const auto& entry) {
        const float progress = entry.motion.progress(now, kCanvasFeedbackTiming);
        if (progress >= 1.0f) return true;
        poses.push_back({entry.node_index, entry.port_id, entry.direction, entry.motion.value(progress)});
        return false;
    });
    return !motions.empty();
}

bool Win32App::sample_edge_collision_motion(editor_modal_motion::Clock::time_point now) {
    auto& motions = edge_collision_motions_;
    const auto& target = chrome_.colliding_edge_id;
    if (edge_collision_motion_target_ != target) {
        if (editor_modal_motion::enabled()) {
            const auto& edges = controller_.store().edges();
            const auto retarget = [&](const std::string& id, float to) {
                if (id.empty()) return;
                const auto edge = std::ranges::find(edges, id, &EdgeRecord::id);
                if (edge == edges.end()) return;
                const size_t index = static_cast<size_t>(edge - edges.begin());
                auto found = std::ranges::lower_bound(motions, index, {}, &EdgeCollisionMotion::edge_index);
                if (found == motions.end() || found->edge_index != index) {
                    const float from = 1.0f - to;
                    found = motions.insert(found, EdgeCollisionMotion{
                        .edge_index = index, .motion = {.from = from, .target = from, .reversing_start = from},
                    });
                }
                found->motion.retarget(to, now, true, kCanvasFeedbackTiming);
            };
            retarget(edge_collision_motion_target_, 0.0f);
            retarget(target, 1.0f);
        } else {
            motions.clear();
        }
        edge_collision_motion_target_ = target;
    }

    auto& poses = chrome_.edge_collision_poses;
    poses.clear();
    std::erase_if(motions, [&](const EdgeCollisionMotion& entry) {
        const float progress = entry.motion.progress(now, kCanvasFeedbackTiming);
        if (progress >= 1.0f) return true;
        poses.push_back({entry.edge_index, entry.motion.value(progress)});
        return false;
    });
    return !motions.empty();
}

bool Win32App::sample_socket_validity_motion(editor_modal_motion::Clock::time_point now) {
    const auto& draft = chrome_.connection_draft;
    auto& motions = socket_validity_motions_;
    if (!same_socket_validity(socket_validity_target_, draft)) {
        if (!editor_modal_motion::enabled()) {
            socket_validity_target_ = draft;
            finish_socket_validity_motion();
            return false;
        }
        const auto& geometry = synced_scene_geometry();
        const auto& nodes = controller_.store().nodes();
        if (socket_validity_nodes_.empty()) {
            socket_validity_nodes_.reserve(nodes.size());
            for (const auto& node : nodes) socket_validity_nodes_.push_back(node.id);
        }
        auto& poses = chrome_.socket_validity_poses;
        const auto previous_poses = std::exchange(poses, {});
        const auto previous_motions = std::exchange(motions, {});
        const size_t settled_valid = previous_motions.size();
        const size_t settled_invalid = settled_valid + 1u;
        constexpr size_t no_motion = std::numeric_limits<size_t>::max();
        // Sockets with a common starting motion and target use one clock.
        // Only a change in drag availability needs to visit the graph.
        std::vector<std::array<std::optional<size_t>, 2>> groups(settled_invalid + 1u);
        for (const auto& entry : geometry.nodes()) {
            const size_t index = entry.box.node_index;
            if (entry.is_collapsed || index >= nodes.size()) continue;
            const auto& node = nodes[index];
            const auto previous = std::ranges::equal_range(previous_poses, index, {},
                &UiChromeState::SocketValidityPose::node_index);
            const auto retarget = [&](const NodeGeometryPort& port, PortDirection direction) {
                if (!port.has_handle || !port.row.valid()) return;
                const bool invalid = !draft.socket_is_valid(index, node.id, port.port_id, direction);
                const auto pose = std::ranges::find_if(previous, [&](const auto& sample) {
                    return sample.port_id == port.port_id && sample.direction == direction;
                });
                size_t initial_group = settled_valid;
                if (pose != previous.end()) {
                    initial_group = pose->motion_index;
                } else if (!socket_validity_target_.socket_is_valid(index, node.id, port.port_id, direction)) {
                    initial_group = settled_invalid;
                }
                auto& next_group = groups[initial_group][static_cast<size_t>(invalid)];
                if (!next_group) {
                    const float initial = static_cast<float>(initial_group == settled_invalid);
                    auto motion = initial_group < settled_valid ? previous_motions[initial_group]
                        : ControlMotion<float>{.from = initial, .target = initial, .reversing_start = initial};
                    motion.retarget(static_cast<float>(invalid), now, true, kCanvasFeedbackTiming);
                    next_group = no_motion;
                    if (motion.progress(now, kCanvasFeedbackTiming) < 1.0f) {
                        next_group = motions.size();
                        motions.push_back(motion);
                    }
                }
                if (*next_group != no_motion) poses.push_back({index, port.port_id, direction, *next_group});
            };
            for (size_t i = 0; i < entry.input_count; ++i) {
                retarget(geometry.input_ports()[entry.input_begin + i], PortDirection::Input);
            }
            for (size_t i = 0; i < entry.output_count; ++i) {
                retarget(geometry.output_ports()[entry.output_begin + i], PortDirection::Output);
            }
        }
        std::ranges::sort(poses, {}, &UiChromeState::SocketValidityPose::node_index);
        socket_validity_target_ = draft;
    } else if (motions.empty()) return false;
    auto& amounts = chrome_.socket_invalidity_amounts;
    amounts.resize(motions.size());
    bool running = false;
    for (size_t i = 0; i < motions.size(); ++i) {
        const auto& motion = motions[i];
        const float progress = motion.progress(now, kCanvasFeedbackTiming);
        running |= progress < 1.0f;
        amounts[i] = motion.value(progress);
    }
    if (!running) finish_socket_validity_motion();
    return running;
}

void Win32App::remember_note_mode_buttons(const NodeRecord& node) {
    synchronize_control_motion_scope();
    const auto [entry, inserted] = note_mode_button_motions_.try_emplace(node.id);
    if (inserted) {
        const PreviewButtonTint active{0.0f, 1.0f};
        auto& motion = entry->second[static_cast<size_t>(resolve_note_mode(node))];
        motion.from = motion.target = motion.reversing_start = active;
    }
}

void Win32App::set_note_mode_button_hover(std::optional<InlineNodeEditor::NoteModeButton> next) {
    if (next == hovered_note_mode_button_) return;
    if (next) {
        const auto& store = controller_.store();
        const auto* node = next->document == store.document_id() ? store.find_node(next->node) : nullptr;
        if (!node) return;
        remember_note_mode_buttons(*node);
        if (!hovered_note_mode_button_) {
            TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
            ::TrackMouseEvent(&leave);
        }
    }
    hovered_note_mode_button_ = std::move(next);
    force_present_ = true;
}

bool Win32App::sample_note_mode_button_motion(editor_modal_motion::Clock::time_point now, bool finish) {
    auto& motions = note_mode_button_motions_;
    if (motions.empty()) return false;
    const auto& store = controller_.store();
    const auto& pending = inline_node_editor_.pressed_control_;
    const auto* press = pending ? std::get_if<InlineNodeEditor::NoteModeButton>(&*pending) : nullptr;
    auto& poses = chrome_.note_mode_button_tints;
    bool running = false;
    std::optional<bool> animate;
    for (auto it = motions.begin(); it != motions.end();) {
        const auto* node = store.find_node(it->first);
        if (!node) {
            poses.erase(it->first);
            it = motions.erase(it);
            continue;
        }
        const auto mode = resolve_note_mode(*node);
        const bool hovered = hovered_note_mode_button_ && hovered_note_mode_button_->node == node->id;
        const bool pressed = hovered && press && *hovered_note_mode_button_ == *press;
        bool moving = false;
        std::array<PreviewButtonTint, 2> tints;
        for (size_t i = 0; i < tints.size(); ++i) {
            const bool mouse_over = hovered && static_cast<size_t>(hovered_note_mode_button_->mode) == i;
            const bool active = i == static_cast<size_t>(mode) || (mouse_over && pressed);
            const PreviewButtonTint target{mouse_over && !active ? 1.0f : 0.0f, active ? 1.0f : 0.0f};
            auto& motion = it->second[i];
            if (motion.target != target) {
                if (!animate.has_value()) animate = !finish && editor_modal_motion::enabled();
                motion.retarget(target, now, *animate);
            }
            if (finish) motion.duration_ms = 0.0f;
            const float progress = motion.progress(now);
            tints[i] = motion.value(progress);
            moving |= progress < 1.0f;
        }
        running |= moving;
        if (!moving && !hovered) {
            poses.erase(it->first);
            it = motions.erase(it);
        } else {
            poses.insert_or_assign(it->first, tints);
            ++it;
        }
    }
    return running;
}

void Win32App::remember_grouped_choice_buttons(const InlineNodeEditor::Target& target,
    const InlineNodeEditor::Field& field) {
    synchronize_control_motion_scope();
    auto& motions = grouped_choice_motions_;
    if (std::ranges::find(motions, target, &GroupedChoiceMotion::field) != motions.end()) return;
    const auto& input = *field.input;
    auto& motion = motions.emplace_back(GroupedChoiceMotion{target, {}});
    motion.buttons.resize(field.icon_toggle ? 1u : input.options.size());
    const auto selected = field.selected_grouped_choice();
    for (size_t i = 0; i < motion.buttons.size(); ++i) {
        const auto [fill, border] = grouped_choice_colors(resolved_theme_, selected == i);
        auto& button = motion.buttons[i];
        button.background.from = button.background.target = button.background.reversing_start = fill;
        button.border.from = button.border.target = button.border.reversing_start = border;
    }
}

bool Win32App::sample_grouped_choice_motion(editor_modal_motion::Clock::time_point now, bool finish) {
    auto& motions = grouped_choice_motions_;
    auto& poses = chrome_.grouped_choice_poses;
    poses.clear();
    const auto& hover = chrome_.hovered_inline_control;
    const auto& store = controller_.store();
    const auto& pending = inline_node_editor_.pressed_control_;
    const auto* press = pending ? std::get_if<InlineNodeEditor::PressedField>(&*pending) : nullptr;
    if (!maximized_preview_ && hover && hover->grouped_choice && hover->input_id) {
        const InlineNodeEditor::Target target{hover->document_id, hover->node_id, *hover->input_id};
        if (std::ranges::find(motions, target, &GroupedChoiceMotion::field) == motions.end()) {
            if (const auto field = InlineNodeEditor::locate(*this, target); field && field->is_grouped_choice()) {
                remember_grouped_choice_buttons(target, *field);
            }
        }
    }
    if (motions.empty()) return false;

    const auto& geometry = synced_scene_geometry();
    bool running = false;
    std::optional<bool> animate;
    for (auto it = motions.begin(); it != motions.end();) {
        const auto& target = it->field;
        const auto node = store.find_node_index(target.node);
        const auto field = InlineNodeEditor::locate(*this, target, &geometry);
        if (!node || !field || !field->is_grouped_choice()
            || it->buttons.size() != (field->icon_toggle ? 1u : field->input->options.size())) {
            it = motions.erase(it);
            continue;
        }
        const auto selected = field->selected_grouped_choice();
        const bool hovered = hover && hover->grouped_choice && hover->document_id == target.document
            && hover->node_id == target.node && hover->input_id == target.input;
        const size_t first_pose = poses.size();
        bool moving = false;
        for (size_t i = 0; i < it->buttons.size(); ++i) {
            const bool over = hovered && *hover->grouped_choice == i;
            const bool pressed = over && press && press->target == target && press->grouped_choice == i;
            const auto [fill, border] = grouped_choice_colors(resolved_theme_, selected == i, over, pressed);
            auto& button = it->buttons[i];
            const auto sample = [&](ControlMotion<RgbaColor>& motion, RgbaColor color) {
                if (motion.target != color) {
                    if (!animate) animate = !finish && editor_modal_motion::enabled();
                    motion.retarget(color, now, *animate);
                }
                if (finish) motion.duration_ms = 0.0f;
                const float progress = motion.progress(now);
                moving |= progress < 1.0f;
                return motion.value(progress);
            };
            poses.push_back({*node, target.input, i, {sample(button.background, fill), sample(button.border, border)}});
        }
        if (!moving && !hovered) {
            poses.resize(first_pose);
            it = motions.erase(it);
        } else {
            running |= moving;
            ++it;
        }
    }
    std::ranges::sort(poses, {}, [](const GroupedChoicePose& pose) {
        return std::tuple{pose.node_index, pose.input_id, pose.button};
    });
    return running;
}

void Win32App::sample_control_motion(editor_modal_motion::Clock::time_point now) {
    if (!maximized_preview_ && inline_preview_button_motions_.empty() && !control_motion_tick_.active()
        && !hovered_inline_preview_button_ && comparison_select_motions_.empty()
        && socket_hover_motions_.empty() && socket_hover_target_ == chrome_.hovered_port
        && edge_collision_motions_.empty() && edge_collision_motion_target_ == chrome_.colliding_edge_id
        && socket_validity_motions_.empty() && same_socket_validity(socket_validity_target_, chrome_.connection_draft)
        && note_mode_button_motions_.empty()
        && grouped_choice_motions_.empty()
        && !(chrome_.hovered_inline_control && chrome_.hovered_inline_control->grouped_choice)
        && !comparison_select_in_menu_ && !comparison_select_focus_key()) return;
    synchronize_control_motion_scope();
    const auto sample_inline = [&](bool finish) {
        auto& previews = chrome_.inline_previews;
        auto& motions = inline_preview_button_motions_;
        bool running = false;
        for (auto current = motions.begin(); current != motions.end();) {
            auto& motion = current->motion;
            const auto& button = current->button;
            const auto index = controller_.store().find_node_index(button.node_id);
            const auto it = index ? std::ranges::lower_bound(previews, *index, {}, &InlinePreviewVisual::node_index)
                : previews.end();
            PreviewButtonTint* tint = nullptr;
            if (index && it != previews.end() && it->node_index == *index && it->layout_output_id == button.layout_output_id
                && button.over_picture == !it->comparison.pick_a.valid()) {
                switch (button.kind) {
                    case InlinePreviewButtonKind::Backdrop:
                        if (button.over_picture ? (!it->draws.empty() && it->backdrop_button.valid())
                            : it->comparison.backdrop.valid()) tint = &it->backdrop_tint;
                        break;
                    case InlinePreviewButtonKind::Maximize:
                        if (!it->draws.empty() && it->maximize_button.valid()) tint = &it->maximize_tint;
                        break;
                    case InlinePreviewButtonKind::Swap:
                        if (it->comparison.swap.valid()) tint = &it->swap_tint;
                        break;
                    case InlinePreviewButtonKind::PickA:
                    case InlinePreviewButtonKind::PickB:
                        break;
                }
            }
            if (!tint) {
                if (hovered_inline_preview_button_ == button) {
                    hovered_inline_preview_button_.reset();
                    inline_preview_button_pressed_ = false;
                }
                current = motions.erase(current);
                continue;
            }
            if (finish) motion.duration_ms = 0.0f;
            const float progress = motion.progress(now);
            *tint = motion.value(progress);
            if (progress >= 1.0f) {
                motion.duration_ms = 0.0f;
                if (motion.target == PreviewButtonTint{}) {
                    current = motions.erase(current);
                    continue;
                }
            } else {
                running = true;
            }
            ++current;
        }
        return running;
    };
    ViewerButtonTargets targets;
    if (maximized_preview_ && !is_any_modal_open()) {
        if (!is_comparison_select(preview_hovered_btn_)) targets.hovered = preview_hovered_btn_;
        targets.focused = keyboard_focused_viewer_button();
        if (viewer_space_button_ && graph_accessibility_focus_ == viewer_space_button_) {
            targets.active = static_cast<PreviewDockButton>(viewer_space_button_->part);
        } else if ((drag_mode_ == DragMode::PreviewHeaderButton && targets.hovered == preview_pressed_btn_)
            || (drag_mode_ == DragMode::PreviewComparisonButton && targets.hovered == comparison_pressed_btn_)) {
            targets.active = targets.hovered;
        }
    }
    const bool viewer_changed = viewer_button_targets_ != targets;
    if (viewer_changed) {
        viewer_button_targets_ = targets;
        const bool animate = hwnd_ && client_w_ && client_h_ && render_lifecycle_ == RenderLifecycle::Ready
            && editor_modal_motion::enabled();
        for (size_t i = 1; i < viewer_button_motions_.size(); ++i) {
            const auto button = static_cast<PreviewDockButton>(i);
            const PreviewButtonTint tint{button == targets.hovered && button != targets.active ? 1.0f : 0.0f,
                button == targets.active ? 1.0f : 0.0f};
            auto& motion = viewer_button_motions_[i];
            motion.background.retarget(tint, now, animate);
            motion.halo.retarget(button == targets.focused ? 1.0f : 0.0f, now, animate);
        }
    }
    const auto sample_viewer = [&](bool finish) {
        if (!viewer_changed && !viewer_button_animating_) return false;
        viewer_button_animating_ = false;
        const auto sample = [&](auto& motion) {
            if (finish) motion.duration_ms = 0.0f;
            const float progress = motion.progress(now);
            if (progress >= 1.0f) motion.duration_ms = 0.0f;
            else viewer_button_animating_ = true;
            return motion.value(progress);
        };
        for (size_t i = 1; i < viewer_button_motions_.size(); ++i) {
            auto& motion = viewer_button_motions_[i];
            viewer_button_tints_[i] = sample(motion.background);
            viewer_button_halos_[i] = sample(motion.halo);
        }
        return viewer_button_animating_;
    };
    const bool inline_running = sample_inline(false);
    const bool viewer_running = sample_viewer(false);
    const bool select_running = sample_comparison_select_motion(now, false);
    const bool socket_running = sample_socket_hover_motion(now);
    const bool edge_collision_running = sample_edge_collision_motion(now);
    const bool socket_validity_running = sample_socket_validity_motion(now);
    const bool note_running = sample_note_mode_button_motion(now, false);
    const bool grouped_choice_running = sample_grouped_choice_motion(now, false);
    if (!inline_running && !viewer_running && !select_running && !socket_running && !socket_validity_running
        && !edge_collision_running && !note_running && !grouped_choice_running) {
        control_motion_tick_.stop();
    } else if (!(control_motion_tick_.active() ? control_motion_tick_.request()
                                              : control_motion_tick_.start(hwnd_, kTimerControlMotion))) {
        if (inline_running) sample_inline(true);
        if (viewer_running) sample_viewer(true);
        if (select_running) sample_comparison_select_motion(now, true);
        if (note_running) sample_note_mode_button_motion(now, true);
        if (grouped_choice_running) sample_grouped_choice_motion(now, true);
        if (socket_validity_running) finish_socket_validity_motion();
        if (socket_running) {
            socket_hover_motions_.clear();
            chrome_.socket_hover_poses.clear();
        }
        if (edge_collision_running) {
            edge_collision_motions_.clear();
            chrome_.edge_collision_poses.clear();
        }
    }
}

bool Win32App::sample_comparison_select_motion(editor_modal_motion::Clock::time_point now, bool finish) {
    const auto& store = controller_.store();
    const bool editable = store.envelope().can_edit_and_save();
    std::optional<ComparisonSelect> hovered;
    if (editable && !is_any_modal_open()) {
        if (maximized_preview_) {
            if (is_comparison_select(preview_hovered_btn_) && !inline_cards_.empty()) {
                const auto& card = inline_cards_.front();
                hovered = ComparisonSelect{card.layout.node_index, card.layout.layout_output_id, preview_hovered_btn_, true};
            }
        } else if (hovered_inline_preview_button_) {
            const auto& button = *hovered_inline_preview_button_;
            const auto pick = inline_comparison_select(button.kind);
            if (pick != PreviewDockButton::None) {
                if (const auto index = store.find_node_index(button.node_id))
                    hovered = ComparisonSelect{*index, button.layout_output_id, pick, false};
            }
        }
    }
    const auto focused = editable ? focused_comparison_select() : std::nullopt;
    auto& motions = comparison_select_motions_;
    viewer_comparison_select_tints_ = {};
    if (!hovered && !focused && motions.empty()) return false;
    const auto remember = [&](const std::optional<ComparisonSelect>& select) {
        if (select && std::ranges::find(motions, *select, &ComparisonSelectMotion::select) == motions.end())
            motions.push_back({.select = *select, .border = {}, .shadow = {}});
    };
    remember(hovered);
    remember(focused);

    const auto find_tint = [&](const ComparisonSelect& select) -> PreviewSelectTint* {
        const size_t side = select.button == PreviewDockButton::PickA ? 0u : 1u;
        if (select.maximized) {
            if (!maximized_preview_ || inline_cards_.empty()) return nullptr;
            const auto& card = inline_cards_.front();
            if (card.layout.node_index != select.node_index || card.layout.layout_output_id != select.layout_output_id)
                return nullptr;
            return (side == 0u ? card.controls.pick_a : card.controls.pick_b).valid()
                ? &viewer_comparison_select_tints_[side] : nullptr;
        }
        auto& previews = chrome_.inline_previews;
        const auto it = std::ranges::lower_bound(previews, select.node_index, {}, &InlinePreviewVisual::node_index);
        if (it == previews.end() || it->node_index != select.node_index || it->layout_output_id != select.layout_output_id)
            return nullptr;
        return (side == 0u ? it->comparison.pick_a : it->comparison.pick_b).valid() ? &it->select_tints[side] : nullptr;
    };
    bool running = false;
    std::optional<bool> animate;
    for (auto it = motions.begin(); it != motions.end();) {
        auto* tint = find_tint(it->select);
        if (!tint) {
            it = motions.erase(it);
            continue;
        }
        const bool has_focus = focused == it->select;
        const bool has_hover = !has_focus && hovered == it->select;
        const PreviewSelectBorderTint border{has_hover ? 1.0f : 0.0f, has_focus ? 1.0f : 0.0f};
        const float shadow = has_focus ? 1.0f : 0.0f;
        if (it->border.target != border || it->shadow.target != shadow) {
            if (!animate) {
                animate = !finish && hwnd_ && client_w_ && client_h_ && render_lifecycle_ == RenderLifecycle::Ready
                    && editor_modal_motion::enabled();
            }
            it->border.retarget(border, now, *animate);
            it->shadow.retarget(shadow, now, *animate);
        }
        if (finish) {
            it->border.duration_ms = 0.0f;
            it->shadow.duration_ms = 0.0f;
        }
        const float border_progress = it->border.progress(now);
        const float shadow_progress = it->shadow.progress(now);
        tint->border = it->border.value(border_progress);
        tint->shadow = it->shadow.value(shadow_progress);
        const bool moving = border_progress < 1.0f || shadow_progress < 1.0f;
        running |= moving;
        if (!moving && !has_hover && !has_focus) it = motions.erase(it);
        else ++it;
    }
    return running;
}

PreviewDockButton Win32App::inline_comparison_select(InlinePreviewButtonKind kind) noexcept {
    if (kind == InlinePreviewButtonKind::PickA) return PreviewDockButton::PickA;
    if (kind == InlinePreviewButtonKind::PickB) return PreviewDockButton::PickB;
    return PreviewDockButton::None;
}

std::optional<Win32App::InlinePreviewButtonKind> Win32App::inline_preview_button_at(
    const InlineCard& card, float x, float y) const noexcept {
    const auto backdrop = inline_preview_backdrop_rect_for_card(card);
    if (backdrop.valid() && backdrop.contains(x, y)) return InlinePreviewButtonKind::Backdrop;
    if (card.maximize_button().contains(x, y) && inline_preview_maximize_source(card)) {
        return InlinePreviewButtonKind::Maximize;
    }
    if (card.controls.swap.valid() && card.controls.swap.contains(x, y)) return InlinePreviewButtonKind::Swap;
    if (card.secondary && controller_.store().envelope().can_edit_and_save()) {
        if (card.controls.pick_a.valid() && card.controls.pick_a.contains(x, y)) return InlinePreviewButtonKind::PickA;
        if (card.controls.pick_b.valid() && card.controls.pick_b.contains(x, y)) return InlinePreviewButtonKind::PickB;
    }
    return std::nullopt;
}

void Win32App::synchronize_inline_preview_buttons() {
    const auto& pressed = pressed_preview_maximize_;
    if (!pressed && !hovered_inline_preview_button_) return;
    const auto& store = controller_.store();
    if (last_submitted_.valid && last_submitted_.store_rev == store.revision()
        && last_submitted_.viewport == controller_.viewport()
        && last_submitted_.canvas_scroll == canvas_scroll_
        && last_submitted_.edge_selection_revision == chrome_.edge_selection_revision()
        && last_submitted_.catalog_rev == editor_catalog_rev_
        && last_submitted_.preview_ui_rev == preview_host_.ui_revision()
        && last_submitted_.seek_layout_revision == chrome_.seek_layout_revision()
        && last_submitted_.progress_layout_revision == scene_geometry_.progress_layout_revision()
        && last_submitted_.provisional_inline_texture_gen == provisional_inline_texture_gen_
        && last_submitted_.settings_rev == settings_revision_ && last_submitted_.dpi_scale == chrome_.dpi_scale
        && last_submitted_.width == client_w_ && last_submitted_.height == client_h_
        && last_submitted_.preview_dock_visible == preview_dock_.visible
        && last_submitted_.canvas_right_inset == (preview_dock_.visible ? preview_dock_.outer_rect.width() : 0.0f)) return;

    if (pressed) {
        const auto index = store.find_node_index(pressed->node_id);
        const auto* card = index ? find_inline_card(*index) : nullptr;
        const auto* source = card ? inline_preview_maximize_source(*card) : nullptr;
        if (!source || !pressed->same_stream(*source)) {
            cancel_active_interaction(true, true);
            return;
        }
        const auto rect = card->maximize_button();
        const auto canvas = canvas_bounds();
        if (rect.x0 >= canvas.x1 || rect.x1 <= canvas.x0 || rect.y0 >= canvas.y1 || rect.y1 <= canvas.y0) {
            cancel_active_interaction(true, true);
            return;
        }
    }
    POINT cursor{};
    if (::GetCursorPos(&cursor) && ::WindowFromPoint(cursor) == hwnd_ && ::ScreenToClient(hwnd_, &cursor)) {
        const float x = static_cast<float>(cursor.x), y = static_cast<float>(cursor.y);
        if (pressed) {
            const auto* over = inline_preview_maximize_at(x, y);
            if (over && pressed->same_stream(*over)) {
                set_preview_button_hover(over->node_id, InlinePreviewButtonKind::Maximize, true);
                return;
            }
        } else if (canvas_bounds().contains(x, y) && !minimap_at(x, y) && !marquee_selection_contains(x, y)
            && canvas_control_at(x, y) == CanvasControlAction::None && !active_preview_layout().contains_outer(x, y)) {
            const auto index = canvas_node_at(x, y);
            const auto* card = index ? find_inline_card(*index) : nullptr;
            const auto kind = card ? inline_preview_button_at(*card, x, y) : std::nullopt;
            if (kind && (drag_mode_ == DragMode::None || (drag_mode_ == DragMode::PreviewComparisonButton
                && hovered_inline_preview_button_ && *kind == hovered_inline_preview_button_->kind
                && card->node_id == comparison_drag_node_))) {
                set_preview_button_hover(card->node_id, *kind, drag_mode_ == DragMode::PreviewComparisonButton);
                return;
            }
        }
    }
    set_preview_button_hover({});
}

std::string_view Win32App::preview_backdrop_label() const noexcept {
    if (settings_.image_preview_background == "white") return preview_backdrop_labels_[1];
    if (settings_.image_preview_background == "black") return preview_backdrop_labels_[2];
    return preview_backdrop_labels_[0];
}

static MaximizedViewerPose maximized_viewer_pose(preview::PaneRect bounds, float opacity) noexcept {
    const float scale = editor_modal_motion::card_scale(opacity);
    const float dx = (1.0f - scale) * bounds.width() * 0.5f;
    const float dy = (1.0f - scale) * bounds.height() * 0.5f;
    return {bounds, {bounds.x0 + dx, bounds.y0 + dy, bounds.x1 - dx, bounds.y1 - dy}, opacity};
}

preview::PaneRect Win32App::project_maximized_viewer_rect(
    const preview::PaneRect& logical, const MaximizedViewerPose& pose
) noexcept {
    const auto& rest = pose.layout_bounds;
    const auto& drawn = pose.presented_bounds;
    if (!logical.valid() || !rest.valid() || !drawn.valid()) return logical;
    const float sx = drawn.width() / rest.width();
    const float sy = drawn.height() / rest.height();
    return {drawn.x0 + (logical.x0 - rest.x0) * sx, drawn.y0 + (logical.y0 - rest.y0) * sy,
            drawn.x0 + (logical.x1 - rest.x0) * sx, drawn.y0 + (logical.y1 - rest.y0) * sy};
}

preview::PaneRect Win32App::maximized_viewer_presented_rect(const preview::PaneRect& logical) const noexcept {
    return maximized_viewer_motion_ ? project_maximized_viewer_rect(logical, maximized_viewer_motion_->presented) : logical;
}

POINT Win32App::maximized_viewer_presented_point(float x, float y) const noexcept {
    if (maximized_viewer_motion_) {
        const auto& rest = maximized_viewer_motion_->presented.layout_bounds;
        const auto& drawn = maximized_viewer_motion_->presented.presented_bounds;
        if (rest.valid() && drawn.valid()) {
            x = drawn.x0 + (x - rest.x0) * drawn.width() / rest.width();
            y = drawn.y0 + (y - rest.y0) * drawn.height() / rest.height();
        }
    }
    return {std::lround(x), std::lround(y)};
}

std::pair<float, float> Win32App::maximized_viewer_layout_point(float x, float y) const noexcept {
    if (maximized_viewer_motion_) {
        const auto& rest = maximized_viewer_motion_->presented.layout_bounds;
        const auto& drawn = maximized_viewer_motion_->presented.presented_bounds;
        if (rest.valid() && drawn.valid())
            return {rest.x0 + (x - drawn.x0) * rest.width() / drawn.width(),
                    rest.y0 + (y - drawn.y0) * rest.height() / drawn.height()};
    }
    return {x, y};
}

bool Win32App::begin_maximized_viewer_motion(bool exiting, float opacity) {
    const auto bounds = editor_content_area();
    if (!hwnd_ || !bounds.valid() || render_lifecycle_ != RenderLifecycle::Ready
        || !editor_modal_motion::enabled() || ::IsIconic(hwnd_)
        || !::SetTimer(hwnd_, kTimerMaximizedViewerMotion, exiting ? 100u : 200u, nullptr)) return false;
    maximized_viewer_motion_ = MaximizedViewerMotion{
        {editor_modal_motion::Clock::now(), opacity, exiting}, maximized_viewer_pose(bounds, opacity)};
    render_worker_.set_present_wake_enabled(true);
    force_present_ = true;
    return true;
}

void Win32App::stop_maximized_viewer_motion(bool keep_viewer) {
    if (!maximized_viewer_motion_) return;
    maximized_viewer_motion_.reset();
    if (keep_viewer && maximized_preview_) shell_.set_overlay_active(true);
    if (hwnd_) ::KillTimer(hwnd_, kTimerMaximizedViewerMotion);
    render_worker_.set_present_wake_enabled(viewport_zoom_motion_.has_value());
    force_present_ = true;
}

void Win32App::advance_maximized_viewer_motion() {
    if (!maximized_viewer_motion_) return;
    auto& motion = *maximized_viewer_motion_;
    const auto latest = render_worker_.last_presented_viewer();
    if (!latest || !motion.first_frame_seq || latest->frame_seq < motion.first_frame_seq
        || latest->frame_seq <= motion.last_frame_seq) return;

    if (motion.fade.exiting && (!latest->composed || latest->pose.opacity <= 0.0f)) {
        close_maximized_preview();
        return;
    }
    if (!latest->composed || (!motion.fade.exiting && latest->pose.opacity >= 1.0f)) {
        stop_maximized_viewer_motion();
    } else {
        if (!motion.last_frame_seq) motion.fade.started = editor_modal_motion::Clock::now();
        motion.last_frame_seq = latest->frame_seq;
        motion.presented = latest->pose;
        shell_.set_overlay_active(true);
    }
    if (inline_node_editor_.edit_) inline_node_editor_.synchronize(*this);
    reposition_inline_dropdown_popup(inline_select_popup_);
    if (maximized_preview_ && drag_mode_ == DragMode::None && !frame_seek_press_ && !is_any_modal_open()) {
        POINT cursor{};
        if (::GetCursorPos(&cursor) && ::WindowFromPoint(cursor) == hwnd_ && ::ScreenToClient(hwnd_, &cursor)) {
            const auto [x, y] = maximized_viewer_layout_point(static_cast<float>(cursor.x), static_cast<float>(cursor.y));
            set_maximized_viewer_button_hover(maximized_viewer_button_at(x, y));
            refresh_inline_control_hover(x, y);
        } else {
            set_maximized_viewer_button_hover(PreviewDockButton::None);
            set_inline_control_hover({});
        }
    }
    force_present_ = true;
}

void Win32App::open_maximized_preview(preview::PreviewProducerIdentity producer, int layout_output_id) {
    stop_viewport_zoom_motion();
    if (node_docs_.is_open()) node_docs_.close();
    clear_input_hint();
    preview_opener_hint_pending_ = false;
    set_preview_button_hover({});
    set_inline_control_hover({});
    reset_viewer_button_motion();
    preview_hovered_btn_ = PreviewDockButton::None;
    remember_maximized_preview_opener(producer.node_id, layout_output_id);
    maximized_preview_ = std::move(producer);
    update_menu_states(nullptr);
    maximized_preview_->run_revision = preview_host_.run_revision();
    ++maximized_view_ticket_;
    maximized_output_choice_ = maximized_preview_->output_id;
    modal_preview_viewport_.reset_fit();
    const bool animate = begin_maximized_viewer_motion(false, 0.0f);
    // Let real shell pixels cover the old swapchain frame until the rendered backdrop is present.
    shell_.set_overlay_active(true, animate);
    sync_shell_usage_source();
    update_chain_animation_timer();
    ::SetFocus(hwnd_);
    update_preview_pane_layout();
    force_present_ = true;
}

void Win32App::request_close_maximized_preview() {
    advance_maximized_viewer_motion();
    if (!maximized_preview_ || (maximized_viewer_motion_ && maximized_viewer_motion_->fade.exiting)) return;
    cancel_viewer_button_space();
    clear_input_hint();
    const float opacity = maximized_viewer_motion_ ? maximized_viewer_motion_->presented.opacity : 1.0f;
    // Restoring the window synchronously resizes the render surface. Start the exit on the restored bounds.
    if (preview_fullscreen_) {
        toggle_preview_fullscreen();
        if (!maximized_preview_) return;
    }
    if (opacity <= 0.0f || !begin_maximized_viewer_motion(true, opacity)) close_maximized_preview();
}

void Win32App::close_maximized_preview() {
    if (!maximized_preview_) return;
    stop_maximized_viewer_motion(false);
    reset_viewer_button_motion();
    preview_hovered_btn_ = PreviewDockButton::None;
    const bool show_focus = graph_accessibility_show_focus_;
    const bool viewer_laid_out = preview_modal_.visible;
    const bool has_picture_area = preview_modal_.image_rect.valid();
    maximized_preview_needs_initial_focus_ = false;
    stop_viewport_zoom_motion();
    if (!inline_node_editor_.seek_number_target_) {
        // A range EDIT needs the maximized field geometry to commit. Passive focus
        // can close directly so flush does not consume an active picture scrub.
        if (inline_node_editor_.edit_) inline_node_editor_.finish(*this);
        else inline_node_editor_.close(*this, false);
    }
    const bool same_document = maximized_preview_->document_revision == preview_host_.document_revision();
    maximized_preview_.reset();
    cancel_frame_seek(same_document, FrameSeekFinish::LeavingView);
    if (frame_seek_steps_ && frame_seek_steps_->view_ticket == maximized_view_ticket_) {
        if (same_document) finish_frame_seek_steps(FrameSeekFinish::LeavingView);
        else drop_frame_seek_steps();
    }
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/false);
    update_menu_states(nullptr);
    shell_.set_overlay_active(startup_splash_active_);
    sync_shell_usage_source();
    update_chain_animation_timer();
    if (preview_fullscreen_) toggle_preview_fullscreen();
    preview_modal_ = {};
    modal_preview_size_caption_.clear();
    maximized_frame_seek_ = {};
    auto opener = std::exchange(graph_accessibility_preview_return_focus_, std::nullopt);
    const auto& store = controller_.store();
    const auto* node = same_document && opener && opener->document == store.document_id()
        ? store.find_node(opener->id) : nullptr;
    graph_accessibility_focus_.reset();
    if (node && !node->is_collapsed) {
        if (viewer_laid_out) {
            const auto measured = std::ranges::find(measured_maximized_preview_openers_, *opener);
            if (has_picture_area && measured == measured_maximized_preview_openers_.end()) {
                measured_maximized_preview_openers_.push_back(*opener);
            } else if (!has_picture_area && measured != measured_maximized_preview_openers_.end()) {
                measured_maximized_preview_openers_.erase(measured);
            }
        }
        graph_accessibility_focus_ = std::move(opener);
    }
    graph_accessibility_show_focus_ = graph_accessibility_focus_.has_value() && show_focus;
    preview_opener_hint_pending_ = graph_accessibility_show_focus_;
    graph_accessibility_.focus_changed(graph_accessibility_focus_.value_or(accessibility::Key{}));
    force_present_ = true;
}

void Win32App::toggle_preview_fullscreen() {
    if (changing_window_fullscreen_ || (!preview_fullscreen_
        && (!maximized_preview_ || (maximized_viewer_motion_ && maximized_viewer_motion_->fade.exiting)))) return;
    remember_main_window_size();
    const HWND focused = ::GetFocus();
    if (preview_fullscreen_) {
        changing_window_fullscreen_ = true;
        const auto prior = *std::exchange(preview_fullscreen_, std::nullopt);
        ::SetWindowLongPtrW(hwnd_, GWL_STYLE, prior.style);
        if (prior.menu) ::SetMenu(hwnd_, prior.menu);
        ::SetWindowPlacement(hwnd_, &prior.placement);
        ::SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
            SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
    } else {
        PreviewFullscreenState prior{};
        prior.placement.length = sizeof(WINDOWPLACEMENT);
        MONITORINFO monitor{};
        monitor.cbSize = sizeof(MONITORINFO);
        if (!::GetWindowPlacement(hwnd_, &prior.placement)
            || !::GetMonitorInfoW(::MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST), &monitor)) return;
        changing_window_fullscreen_ = true;
        prior.style = ::GetWindowLongPtrW(hwnd_, GWL_STYLE);
        prior.menu = ::GetMenu(hwnd_);
        preview_fullscreen_ = prior;
        if (prior.menu) ::SetMenu(hwnd_, nullptr);
        ::SetWindowLongPtrW(hwnd_, GWL_STYLE,
            (prior.style & ~static_cast<LONG_PTR>(WS_OVERLAPPEDWINDOW)) | WS_POPUP);
        const RECT& target = monitor.rcMonitor;
        ::SetWindowPos(hwnd_, HWND_TOP, target.left, target.top, target.right - target.left,
            target.bottom - target.top, SWP_FRAMECHANGED | SWP_NOACTIVATE);
    }
    update_shell_layout();
    if (maximized_preview_ && inline_node_editor_.owns_edit(focused)
        && ::GetFocus() != focused && ::GetForegroundWindow() == hwnd_ && !is_any_modal_open()) {
        ::SetFocus(focused);
    }
    changing_window_fullscreen_ = false;
    // A synchronous resize can invalidate the preview during fullscreen entry.
    if (preview_fullscreen_ && !maximized_preview_) {
        toggle_preview_fullscreen();
        return;
    }
    remember_main_window_size();
    force_present_ = true;
}

void Win32App::refresh_inline_image_inventory() {
    const uint64_t previous_revision = image_inventory_revision_;
    preview_host_.refresh_image_inventory(image_inventory_revision_, image_inventory_);
    const auto& store = controller_.store();
    const auto& catalog = editor_catalog();
    if (previous_revision == image_inventory_revision_
        && scene_geometry_.synced_store_instance_id() == store.instance_id()
        && scene_geometry_.synced_document_id() == store.document_id()
        && scene_geometry_.synced_catalog_generation() == catalog.generation()) return;

    // Use published image sources on either side. Compare geometry is independent of viewport residency.
    std::vector<std::string> comparison_nodes;
    for (const auto& image_node : image_inventory_) {
        if (image_node.outputs.size() < 2u) continue;
        const auto* node = store.find_node(image_node.node_id);
        if (!node || node->schema_id != "chainner:image:view") continue;
        const auto* schema = catalog.find(node->schema_id);
        const auto count = std::ranges::count_if(image_node.outputs, [schema](int output) {
            return is_inline_image_output(schema, output);
        });
        if (count > 1) comparison_nodes.push_back(image_node.node_id);
    }
    scene_geometry_.set_image_comparison_nodes(std::move(comparison_nodes));
}

std::optional<Win32App::InlineCard> Win32App::make_inline_card(const preview::NodePreviewInventory& image_node,
    const InlinePreviewLayout& layout, float zoom, bool modal) const {
    const auto& record = controller_.store().nodes()[layout.node_index];
    const auto* schema = editor_catalog().find(record.schema_id);
    auto outputs = image_node.outputs;
    std::erase_if(outputs, [schema](int id) { return !is_inline_image_output(schema, id); });
    if (outputs.empty()) return std::nullopt;

    InlineCard card{};
    card.layout = layout;
    card.node_id = record.id;
    card.primary = outputs.front();
    card.outputs = std::move(outputs);
    if (layout.compare_toolbar.valid() && card.outputs.size() > 1u) {
        const JsonValue* compare = record.image_compare.is_object() ? &record.image_compare : nullptr;
        const auto read_choice = [&](std::string_view key) {
            const auto* value = compare ? compare->find(key) : nullptr;
            if (value && value->is_number()) {
                for (const int id : card.outputs) {
                    if (value->as_number() == id) return id;
                }
            }
            return -1;
        };
        const int saved_a = read_choice("a");
        const int saved_b = read_choice("b");
        card.primary = saved_a >= 0 ? saved_a : *std::find_if(card.outputs.begin(), card.outputs.end(),
            [&](int id) { return id != saved_b; });
        card.secondary = saved_b >= 0 && saved_b != card.primary ? saved_b
            : *std::find_if(card.outputs.begin(), card.outputs.end(), [&](int id) { return id != card.primary; });
        card.split = static_cast<float>(comparison_split_value(record));
        card.controls = layout_preview_comparison_controls(layout.compare_toolbar, zoom, true);
    }
    if (modal && card.primary != maximized_output_choice_) {
        if (card.secondary != maximized_output_choice_) return std::nullopt;
        card.secondary = std::exchange(card.primary, maximized_output_choice_);
    }
    card.label_a = comparison_image_caption(schema, &record, card.primary, 'A');
    if (card.secondary) card.label_b = comparison_image_caption(schema, &record, *card.secondary, 'B');
    return card;
}

std::optional<preview::InlinePreviewSource> Win32App::inline_preview_source(
    const InlineCard& card, int output, uint32_t* ready_slot) const {
    const auto document = preview_host_.document_revision();
    // An offscreen slot can still hold its committed decoded image.
    for (uint32_t i = 1; i < std::min(inline_requests_.size(), inline_frames_.size()); ++i) {
        const auto& request = inline_requests_[i];
        if (request.node_id != card.node_id || request.output_id != output
            || request.export_state != preview::InlinePreviewExport::None) continue;
        const auto& frame = inline_frames_[i];
        const bool provisional = card.pane_visible && owns_uploaded_provisional_inline(frame);
        const auto& texture = provisional ? frame.provisional_texture : frame.texture;
        const auto& producer = texture.producer;
        if (!texture.valid || producer.document_revision != document
            || producer.node_id != card.node_id || producer.output_id != output) continue;
        const auto [width, height] = effective_inline_source_dims(frame, provisional);
        if (ready_slot) *ready_slot = i;
        return preview::InlinePreviewSource{producer, width, height};
    }
    // A published source may be available before this card has ever occupied a texture slot.
    return preview_host_.committed_inline_source(card.node_id, output);
}

std::optional<Win32App::InlineCard> Win32App::graph_inline_preview_card(size_t node_index,
    const GraphSceneGeometry& geometry, const Viewport& viewport, preview::PreviewProducerIdentity* primary_source) const {
    if (node_index >= geometry.nodes().size() || image_inventory_.empty()) return std::nullopt;
    const auto& node = geometry.nodes()[node_index];
    if (node.is_collapsed) return std::nullopt;
    const auto ports = std::span(geometry.output_ports()).subspan(node.output_begin, node.output_count);
    const auto port = std::ranges::find_if(ports, [](const auto& output) { return output.field.valid(); });
    if (port == ports.end()) return std::nullopt;
    const auto& id = controller_.store().nodes()[node_index].id;
    const auto inventory = std::ranges::find(image_inventory_, id, &preview::NodePreviewInventory::node_id);
    if (inventory == image_inventory_.end()) return std::nullopt;
    const float zoom = static_cast<float>(viewport.zoom);
    const auto layout = project_inline_preview_layout(node, *port, viewport);
    if (!layout.pane.valid()) return std::nullopt;
    auto card = make_inline_card(*inventory, layout, zoom, false);
    if (!card) return std::nullopt;

    const auto canvas = canvas_bounds();
    card->pane_visible = layout.pane.x0 < canvas.x1 && layout.pane.x1 > canvas.x0
        && layout.pane.y0 < canvas.y1 && layout.pane.y1 > canvas.y0;
    auto a = inline_preview_source(*card, card->primary, &card->slot_a);
    if (!a) return std::nullopt;
    card->picture = contain_preview(layout.pane, a->source_width, a->source_height, zoom);
    if (!card->picture.valid()) return std::nullopt;
    if (card->secondary) {
        if (inline_preview_source(*card, *card->secondary, &card->slot_b)) {
            const float divider = card->picture.x0 + card->picture.width() * card->split;
            card->comparison_split = layout_preview_comparison_split(card->picture, layout.pane, divider, zoom);
        } else {
            card->clear_comparison();
        }
    }
    if (primary_source) *primary_source = std::move(a->producer);
    return card;
}

void Win32App::collect_inline_cards(const GraphSceneGeometry& geometry, const Viewport& viewport,
                                    const preview::PaneRect& canvas, bool modal_view, std::vector<InlineCard>& cards) {
    cards.clear();
    if (image_inventory_.empty()) return;

    const auto& store = controller_.store();
    const double left = viewport.screen_to_world_x(canvas.x0);
    const double right = viewport.screen_to_world_x(canvas.x1);
    const double top = viewport.screen_to_world_y(canvas.y0);
    const double bottom = viewport.screen_to_world_y(canvas.y1);
    const auto intersects_canvas = [&canvas](const preview::PaneRect& rect) {
        return rect.valid() && rect.x0 < canvas.x1 && rect.x1 > canvas.x0
            && rect.y0 < canvas.y1 && rect.y1 > canvas.y0;
    };
    for (const auto& image_node : image_inventory_) {
        const auto index = store.find_node_index(image_node.node_id);
        if (!index || *index >= geometry.nodes().size()) continue;
        const auto& node = geometry.nodes()[*index];
        const auto& record = store.nodes()[*index];
        const bool modal = modal_view && maximized_preview_ && maximized_preview_->node_id == record.id;
        if (modal_view && !modal) continue;
        if (!modal && (node.box.x + node.box.width <= left || node.box.x >= right
            || node.box.y + node.box.height <= top || node.box.y >= bottom)) continue;
        for (uint32_t i = 0; i < node.output_count; ++i) {
            const auto& port = geometry.output_ports()[node.output_begin + i];
            if (!port.field.valid()) continue;
            const auto layout = project_inline_preview_layout(node, port, viewport);
            const bool pane_visible = modal || intersects_canvas(layout.pane);
            if (!pane_visible && !intersects_canvas(layout.compare_toolbar)) break;
            if (auto card = make_inline_card(image_node, layout, static_cast<float>(viewport.zoom), modal)) {
                card->pane_visible = pane_visible;
                cards.push_back(std::move(*card));
            }
            break;
        }
    }
    std::sort(cards.begin(), cards.end(), [](const InlineCard& a, const InlineCard& b) {
        return a.layout.node_index < b.layout.node_index;
    });

}

InlinePreviewVisual Win32App::card_preview_visual(InlineCard& card, const preview::PaneRect& pane,
    const preview::PaneRect& scissor, preview::PreviewBackdrop backdrop, bool inline_card,
    float projected_zoom, float logical_zoom, bool allow_provisional) {
    const auto& a = inline_frames_[card.slot_a];
    const auto& b = inline_frames_[card.slot_b];
    const bool prov_a = allow_provisional && owns_uploaded_provisional_inline(a);
    const bool prov_b = allow_provisional && card.secondary.has_value()
        && !prov_a && owns_uploaded_provisional_inline(b);
    const auto& tex_a = prov_a ? a.provisional_texture : a.texture;
    const auto& tex_b = prov_b ? b.provisional_texture : b.texture;
    if (inline_card && card.secondary
        && ((!tex_a.valid && !inline_preview_source(card, card.primary))
            || (!tex_b.valid && !inline_preview_source(card, *card.secondary)))) {
        card.clear_comparison();
    }
    const uint32_t slot_a = prov_a ? preview::kProvisionalInlineTextureSlot : card.slot_a;
    const uint64_t gen_a = prov_a ? provisional_inline_texture_gen_ : inline_texture_generations_[card.slot_a];
    const uint32_t slot_b = prov_b ? preview::kProvisionalInlineTextureSlot : card.slot_b;
    const uint64_t gen_b = prov_b ? provisional_inline_texture_gen_ : inline_texture_generations_[card.slot_b];
    const auto [a_src_w, a_src_h] = effective_inline_source_dims(a, prov_a);
    const auto [b_src_w, b_src_h] = effective_inline_source_dims(b, prov_b);
    const float opacity = inline_card && scene_geometry_.card_state(card.layout.node_index).mode.effectively_disabled()
        ? 0.75f : 1.0f;
    InlinePreviewVisual visual{};
    visual.node_index = card.layout.node_index;
    visual.layout_output_id = card.layout.layout_output_id;
    visual.maximize_button = card.maximize_button();
    if (!card.secondary) visual.backdrop_button = card.layout.backdrop_button;
    visual.comparison = card.controls;
    visual.label_a = card.label_a;
    visual.label_b = card.label_b;
    visual.loading = !tex_a.valid && a.loading;
    visual.error = a.error;

    if (tex_a.valid && card.picture.valid()) {
        visual.draws.push_back(preview_texture_draw(slot_a, gen_a,
            tex_a, pane, card.picture, scissor, backdrop, inline_card, projected_zoom, logical_zoom, pane.width(), opacity));
        if (card.secondary && tex_b.valid) {
            visual.has_comparison_pictures = true;
            const auto b_picture = contain_preview(card.picture, b_src_w, b_src_h,
                std::numeric_limits<float>::infinity());
            const float divider = card.picture.x0 + card.picture.width() * card.split;
            auto right_clip = scissor;
            right_clip.x0 = std::max(right_clip.x0, divider);
            if (right_clip.valid()) {
                const float b_width = preview::inline_comparison_width_px(pane.width(),
                    a_src_w, a_src_h, b_src_w, b_src_h);
                visual.draws.push_back(preview_texture_draw(slot_b, gen_b,
                    tex_b, card.picture, b_picture, right_clip, backdrop, inline_card, projected_zoom, logical_zoom,
                    b_width, opacity));
            }
            const preview::PaneRect clip{
                std::max(scissor.x0, pane.x0), std::max(scissor.y0, pane.y0),
                std::min(scissor.x1, pane.x1), std::min(scissor.y1, pane.y1)
            };
            card.comparison_split = layout_preview_comparison_split(card.picture, clip, divider, projected_zoom);
            visual.comparison_split = card.comparison_split;
        }
        if (inline_card) {
            const uint64_t current = preview_input_signature(card.layout.node_index);
            const auto outdated = [current](const preview::PreviewTextureMetadata& texture) {
                return texture.input_signature != 0u && current != 0u && texture.input_signature != current;
            };
            const auto effective_outdated = [&](const preview::PreviewTextureMetadata& active,
                                                const preview::PreviewTextureMetadata& committed) {
                return active.input_signature != 0u ? outdated(active) : (committed.valid && outdated(committed));
            };
            visual.stale = effective_outdated(tex_a, a.texture)
                || (card.secondary && tex_b.valid && effective_outdated(tex_b, b.texture));
            // While its individual seek is in flight, the previous frame follows the
            // slider. A concurrent upstream/content edit must still mark it stale.
            if (visual.stale && frame_preview_owner_ && frame_preview_owner_->node_id == card.node_id
                && frame_preview_owner_->seek_input_signature == current
                && cached_exec_snap_.frame_preview && cached_exec_snap_.exec_status == ExecutionStatus::Running
                && frame_preview_owner_->run_revision == backend_.active_run_revision()) {
                visual.stale = false;
            }
        }
    }
    return visual;
}

void Win32App::update_inline_card_previews(const Viewport& viewport) {
    const auto& geometry = synced_scene_geometry();
    collect_inline_cards(geometry, viewport, canvas_bounds(), maximized_preview_.has_value(), inline_cards_);
    const auto& store = controller_.store();
    if (image_inventory_.empty() && inline_requests_.size() <= 1u) {
        (void)clear_provisional_inline_texture();
        return;
    }
    const bool preparing_or_capturing = pending_viewport_export_.active && pending_viewport_export_.file_work_request_id == 0u;
    if (image_inventory_.empty() && !preparing_or_capturing) inline_requests_.resize(1u);
    for (auto& request : inline_requests_) {
        if (request.export_state != preview::InlinePreviewExport::None) continue;
        request.visible = false;
        if (!request.node_id.empty() && !store.find_node(request.node_id)) request = {};
    }
    // First preserve visible occupants; a new card can use only an unclaimed slot.
    auto assign_slot = [&](InlineCard& card, int output, uint32_t& slot, bool reuse_only) {
        if (slot != 0u) return;
        for (uint32_t i = 1u; i < inline_requests_.size(); ++i) {
            const auto& request = inline_requests_[i];
            const bool match = reuse_only ? request.node_id == card.node_id && request.output_id == output
                : request.node_id.empty() && request.export_state == preview::InlinePreviewExport::None;
            if (!match) continue;
            slot = i;
            break;
        }
        if (!reuse_only && slot == 0u && inline_requests_.size() < preview::kMaxInlinePreviewTextureSlots) {
            slot = static_cast<uint32_t>(inline_requests_.size());
            inline_requests_.emplace_back();
        }
        if (!reuse_only && slot == 0u) {
            const auto parked = std::find_if(inline_requests_.begin() + 1, inline_requests_.end(),
                [](const auto& request) { return !request.visible && request.export_state == preview::InlinePreviewExport::None; });
            if (parked != inline_requests_.end()) slot = static_cast<uint32_t>(parked - inline_requests_.begin());
        }
        if (slot != 0u && inline_requests_[slot].export_state == preview::InlinePreviewExport::None) {
            inline_requests_[slot] = {card.node_id, output, maximized_preview_ ? 0.0f : card.layout.pane.width(), true};
        }
    };
    for (const bool reuse_only : {true, false}) {
        for (auto& card : inline_cards_) {
            if (!card.pane_visible) continue;
            assign_slot(card, card.primary, card.slot_a, reuse_only);
            if (card.secondary) assign_slot(card, *card.secondary, card.slot_b, reuse_only);
        }
    }
    // Keep the A/B slot relationship at full size as well as inline.
    for (const auto& card : inline_cards_) {
        if (card.slot_b != 0u && inline_requests_[card.slot_b].export_state == preview::InlinePreviewExport::None) {
            inline_requests_[card.slot_b].contain_in_slot = card.slot_a;
        }
    }

    refresh_inline_preview_textures();
}

void Win32App::refresh_inline_preview_textures() {
    if (const auto released = preview_host_.update_inline_previews(inline_requests_, inline_frames_);
        !released.empty()) {
        backend_.release_preview_run(released);
    }
    inline_texture_generations_.resize(inline_frames_.size());
    const uint64_t doc_rev = preview_host_.document_revision();
    std::optional<preview::DecodedPreviewImage> provisional_upload;
    bool any_provisional_clear = false;
    bool any_provisional_still_active = false;

    for (uint32_t i = 1u; i < inline_frames_.size(); ++i) {
        auto& result = inline_frames_[i];
        const bool is_live_request = i < inline_requests_.size();
        const bool is_export = is_live_request
            && inline_requests_[i].export_state != preview::InlinePreviewExport::None;
        const bool committed_uploaded = result.upload.has_value();

        // 1. Committed card texture (slot i in 1..256) — never overwritten or cleared by interim frames.
        if (result.upload || result.clear_texture) {
            const uint64_t generation = ++next_inline_texture_generation_;
            inline_texture_generations_[i] = generation;
            if (result.upload) {
                queue_preview_texture_update(i, {PreviewTextureOpKind::Upload, generation, std::move(result.upload)});
            } else {
                queue_preview_texture_update(i, {PreviewTextureOpKind::Clear, generation, {}});
            }
        }

        // 2. Shared short-lived provisional inline overlay (bounded reserved slot kProvisionalInlineTextureSlot).
        if (!is_export && result.provisional_slot == preview::kProvisionalInlineTextureSlot) {
            if (result.clear_provisional_texture) {
                any_provisional_clear = true;
            }
            const bool provisional_meta_current = is_live_request
                && !inline_requests_[i].node_id.empty()
                && result.provisional_texture.valid
                && !result.clear_provisional_texture
                && !committed_uploaded
                && result.provisional_texture.producer.document_revision == doc_rev
                && result.provisional_texture.producer.node_id == inline_requests_[i].node_id
                && result.provisional_texture.producer.output_id == inline_requests_[i].output_id
                && !(result.texture.valid
                    && provisional_superseded_by_committed(result.provisional_texture.producer, result.texture.producer));

            if (result.upload_provisional.has_value()) {
                const auto& candidate = *result.upload_provisional;
                if (provisional_meta_current
                    && candidate.valid()
                    && result.provisional_texture.producer.same_output(candidate.producer)) {
                    provisional_upload = std::move(result.upload_provisional);
                    any_provisional_still_active = true;
                } else {
                    // Ignore obsolete or mismatched reduced update without disturbing committed slot i.
                    result.upload_provisional.reset();
                }
            } else if (provisional_meta_current
                && provisional_inline_has_image_
                && provisional_inline_producer_
                && provisional_inline_producer_->same_output(result.provisional_texture.producer)) {
                any_provisional_still_active = true;
            }
        }
    }

    if (provisional_upload.has_value()) {
        ++provisional_inline_texture_gen_;
        provisional_inline_has_image_ = true;
        provisional_inline_producer_ = provisional_upload->producer;
        queue_preview_texture_update(
            preview::kProvisionalInlineTextureSlot,
            {PreviewTextureOpKind::Upload, provisional_inline_texture_gen_, std::move(provisional_upload)}
        );
        force_present_ = true;
    } else if (any_provisional_clear || (provisional_inline_has_image_ && !any_provisional_still_active)) {
        (void)clear_provisional_inline_texture();
    }

    inline_frames_.resize(inline_requests_.size());
    inline_texture_generations_.resize(inline_requests_.size());
    bool loading = false;
    for (uint32_t i = 1u; i < inline_frames_.size(); ++i) {
        const auto& result = inline_frames_[i];
        const bool is_export = inline_requests_[i].export_state != preview::InlinePreviewExport::None;
        const bool has_provisional = !is_export && owns_uploaded_provisional_inline(result);
        loading = loading || (inline_requests_[i].visible
            && !result.texture.valid && !has_provisional && result.loading && result.error.empty());
    }
    if (inline_preview_loading_ != loading) {
        inline_preview_loading_ = loading;
        update_chain_animation_timer();
    }
}

void Win32App::queue_preview_texture_update(uint32_t texture_slot, PreviewTextureUpdate update) {
    if (pending_render_preview_updates_.size() <= texture_slot) {
        pending_render_preview_updates_.resize(texture_slot + 1u);
    }
    pending_render_preview_updates_[texture_slot] = std::move(update);
}

const Win32App::InlineCard* Win32App::comparison_card_at(float x, float y) {
    if (maximized_preview_) {
        return inline_cards_.empty() || !inline_cards_.front().secondary ? nullptr : &inline_cards_.front();
    }
    if (inline_cards_.empty()) return nullptr;
    const auto index = canvas_node_at(x, y);
    if (!index || !scene_geometry_.nodes()[*index].has_image_comparison) return nullptr;
    const auto* card = find_inline_card(*index);
    return card && card->secondary ? card : nullptr;
}

PreviewDockButton Win32App::comparison_button_at(const InlineCard& card, float x, float y) noexcept {
    const auto contains = [x, y](const preview::PaneRect& rect) { return rect.valid() && rect.contains(x, y); };
    if (contains(card.controls.pick_a)) return PreviewDockButton::PickA;
    if (contains(card.controls.pick_b)) return PreviewDockButton::PickB;
    if (contains(card.controls.swap)) return PreviewDockButton::Swap;
    if (contains(card.controls.backdrop)) return PreviewDockButton::Backdrop;
    return PreviewDockButton::None;
}

PreviewDockButton Win32App::maximized_viewer_button_at(float x, float y) const noexcept {
    if (!maximized_preview_ || !preview_modal_.visible || !preview_modal_.header_rect.contains(x, y))
        return PreviewDockButton::None;
    if (!inline_cards_.empty()) {
        const auto& card = inline_cards_.front();
        if (card.node_id == maximized_preview_->node_id && card.secondary
            && controller_.store().envelope().can_edit_and_save()) {
            const auto button = comparison_button_at(card, x, y);
            if (is_comparison_select(button) || button == PreviewDockButton::Swap) return button;
        }
    }
    return preview_modal_.hit_test_button(x, y);
}

void Win32App::set_maximized_viewer_button_hover(PreviewDockButton button) {
    if (preview_hovered_btn_ == button) return;
    if (preview_hovered_btn_ == PreviewDockButton::None && button != PreviewDockButton::None) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
    }
    preview_hovered_btn_ = button;
    force_present_ = true;
}

double Win32App::comparison_split_value(const NodeRecord& node) const noexcept {
    if (comparison_split_draft_ && comparison_drag_node_ == node.id) return *comparison_split_draft_;
    const auto* split = node.image_compare.find("split");
    if (!split || !split->is_number() || !std::isfinite(split->as_number())) return 0.5;
    return std::clamp(split->as_number(), 0.0, 1.0);
}

void Win32App::commit_comparison_split(std::string_view node_id, double split) {
    const auto* node = controller_.store().find_node(node_id);
    if (!node || split == comparison_split_value(*node)) return;
    JsonValue edit = JsonValue::make_object();
    edit.set("split", split);
    save_image_comparison(node_id, edit);
}

void Win32App::set_comparison_split(const InlineCard& card, double split) {
    if (!card.secondary || !std::isfinite(split)) return;
    split = std::clamp(split, 0.0, 1.0);
    if (drag_mode_ == DragMode::PreviewComparisonSplit) {
        comparison_split_draft_ = static_cast<float>(split);
        force_present_ = true;
    } else {
        commit_comparison_split(card.node_id, split);
    }
}

bool Win32App::save_image_comparison(std::string_view node_id, const JsonValue& changed_fields) {
    const auto* node = controller_.store().find_node(node_id);
    if (!node) return false;
    auto value = node->image_compare.is_object() ? node->image_compare : JsonValue::make_object();
    for (const auto& [key, field] : changed_fields.as_object()) value.set(key, field);
    const auto result = controller_.apply_authoring(AuthoringEdit::make_set_node_property(
        std::string(node_id), NodeAuthoringProperty::ImageCompare, std::move(value)), editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not save comparison settings." : result.error, true);
    } else if (result.changed) {
        on_graph_mutated(false);
    }
    return result.ok;
}

bool Win32App::begin_comparison_interaction(float x, float y) {
    const auto* card = comparison_card_at(x, y);
    if (!card) return false;
    const auto button = comparison_button_at(*card, x, y);
    if (button != PreviewDockButton::None) {
        comparison_drag_node_ = card->node_id;
        comparison_pressed_btn_ = button;
        if (!maximized_preview_) {
            if (button == PreviewDockButton::Backdrop || button == PreviewDockButton::Swap) {
                set_preview_button_hover(card->node_id, button == PreviewDockButton::Swap
                    ? InlinePreviewButtonKind::Swap : InlinePreviewButtonKind::Backdrop, true);
            } else if (is_comparison_select(button)) {
                set_preview_button_hover(card->node_id,
                    button == PreviewDockButton::PickA ? InlinePreviewButtonKind::PickA : InlinePreviewButtonKind::PickB, true);
            } else {
                set_preview_button_hover({});
            }
        } else if (button == PreviewDockButton::Swap) {
            force_present_ = true;
        }
        drag_mode_ = DragMode::PreviewComparisonButton;
    } else {
        const auto& grab = card->comparison_split.hit;
        if (!grab.valid() || !grab.contains(x, y)) return false;
        if (!maximized_preview_) focus_inline_comparison_split(*card);
        comparison_drag_node_ = card->node_id;
        drag_mode_ = DragMode::PreviewComparisonSplit;
        comparison_split_start_ = card->split;
        set_comparison_split(*card, (x - card->picture.x0) / card->picture.width());
    }
    ::SetCapture(hwnd_);
    return true;
}

void Win32App::execute_comparison_button(const InlineCard& card, PreviewDockButton button) {
    if (button == PreviewDockButton::Backdrop) {
        const bool dismiss_hint = input_hint_ && input_hint_->key.kind == NodeHintKey::Kind::PreviewBackdrop
            && input_hint_->preview_node_id == card.node_id;
        action_preview_cycle_backdrop();
        if (dismiss_hint && input_hint_ && input_hint_->key.kind == NodeHintKey::Kind::PreviewBackdrop) {
            const auto& hint = *input_hint_;
            const auto label = preview_backdrop_label();
            if (!hint.deadline && !hint.dismissed && hint.shown_text != label) {
                shell_.update_inline_preview_hint_text(label);
            }
            clear_input_hint(true, true);
        }
        return;
    }
    if (!card.secondary) return;
    const std::string node_id = card.node_id;
    const uint64_t document = preview_host_.document_revision();
    const auto outputs = card.outputs;
    int side_a = card.primary;
    int side_b = *card.secondary;
    if (button == PreviewDockButton::Swap) {
        if (maximized_preview_) dismiss_viewer_control_hint(button);
        if (input_hint_ && input_hint_->key.kind == NodeHintKey::Kind::PreviewSwap
            && input_hint_->preview_node_id == node_id) clear_input_hint(true, true);
        std::swap(side_a, side_b);
    } else {
        const bool pick_a = button == PreviewDockButton::PickA;
        const auto& rect = pick_a ? card.controls.pick_a : card.controls.pick_b;
        POINT point = maximized_viewer_presented_point(rect.x0, rect.y1);
        ::ClientToScreen(hwnd_, &point);
        HMENU menu = ::CreatePopupMenu();
        if (!menu) return;
        const auto* node = controller_.store().find_node(node_id);
        const auto* schema = node ? editor_catalog().find(node->schema_id) : nullptr;
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto label = utf8_to_wide(comparison_image_caption(schema, node, outputs[i], pick_a ? 'A' : 'B'));
            const int current = pick_a ? side_a : side_b;
            ::AppendMenuW(menu, MF_STRING | (outputs[i] == current ? MF_CHECKED : 0),
                static_cast<UINT_PTR>(i + 1u), label.c_str());
        }
        UINT selected = 0;
        synchronize_control_motion_scope();
        comparison_select_in_menu_ = ComparisonSelect{
            card.layout.node_index, card.layout.layout_output_id, button, maximized_preview_.has_value()};
        force_present_ = true;
        // The refresh also runs inside the native menu loop while the selector owns focus.
        if (!control_motion_tick_.active()) control_motion_tick_.start(hwnd_, kTimerControlMotion);
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            selected = static_cast<UINT>(::TrackPopupMenu(menu, TPM_RETURNCMD | TPM_LEFTALIGN | TPM_TOPALIGN,
                point.x, point.y, 0, hwnd_, nullptr));
        }
        comparison_select_in_menu_.reset();
        force_present_ = true;
        ::DestroyMenu(menu);
        if (selected == 0u || selected > outputs.size() || document != preview_host_.document_revision()) return;
        const int output = outputs[selected - 1u];
        if (pick_a) {
            if (output == side_b) side_b = side_a;
            side_a = output;
        } else {
            if (output == side_a) side_a = side_b;
            side_b = output;
        }
    }
    // The popup pumps messages, so access the original card only before opening it.
    JsonValue fields = JsonValue::make_object();
    fields.set("a", side_a);
    fields.set("b", side_b);
    if (save_image_comparison(node_id, fields) && maximized_preview_) maximized_output_choice_ = side_a;
    force_present_ = true;
}

void Win32App::poll_preview_updates_for_render() {
    preview::PreviewPollResult poll = preview_host_.poll_for_renderer();
    const preview::PreviewDisplayInfo info = preview_host_.display_info();
    if (!poll.error.empty()) set_preview_failure(info.node_id, std::move(poll.error));
    if (poll.upload_image && chrome_.erase_preview_failure(info.node_id)) force_present_ = true;
    const bool prev_available = preview_has_available_preview_;
    preview_has_available_preview_ = info.has_available_preview;
    bool layout_changed = (prev_available != preview_has_available_preview_);

    const bool committed_uploaded = poll.upload_image.has_value();
    if (committed_uploaded) {
        ++preview_texture_gen_;
        preview_has_ready_image_ = true;
        preview_texture_producer_ = poll.upload_image->producer;
        queue_preview_texture_update(0u, {PreviewTextureOpKind::Upload, preview_texture_gen_, std::move(poll.upload_image)});
        layout_changed = true;
        force_present_ = true;
    } else if (poll.clear_texture) {
        ++preview_texture_gen_;
        preview_has_ready_image_ = false;
        preview_texture_producer_.reset();
        queue_preview_texture_update(0u, {PreviewTextureOpKind::Clear, preview_texture_gen_, {}});
        layout_changed = true;
        force_present_ = true;
    }

    // Short-lived provisional dock overlay (bounded reserved slot kProvisionalDockTextureSlot).
    // Never overwrites or clears committed slot 0; a winning committed full supersedes any interim.
    if (poll.provisional_slot == preview::kProvisionalDockTextureSlot) {
        if (poll.clear_provisional_texture) {
            poll.upload_provisional_image.reset();
            if (clear_provisional_dock_texture()) {
                layout_changed = true;
            }
        } else if (poll.upload_provisional_image.has_value()) {
            const auto& provisional = *poll.upload_provisional_image;
            const bool same_output_committed_now = committed_uploaded
                && preview_texture_producer_.has_value()
                && preview_texture_producer_->node_id == provisional.producer.node_id
                && preview_texture_producer_->output_id == provisional.producer.output_id;
            const bool valid_and_current = provisional.valid()
                && provisional.producer.document_revision == preview_host_.document_revision()
                && info.showing_provisional
                && info.provisional_slot == preview::kProvisionalDockTextureSlot
                && info.provisional_producer.has_value()
                && info.provisional_producer->same_output(provisional.producer)
                && !same_output_committed_now
                && !(preview_has_ready_image_ && preview_texture_producer_
                    && provisional_superseded_by_committed(provisional.producer, *preview_texture_producer_));
            if (valid_and_current) {
                ++provisional_dock_texture_gen_;
                provisional_dock_has_image_ = true;
                provisional_dock_producer_ = provisional.producer;
                queue_preview_texture_update(
                    preview::kProvisionalDockTextureSlot,
                    {PreviewTextureOpKind::Upload, provisional_dock_texture_gen_, std::move(poll.upload_provisional_image)}
                );
                layout_changed = true;
                force_present_ = true;
            } else {
                // Ignore obsolete or mismatched reduced update; retire any stale provisional overlay.
                poll.upload_provisional_image.reset();
                if ((!info.showing_provisional || !owns_uploaded_provisional_dock(info))
                    && clear_provisional_dock_texture()) {
                    layout_changed = true;
                }
            }
        } else if (!info.showing_provisional
            || !owns_uploaded_provisional_dock(info)
            || (committed_uploaded && provisional_dock_producer_ && preview_texture_producer_
                && preview_texture_producer_->node_id == provisional_dock_producer_->node_id
                && preview_texture_producer_->output_id == provisional_dock_producer_->output_id)) {
            if (clear_provisional_dock_texture()) {
                layout_changed = true;
            }
        }
    } else if (!info.showing_provisional || !owns_uploaded_provisional_dock(info)) {
        if (clear_provisional_dock_texture()) {
            layout_changed = true;
        }
    }

    if (poll.clear_provisional_inline_texture
        && poll.provisional_inline_slot == preview::kProvisionalInlineTextureSlot) {
        (void)clear_provisional_inline_texture();
    }

    // Supply the active display extent as soon as metadata arrives, before any pixels are ready.
    if (layout_changed) {
        update_preview_pane_layout();
    }

    // Forward pending texture Upload/Clear immediately if we cannot submit a FrameScene right now
    // (minimized or render owner still initializing), so texture mutations are never lost.
    if (has_preview_updates(pending_render_preview_updates_)
        && (client_w_ == 0 || client_h_ == 0 || render_lifecycle_ == RenderLifecycle::Initializing)) {
        if (render_lifecycle_ != RenderLifecycle::NotStarted
            && render_lifecycle_ != RenderLifecycle::Releasing
            && render_lifecycle_ != RenderLifecycle::SurfaceGone) {
            render_worker_.submit_preview_updates(std::exchange(pending_render_preview_updates_, {}));
        }
    }
}

void Win32App::execute_preview_button(PreviewDockButton btn) {
    if (maximized_preview_) dismiss_viewer_control_hint(btn);
    switch (btn) {
        case PreviewDockButton::None:
            break;
        case PreviewDockButton::Fit:
            action_preview_fit();
            break;
        case PreviewDockButton::Actual:
            action_preview_actual();
            break;
        case PreviewDockButton::PrevOutput:
            action_preview_cycle_output(-1);
            break;
        case PreviewDockButton::NextOutput:
            action_preview_cycle_output(+1);
            break;
        case PreviewDockButton::Backdrop:
            action_preview_cycle_backdrop();
            break;
        case PreviewDockButton::Fullscreen:
            toggle_preview_fullscreen();
            break;
        case PreviewDockButton::PickA:
        case PreviewDockButton::PickB:
        case PreviewDockButton::Swap:
            break;
        case PreviewDockButton::Hide:
            if (maximized_preview_) {
                request_close_maximized_preview();
                break;
            }
            preview_user_hidden_ = true;
            preview_user_requested_dock_ = false;
            update_preview_pane_layout();
            break;
    }
}

void Win32App::show_canvas_or_preview_context_menu(float mx, float my) {
    if (!hwnd_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }

    POINT screen_pt{static_cast<LONG>(mx), static_cast<LONG>(my)};
    ::ClientToScreen(hwnd_, &screen_pt);

    // 1. Right-click inside docked preview pane: native Preview context menu.
    if (preview_dock_.contains_outer(mx, my)) {
        const preview::PreviewDisplayInfo info = preview_host_.display_info();
        HMENU pop = ::CreatePopupMenu();
        if (!pop) return;

        std::string taken;
        const auto label = [&](std::string_view key, std::string_view english) {
            return utf8_to_wide(translate_menu_label(translator_, key, english, taken));
        };
        ::AppendMenuW(pop, MF_STRING | (info.has_image ? MF_ENABLED : MF_GRAYED), kStockCmdViewPreviewFit,
            label("menu.previewFitImage", "&Fit Image").c_str());
        ::AppendMenuW(pop, MF_STRING | (info.has_image ? MF_ENABLED : MF_GRAYED), kStockCmdViewPreviewActual,
            label("menu.previewActualPixels", "&Actual Pixels (1:1)").c_str());
        ::AppendMenuW(pop, MF_STRING, kStockCmdViewPreviewBackdrop, label("menu.previewCycleBackdrop", "Cycle &Backdrop").c_str());
        ::AppendMenuW(pop, MF_STRING | (info.auto_follow ? MF_CHECKED : MF_UNCHECKED), kStockCmdViewPreviewAutoFollow,
            label("menu.previewAutoFollow", "Auto-F&ollow Output").c_str());

        if (info.available_outputs.size() > 1u) {
            ::AppendMenuW(pop, MF_SEPARATOR, 0, nullptr);
            for (size_t i = 0; i < info.available_outputs.size() && i < 32u; ++i) {
                const int out_id = info.available_outputs[i];
                const std::string id = std::to_string(out_id);
                const std::wstring lbl = utf8_to_wide(menu_label(
                    translator_.translate_format("menu.previewOutput", "Output #{{id}}", {{"id", id}}),
                    "Output #" + id, taken));
                const UINT flags = MF_STRING | (out_id == info.output_id ? MF_CHECKED : MF_UNCHECKED);
                ::AppendMenuW(pop, flags, kCtxPreviewOutputBase + static_cast<UINT>(i), lbl.c_str());
            }
        }

        ::AppendMenuW(pop, MF_SEPARATOR, 0, nullptr);
        ::AppendMenuW(pop, MF_STRING | ((info.has_image || info.has_available_preview || !info.last_error.empty()) ? MF_ENABLED : MF_GRAYED), kStockCmdViewPreviewClear,
            label("menu.previewClear", "C&lear Preview").c_str());
        ::AppendMenuW(pop, MF_STRING, kStockCmdViewTogglePreview, label("menu.previewHide", "&Hide Preview Pane").c_str());

        UINT cmd = 0;
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            cmd = static_cast<UINT>(::TrackPopupMenu(
                pop, TPM_RIGHTBUTTON | TPM_RETURNCMD | TPM_NONOTIFY,
                screen_pt.x, screen_pt.y, 0, hwnd_, nullptr
            ));
        }
        ::DestroyMenu(pop);

        if (cmd >= kCtxPreviewOutputBase && cmd < kCtxPreviewOutputBase + 32u) {
            const size_t idx = static_cast<size_t>(cmd - kCtxPreviewOutputBase);
            if (idx < info.available_outputs.size()) {
                if (preview_host_.set_selected_output(info.available_outputs[idx])) {
                    poll_preview_updates_for_render();
                    update_preview_pane_layout();
                }
            }
        } else if (cmd != 0) {
            on_menu_command(cmd);
        }
        return;
    }

    if (!canvas_bounds().contains(mx, my)) {
        return;
    }

    const Viewport vp = canvas_screen_viewport();
    const double world_x = vp.screen_to_world_x(mx);
    const double world_y = vp.screen_to_world_y(my);
    const bool selectable = !chrome_.canvas_interaction_locked;
    const auto& store = controller_.store();
    const auto& geometry = synced_scene_geometry();
    if (marquee_selection_contains(mx, my)) {
        show_selected_nodes_context_menu(screen_pt);
        return;
    }
    if (show_frame_seek_context_menu(mx, my)) return;

    const float height = canvas_hit_height();
    auto hit = hit_test_canvas(geometry, store, vp, chrome_, mx, my, height);
    prefer_inline_slider_thumb(hit, mx, my);

    // Stock Handle.tsx suppresses a menu on the socket itself.
    if (hit.kind == CanvasHitResult::Kind::Port) return;

    // Node commands target the clicked card (or breakpoint). Opening the menu keeps current graph selection.
    if (hit.kind == CanvasHitResult::Kind::Node) {
        const NodeRecord& hit_node = store.nodes()[hit.node_index];
        if (is_note_schema(hit_node.schema_id)) {
            const NoteNodeScreenLayout note_layout = project_note_layout(geometry.nodes()[hit.node_index], vp);
            if (note_layout.body.contains(mx, my)) {
                show_note_body_context_menu(hit_node.id, screen_pt);
                return;
            }
        }
        if (show_inline_field_context_menu(hit.node_index, mx, my, screen_pt)) return;
        show_node_context_menu(hit_node.id, screen_pt);
        return;
    }

    if (selectable && hit.kind == CanvasHitResult::Kind::Edge) {
        show_edge_context_menu(hit.edge.edge_id, world_x, world_y, screen_pt);
        return;
    }

    if (hit.kind == CanvasHitResult::Kind::None && canvas_control_at(mx, my) == CanvasControlAction::None) {
        open_palette_at(std::make_pair(world_x, world_y));
    }
}

// ---------------------------------------------------------------------------
// Document Lifecycle & Nonblocking File Workflow
// ---------------------------------------------------------------------------

void Win32App::apply_empty_document(bool show_notice) {
    pane_search_.dismiss();
    ++latest_open_request_id_;
    clear_pending_open();
    active_open_.reset();
    pending_save_dest_ = {};
    pending_after_save_ = {};
    latest_save_snapshot_.reset();
    pending_run_ = {};
    last_run_diagnostics_ = {};
    closing_after_saves_ = false;
    close_approved_doc_id_ = 0;
    close_approved_state_token_ = 0;

    // Cancel any active Win32 capture, drag, wire, or marquee before swapping documents so
    // an in-progress gesture from the prior document can never select or mutate the new one.
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/false);
    chrome_.clear_edge_selection();
    chrome_.hovered_edge_id.clear();
    chrome_.hovered_port.reset();
    chrome_.editing_note_node_id.clear();
    chrome_.note_scroll_offsets.clear();
    chrome_.hovered_note_link.reset();
    chrome_.focused_note_link.reset();
    chrome_.scrolling_note_node_id.clear();

    backend_.invalidate_run_correlation();
    (void)preview_host_.on_document_changed();
    clear_vsview_document();
    update_chain_animation_timer();
    clear_frame_seek_document();
    preview_has_ready_image_ = false;
    preview_has_available_preview_ = false;
    (void)clear_provisional_dock_texture();
    (void)clear_provisional_inline_texture();

    ChnDocument doc = make_empty_document();
    Viewport vp = doc.initial_viewport;
    // The legacy canvas uses client coordinates below its toolbar.
    if (!shell_.active()) vp.y += kTopBarHeight;
    canvas_scroll_ = {};
    controller_.load_document(std::move(doc));
    observe_authored_graph_change();
    track_staged_catalog_document();
    controller_.set_viewport(vp);
    sync_automatic_source_previews();
    preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog());
    poll_preview_updates_for_render();
    clear_notices();
    if (show_notice) {
        set_notice("Created new empty chain.", false);
    }
    refresh_io_status();
    update_preview_pane_layout();
    update_window_title();
    sync_authoring_panel_if_visible();
}

void Win32App::apply_example_document() {
    pane_search_.dismiss();
    ++latest_open_request_id_;
    clear_pending_open();
    active_open_.reset();
    pending_save_dest_ = {};
    pending_after_save_ = {};
    latest_save_snapshot_.reset();
    pending_run_ = {};
    last_run_diagnostics_ = {};
    closing_after_saves_ = false;
    close_approved_doc_id_ = 0;
    close_approved_state_token_ = 0;

    // Cancel any active Win32 capture, drag, wire, or marquee before swapping documents so
    // an in-progress gesture from the prior document can never select or mutate the new one.
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/false);
    chrome_.clear_edge_selection();
    chrome_.hovered_edge_id.clear();
    chrome_.hovered_port.reset();
    chrome_.editing_note_node_id.clear();
    chrome_.note_scroll_offsets.clear();
    chrome_.hovered_note_link.reset();
    chrome_.focused_note_link.reset();
    chrome_.scrolling_note_node_id.clear();

    backend_.invalidate_run_correlation();
    (void)preview_host_.on_document_changed();
    clear_vsview_document();
    update_chain_animation_timer();
    clear_frame_seek_document();
    preview_has_ready_image_ = false;
    preview_has_available_preview_ = false;
    (void)clear_provisional_dock_texture();
    (void)clear_provisional_inline_texture();

    ChnDocument doc = build_synthetic_cpu_example();
    canvas_scroll_ = {};
    controller_.load_document(std::move(doc));
    observe_authored_graph_change();
    track_staged_catalog_document();
    sync_automatic_source_previews();
    preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog());
    poll_preview_updates_for_render();
    update_preview_pane_layout();
    controller_.set_viewport(fit_canvas_viewport());
    clear_notices();
    set_notice("Loaded built-in Synthetic CPU Example.", false);
    refresh_io_status();
    update_window_title();
    sync_authoring_panel_if_visible();
}

void Win32App::apply_loaded_document(ChnDocument doc) {
    pane_search_.dismiss();
    auto warnings = normalize_editor_document(doc, editor_catalog(), editor_catalog_source_ == CatalogSource::LiveBackend);
    const Viewport initial_vp = doc.initial_viewport;
    const bool read_only = doc.envelope.read_only;
    const std::string ro_reason = doc.envelope.read_only_reason;
    const std::string display_name = doc.envelope.display_name;

    pending_save_dest_ = {};
    pending_after_save_ = {};
    active_open_.reset();
    latest_save_snapshot_.reset();
    pending_run_ = {};
    last_run_diagnostics_ = {};
    closing_after_saves_ = false;
    close_approved_doc_id_ = 0;
    close_approved_state_token_ = 0;

    // Cancel any active Win32 capture, drag, wire, or marquee before swapping documents so
    // an in-progress gesture from the prior document can never select or mutate the new one.
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/false);
    chrome_.hovered_edge_id.clear();
    chrome_.hovered_port.reset();
    chrome_.editing_note_node_id.clear();
    chrome_.note_scroll_offsets.clear();
    chrome_.hovered_note_link.reset();
    chrome_.focused_note_link.reset();
    chrome_.scrolling_note_node_id.clear();

    backend_.invalidate_run_correlation();
    (void)preview_host_.on_document_changed();
    clear_vsview_document();
    update_chain_animation_timer();
    clear_frame_seek_document();
    preview_has_ready_image_ = false;
    preview_has_available_preview_ = false;
    (void)clear_provisional_dock_texture();
    (void)clear_provisional_inline_texture();

    canvas_scroll_ = {};
    controller_.load_document(std::move(doc));
    observe_authored_graph_change();
    track_staged_catalog_document();
    std::vector<std::string> selected_edges;
    for (const auto& edge : controller_.store().edges()) {
        if (edge.selected) selected_edges.push_back(edge.id);
    }
    chrome_.set_selected_edges(std::move(selected_edges));
    record_edge_selection_checkpoint();
    controller_.set_viewport(initial_vp);
    sync_automatic_source_previews();
    probe_missing_ncnn_companions();
    preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog());
    poll_preview_updates_for_render();
    clear_notices();
    if (read_only) {
        set_notice(ro_reason, false);
    } else {
        set_notice("Opened " + display_name, false);
    }
    refresh_io_status();
    update_preview_pane_layout();
    update_window_title();
    sync_authoring_panel_if_visible();
    enqueue_document_warnings(std::move(warnings));
}

bool Win32App::has_save_for_current_state() {
    if (latest_save_req_id_ == 0
        || std::ranges::find(outstanding_save_req_ids_, latest_save_req_id_) == outstanding_save_req_ids_.end()) return false;
    const auto& store = controller_.store();
    if (latest_save_doc_id_ != store.document_id()) return false;
    const bool current = (latest_save_state_token_ == store.current_state_token()
        && latest_save_display_grid_ == store.display_grid())
        || (latest_save_snapshot_ && store.matches_canonical_snapshot(*latest_save_snapshot_));
    return current && !inline_node_editor_.has_pending_number_edits(*this);
}

void Win32App::begin_document_transition(PendingAfterSave::Kind kind, std::filesystem::path open_path,
                                         std::optional<EditorAlertCloseRequest> confirmed_close) {
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    // Reading a candidate is harmless. Resolve its schemas before offering to save or discard the current chain.
    if (kind == PendingAfterSave::Kind::OpenDialog || kind == PendingAfterSave::Kind::OpenPath) {
        execute_document_transition(kind, open_path, false);
        return;
    }
    if (kind == PendingAfterSave::Kind::NewDocument || kind == PendingAfterSave::Kind::OpenExample) {
        ++latest_open_request_id_;
        clear_pending_open();
        active_open_.reset();
    }
    if (!inline_node_editor_.finish_for_command(*this)) {
        if (kind == PendingAfterSave::Kind::CloseWindow) {
            relaunch_after_close_ = false;
        }
        return;
    }
    cancel_format_chain();

    const auto& store = controller_.store();
    const uint64_t cur_doc_id = store.document_id();
    const uint64_t cur_tok = store.current_state_token();

    // If a save of this exact canonical state is already in flight or awaiting UI acknowledgement,
    // attach the deferred transition to it instead of prompting twice or writing a duplicate copy.
    if (has_save_for_current_state()) {
        defer_document_transition_until_save(kind, latest_save_req_id_, latest_save_doc_id_, latest_save_state_token_);
        return;
    }

    if (!controller_.store().is_dirty()) {
        execute_document_transition(kind, open_path, false);
        return;
    }

    // Match stock confirmations strictly:
    //   - OS window close / relaunch -> native Windows TaskDialogIndirect (main-window.ts)
    //   - In-document New / Open / Open Recent / Open Example / Drop -> centered Chakra alert (GlobalNodeState.tsx)
    UnsavedChangesChoice choice = UnsavedChangesChoice::Cancel;
    if (kind == PendingAfterSave::Kind::CloseWindow) {
        if (confirmed_close && confirmed_close->choice && confirmed_close->document == cur_doc_id
            && confirmed_close->state_token == cur_tok) {
            choice = *confirmed_close->choice;
        } else {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            choice = prompt_unsaved_changes_task_dialog(hwnd_);
        }
    } else {
        choice = prompt_unsaved_changes_for_transition();
    }
    if (choice == UnsavedChangesChoice::Cancel || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        if (kind == PendingAfterSave::Kind::CloseWindow) {
            relaunch_after_close_ = false;
        }
        return;
    }
    if (choice == UnsavedChangesChoice::DontSave) {
        execute_document_transition(kind, open_path, true);
        return;
    }

    // Save: delay replacement/new/close until the asynchronous save actually succeeds.
    if (!controller_.store().envelope().can_edit_and_save()) {
        if (kind == PendingAfterSave::Kind::CloseWindow) {
            relaunch_after_close_ = false;
        }
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be saved." : reason, true);
        return;
    }

    const uint64_t req_id = enqueue_save_current(false);
    if (req_id == 0) {
        if (kind == PendingAfterSave::Kind::CloseWindow) {
            relaunch_after_close_ = false;
        }
        // User canceled Save As dialog or snapshot failed; keep current edits intact.
        return;
    }

    defer_document_transition_until_save(kind, req_id, latest_save_doc_id_, latest_save_state_token_);
}

void Win32App::defer_document_transition_until_save(PendingAfterSave::Kind kind, uint64_t save_request,
                                                     uint64_t document, uint64_t state_token) {
    if (kind == PendingAfterSave::Kind::CloseWindow && single_instance_) {
        single_instance_->set_accepting_handoffs(false);
    }
    if (kind == PendingAfterSave::Kind::CloseWindow && relaunch_after_close_
        && !validate_relaunch_plan_while_live()) {
        return;
    }
    if (pending_after_save_.kind == PendingAfterSave::Kind::OpenPath
        && pending_after_save_.parsed_open.has_value()) {
        requeue_or_clear_active_open_for_close(pending_after_save_.parsed_open->request_id);
    }
    pending_after_save_ = {kind, save_request, document, state_token, {}};
    refresh_io_status();
}

void Win32App::execute_document_transition(
    PendingAfterSave::Kind kind,
    const std::filesystem::path& open_path,
    bool discard_approved
) {
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    switch (kind) {
        case PendingAfterSave::Kind::None:
            break;
        case PendingAfterSave::Kind::NewDocument:
            apply_empty_document(true);
            break;
        case PendingAfterSave::Kind::OpenDialog:
            prompt_and_enqueue_open_dialog();
            break;
        case PendingAfterSave::Kind::OpenPath:
            (void)enqueue_open_path(open_path, false);
            break;
        case PendingAfterSave::Kind::OpenExample:
            apply_example_document();
            break;
        case PendingAfterSave::Kind::CloseWindow:
            finish_or_defer_close(discard_approved);
            break;
    }
}

void Win32App::finish_or_defer_close(bool discard_approved) {
    if (single_instance_) {
        single_instance_->set_accepting_handoffs(false);
    }
    if (relaunch_after_close_ && !validate_relaunch_plan_while_live()) {
        return;
    }
    if (pending_after_save_.kind == PendingAfterSave::Kind::OpenPath) {
        if (pending_after_save_.parsed_open.has_value()) {
            requeue_or_clear_active_open_for_close(pending_after_save_.parsed_open->request_id);
        }
        pending_after_save_ = {};
    }
    // Gate 1: Never cut off unacknowledged async saves; keep editor + Vulkan alive until EVERY
    // enqueued durable save result has been received and acknowledged on the UI thread
    // (if any save fails, close cancels, the error is shown, and the document stays editable).
    if (has_unacknowledged_saves() || file_worker_.has_pending_saves()) {
        closing_after_saves_ = true;
        if (discard_approved) {
            close_approved_doc_id_ = controller_.store().document_id();
            close_approved_state_token_ = controller_.store().current_state_token();
        } else {
            close_approved_doc_id_ = 0;
            close_approved_state_token_ = 0;
        }
        refresh_io_status();
        return;
    }

    // Gate 2: All saves committed; now release Vulkan surface while HWND keeps dispatching messages.
    begin_render_release_for_close();
}

void Win32App::begin_render_release_for_close() {
    if (single_instance_) {
        single_instance_->set_accepting_handoffs(false);
    }
    if (relaunch_after_close_ && !validate_relaunch_plan_while_live()) {
        return;
    }
    closing_for_render_release_ = true;
    stop_maximized_viewer_motion(false);
    update_splash_animation_timer();
    clear_automatic_source_previews();
    pending_run_ = {};
    shell_.set_usage_source(0, false);
    node_docs_.destroy();
    authoring_panel_.destroy();
    if (render_lifecycle_ == RenderLifecycle::NotStarted
        || render_lifecycle_ == RenderLifecycle::SurfaceGone) {
        destroy_window_once();
        return;
    }
    if (render_lifecycle_ != RenderLifecycle::Releasing) {
        render_lifecycle_ = RenderLifecycle::Releasing;
        render_worker_.request_shutdown();
    }
    refresh_io_status();
}

void Win32App::destroy_window_once() {
    if (destroy_window_called_ || !hwnd_) {
        return;
    }
    node_docs_.destroy();
    authoring_panel_.destroy();
    destroy_window_called_ = true;
    ::DestroyWindow(hwnd_);
}

bool Win32App::pump_until_surface_released() {
    if (render_lifecycle_ == RenderLifecycle::NotStarted
        || render_lifecycle_ == RenderLifecycle::SurfaceGone) {
        return true;
    }

    closing_for_render_release_ = true;
    pending_run_ = {};
    shell_.set_usage_source(0, false);
    node_docs_.destroy();
    authoring_panel_.destroy();
    if (render_lifecycle_ != RenderLifecycle::Releasing) {
        render_lifecycle_ = RenderLifecycle::Releasing;
        render_worker_.request_shutdown();
    }

    // Keep HWND alive and dispatching Win32 messages (including cross-thread SendMessage from
    // Vulkan WSI during surface/swapchain teardown) until the render owner thread confirms the
    // surface is destroyed, or the time limit passes with the render thread stuck in teardown.
    const auto deadline = std::chrono::steady_clock::now() + kSurfaceReleaseTimeout;
    while (!render_worker_.is_surface_released()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            drain_render_events();
            return false;
        }
        MSG m{};
        if (::PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) {
            if (m.message == WM_QUIT) {
                if (!fatal_exit_pending_ && !startup_failure_exit_pending_) {
                    exit_code_ = static_cast<int>(m.wParam);
                }
                continue;
            }
            ::TranslateMessage(&m);
            ::DispatchMessageW(&m);
        } else {
            drain_render_events();
            if (render_worker_.is_surface_released()) {
                break;
            }
            ::MsgWaitForMultipleObjects(0, nullptr, FALSE, 16, QS_ALLINPUT);
        }
    }

    drain_render_events();
    render_lifecycle_ = RenderLifecycle::SurfaceGone;
    return true;
}

void Win32App::prompt_and_enqueue_open_dialog() {
    OpenDialogRequest req;
    req.title = L"Open Chain File";
    if (const auto recent_dir = recent_files_.most_recent_directory(); recent_dir.has_value()) {
        req.default_path = *recent_dir;
    }
    // Matches src/main/gui/menu.ts: File > Open passes only the single Chain (.chn) filter.
    req.filters = {{L"Chain", {L"chn"}}};

    OpenDialogResult picked;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        picked = show_open_dialog_native(hwnd_, req, &open_dialog_session_);
    }
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    if (!picked.error.empty()) {
        set_notice(std::move(picked.error), true);
        return;
    }
    if (!picked.path.empty()) (void)enqueue_open_path(picked.path, false);
}

bool Win32App::enqueue_open_path(
    const std::filesystem::path& path,
    bool is_startup_open,
    bool from_second_instance,
    bool needs_unsaved_choice
) {
    const uint64_t origin_doc = controller_.store().document_id();
    const uint64_t origin_tok = controller_.store().current_state_token();
    const uint64_t req_id = file_worker_.enqueue_open(path, origin_doc, origin_tok, is_startup_open);
    if (req_id == 0) {
        set_notice("Could not schedule file open (application is shutting down).", true);
        return false;
    }
    clear_pending_open();
    latest_open_request_id_ = req_id;
    in_flight_open_req_id_ = req_id;
    active_open_ = ActiveOpenRequest{req_id, path, from_second_instance, needs_unsaved_choice};
    pending_run_ = {};
    chrome_.io_status = "Opening " + path_to_utf8(path.filename()) + "...";
    return true;
}

std::optional<std::filesystem::path> Win32App::prompt_save_as_path(bool for_export_sharing) {
    std::filesystem::path initial_path;
    if (!for_export_sharing) {
        const auto& env = controller_.store().envelope();
        if (pending_save_dest_.doc_id == controller_.store().document_id() && !pending_save_dest_.path.empty()) {
            initial_path = pending_save_dest_.path;
        } else if (!env.source_path.empty()) {
            initial_path = utf8_to_path(env.source_path);
        } else {
            // As src/renderer/contexts/GlobalNodeState.tsx and main-window.ts: the newest recent file's folder,
            // else Documents; the suggested name is this program's own.
            const auto recent_dir = recent_files_.most_recent_directory();
            const std::filesystem::path folder = recent_dir.has_value() ? *recent_dir : known_documents_folder();
            initial_path = folder / (env.is_synthetic_example ? L"synthetic_cpu_example.chn" : L"chain.chn");
        }
    }
    // One pick: the chosen path, or none when the dialog was cancelled or failed.
    const auto pick = [&]() -> std::filesystem::path {
        if (!for_export_sharing) {
            SaveDialogResult picked;
            {
                ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
                picked = show_chain_save_dialog_native(hwnd_, initial_path);
            }
            if (!picked.error.empty()) set_notice(picked.error, true);
            return std::move(picked.path);
        }
        wchar_t file_buf[4096]{};
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = hwnd_;
        ofn.lpstrTitle = L"Export Chain for Sharing";
        ofn.lpstrFilter = L"chaiNNer Chains (*.chn)\0*.chn\0All Files (*.*)\0*.*\0";
        ofn.lpstrFile = file_buf;
        ofn.nMaxFile = static_cast<DWORD>(sizeof(file_buf) / sizeof(file_buf[0]));
        ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
        ofn.lpstrDefExt = L"chn";
        // GlobalNodeState.tsx exports with no default path, so main-window.ts starts in Documents.
        const std::wstring documents = known_documents_folder().native();
        if (!documents.empty()) ofn.lpstrInitialDir = documents.c_str();
        BOOL picked = FALSE;
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            picked = ::GetSaveFileNameW(&ofn);
        }
        return picked ? std::filesystem::path(file_buf) : std::filesystem::path{};
    };

    for (;;) {
        std::filesystem::path picked = pick();
        if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return std::nullopt;
        if (picked.empty()) return std::nullopt;
        if (!save_refused_in_install_folder(picked, startup_opts_.backend.exe_dir)) return picked;
        // As src/main/gui/main-window.ts (Save, Save As and Export for Sharing): refused, in the old app's
        // English, and the dialog again.
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            ::MessageBoxW(hwnd_,
                L"Cannot save chain files in chaiNNer's install directory. Please choose a different location.",
                L"Cannot save in install directory", MB_OK | MB_ICONERROR);
        }
        if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return std::nullopt;
    }
}

std::optional<std::filesystem::path> Win32App::prompt_export_viewport_png_path() {
    wchar_t file_buf[4096]{};
    const std::wstring default_name =
        make_default_viewport_export_filename(controller_.store().envelope().source_path);
    if (default_name.size() < 4095u) {
        std::copy(default_name.begin(), default_name.end(), file_buf);
    }

    std::wstring initial_dir;
    if (!controller_.store().envelope().source_path.empty()) {
        const std::filesystem::path parent = utf8_to_path(controller_.store().envelope().source_path).parent_path();
        if (!parent.empty()) {
            initial_dir = parent.native();
        }
    } else if (const auto recent_dir = recent_files_.most_recent_directory(); recent_dir.has_value()) {
        initial_dir = recent_dir->native();
    }

    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = hwnd_;
    ofn.lpstrTitle = L"Export Viewport as PNG";
    ofn.lpstrFilter = L"PNG Image (*.png)\0*.png\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(sizeof(file_buf) / sizeof(file_buf[0]));
    if (!initial_dir.empty()) {
        ofn.lpstrInitialDir = initial_dir.c_str();
    }
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
    ofn.lpstrDefExt = L"png";

    BOOL picked = FALSE;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        picked = ::GetSaveFileNameW(&ofn);
    }
    if (!picked || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return std::nullopt;
    }
    return std::filesystem::path(file_buf);
}

uint64_t Win32App::enqueue_save_current(bool force_save_as, const EditorAlertCloseRequest* confirmed_close) {
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return 0;
    }
    const auto close_approval_is_current = [&](uint64_t document, uint64_t state_token) {
        const auto& store = controller_.store();
        if (store.document_id() == document && store.current_state_token() == state_token) return true;
        set_notice("The chain changed while closing. Close again to review the latest edits.", true);
        return false;
    };
    // Validate the user's approval before applying the drafts that belong in the save snapshot.
    if (confirmed_close && !close_approval_is_current(confirmed_close->document, confirmed_close->state_token)) return 0;
    if (!inline_node_editor_.finish_for_snapshot(*this)) return 0;
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    const auto& env = controller_.store().envelope();
    if (!env.can_edit_and_save()) {
        set_notice(env.read_only_reason.empty() ? "This chain is view-only and cannot be saved." : env.read_only_reason, true);
        return 0;
    }

    const uint64_t cur_doc_id = controller_.store().document_id();
    if (confirmed_close && cur_doc_id != confirmed_close->document) return 0;
    const uint64_t flushed_token = controller_.store().current_state_token();
    const bool has_pending_dest =
        (pending_save_dest_.doc_id == cur_doc_id && !pending_save_dest_.path.empty());

    std::filesystem::path target;
    bool update_path = false;
    bool tracks_pending_dest = false;
    if (force_save_as || (!has_pending_dest && env.source_path.empty())) {
        const auto picked = prompt_save_as_path();
        if (!picked.has_value() || (confirmed_close && !close_approval_is_current(cur_doc_id, flushed_token))) {
            return 0;
        }
        target = *picked;
        update_path = true;
        tracks_pending_dest = true;
    } else if (has_pending_dest) {
        // Explicit pending user-selected Save As destination: normal Ctrl+S follows intended B
        // rather than silently writing back to prior source A while B is still in flight.
        target = pending_save_dest_.path;
        update_path = true;
        tracks_pending_dest = true;
    } else {
        target = utf8_to_path(env.source_path);
        update_path = false;
        tracks_pending_dest = false;
    }

    // Re-check document & read-only state after any modal Save As dialog.
    const SaveSelectionState selection{chrome_.selected_edge_ids()};
    ChnSnapshotCaptureResult cap = capture_chn_save_snapshot(
        controller_.store(),
        controller_.viewport(),
        &selection
    );
    if (!cap.ok) {
        set_notice(cap.error, true);
        return 0;
    }

    const uint64_t doc_id = controller_.store().document_id();
    const uint64_t state_token = controller_.store().current_state_token();
    std::shared_ptr<const CanonicalChainSnapshot> canonical_snap =
        controller_.store().capture_canonical_snapshot();
    const uint64_t req_id = file_worker_.enqueue_save(
        target,
        doc_id,
        state_token,
        update_path,
        std::move(cap.snapshot),
        canonical_snap
    );
    if (req_id == 0) {
        set_notice("Could not schedule save (application is shutting down).", true);
        return 0;
    }

    if (tracks_pending_dest) {
        pending_save_dest_.doc_id = doc_id;
        pending_save_dest_.request_id = req_id;
        pending_save_dest_.path = target;
    }

    latest_save_req_id_ = req_id;
    latest_save_doc_id_ = doc_id;
    latest_save_state_token_ = state_token;
    latest_save_display_grid_ = controller_.store().display_grid();
    latest_save_snapshot_ = std::move(canonical_snap);
    outstanding_save_req_ids_.push_back(req_id);
    chrome_.io_status = "Saving " + path_to_utf8(target.filename()) + "...";
    return req_id;
}

void Win32App::drain_live_settings_and_cache_results() {
    auto batch = file_worker_.take_completed();
    for (auto& res : batch) {
        if (res.kind == FileWorkResult::Kind::LoadIsolatedSettings) {
            const bool mutated_before_load = settings_mutated_since_load_enqueue_;
            handle_isolated_settings_result(res);
            if (!mutated_before_load && res.ok) {
                if (settings_dialog_.is_open()) {
                    settings_dialog_.notify_settings_loaded(settings_, resolved_theme_);
                    submit_frame_if_changed(true);
                } else if (dependency_dialog_.is_open()) {
                    dependency_dialog_.notify_theme_updated(resolved_theme_);
                    submit_frame_if_changed(true);
                } else if (filter_library_dialog_.is_open()) {
                    filter_library_dialog_.notify_theme_updated(resolved_theme_);
                    submit_frame_if_changed(true);
                }
            }
        } else if (res.kind == FileWorkResult::Kind::SaveIsolatedSettings) {
            handle_settings_save_result(res);
        } else if (res.kind == FileWorkResult::Kind::ManageCacheDir) {
            handle_cache_dir_result(res);
        } else if (res.kind == FileWorkResult::Kind::LoadLocale) {
            handle_locale_load_result(res);
        } else {
            deferred_file_results_.push_back(std::move(res));
            pending_file_drain_ = true;
        }
    }
}

void Win32App::drain_file_work_results(bool only_save_results) {
    pending_file_drain_ = false;
    std::vector<FileWorkResult> results = std::move(deferred_file_results_);
    deferred_file_results_.clear();
    {
        auto fresh = file_worker_.take_completed();
        results.insert(
            results.end(),
            std::make_move_iterator(fresh.begin()),
            std::make_move_iterator(fresh.end())
        );
    }

    bool any_save_failed_in_batch = false;
    bool any_open_failed_in_batch = false;
    std::optional<PendingAfterSave> completed_transition;
    std::string completed_transition_fname;

    for (auto& res : results) {
        if (only_save_results && res.kind != FileWorkResult::Kind::Save) {
            deferred_file_results_.push_back(std::move(res));
            pending_file_drain_ = true;
            continue;
        }
        if (res.kind == FileWorkResult::Kind::LoadOfflineCatalog) {
            handle_offline_catalog_result(res);
        } else if (res.kind == FileWorkResult::Kind::LoadIsolatedSettings) {
            handle_isolated_settings_result(res);
        } else if (res.kind == FileWorkResult::Kind::SaveIsolatedSettings) {
            handle_settings_save_result(res);
        } else if (res.kind == FileWorkResult::Kind::ManageCacheDir) {
            handle_cache_dir_result(res);
        } else if (res.kind == FileWorkResult::Kind::LoadLocale) {
            handle_locale_load_result(res);
        } else if (res.kind == FileWorkResult::Kind::SaveViewportPng) {
            handle_viewport_png_save_result(res);
        } else if (res.kind == FileWorkResult::Kind::EncodeViewportClipboard) {
            handle_viewport_clipboard_encode_result(res);
        } else if (res.kind == FileWorkResult::Kind::PasteClipboardImage) {
            handle_clipboard_image_paste_result(res);
        } else if (res.kind == FileWorkResult::Kind::ProbePath) {
            handle_ncnn_companion_probe(res);
        } else if (res.kind == FileWorkResult::Kind::Open) {
            if (!res.ok && res.request_id == latest_open_request_id_) {
                any_open_failed_in_batch = true;
            }
            handle_open_result(res);
        } else if (res.kind == FileWorkResult::Kind::Save) {
            handle_save_result(
                res,
                any_save_failed_in_batch,
                completed_transition,
                completed_transition_fname
            );
        }
    }

    // Decide deferred transitions and close ONLY AFTER processing every result in this batch so
    // an earlier success can never close or replace the document before a subsequent failed Save As
    // result in the same batch is inspected.
    if (!any_save_failed_in_batch && !startup_failure_exit_pending_
        && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
        if (completed_transition.has_value()) {
            PendingAfterSave& pending = *completed_transition;
            if (inline_node_editor_.finish_for_command(*this)) {
                if (controller_.store().document_id() == pending.expected_doc_id
                    && !controller_.store().is_dirty() && !inline_node_editor_.has_pending_number_edits(*this)) {
                    if (pending.parsed_open) {
                        handle_open_result(*pending.parsed_open);
                    } else if (pending.kind == PendingAfterSave::Kind::CloseWindow && editor_alert_hwnd_) {
                        // The save has been acknowledged. Close outside the editor alert's message loop.
                        close_after_editor_alert_ = EditorAlertCloseRequest{pending.expected_doc_id,
                            controller_.store().current_state_token(), {}};
                        cancel_chakra_alert(editor_alert_hwnd_);
                    } else {
                        execute_document_transition(pending.kind, {}, false);
                    }
                } else {
                    if (pending.kind == PendingAfterSave::Kind::CloseWindow) {
                        relaunch_after_close_ = false;
                        if (single_instance_ && !closing_after_saves_ && !closing_for_render_release_
                            && !destroy_window_called_ && !fatal_exit_pending_) {
                            single_instance_->set_accepting_handoffs(true);
                        }
                    }
                    if (pending.parsed_open
                        && controller_.store().document_id() == pending.expected_doc_id
                        && active_open_.has_value()
                        && active_open_->from_second_instance
                        && active_open_->request_id == pending.parsed_open->request_id
                        && pending.parsed_open->request_id == latest_open_request_id_) {
                        // Newer edits arrived while saving for an accepted forwarded launch; re-run
                        // handle_open_result so the user gets a genuine choice rather than losing it.
                        handle_open_result(*pending.parsed_open);
                    } else {
                        if (pending.parsed_open) {
                            clear_active_open_if_matching(pending.parsed_open->request_id);
                        }
                        if (controller_.store().document_id() == pending.expected_doc_id) {
                            set_notice(
                                "Saved " + completed_transition_fname + ", but newer edits remain unsaved; repeat action to continue.",
                                false
                            );
                        }
                    }
                }
            } else {
                if (pending.kind == PendingAfterSave::Kind::CloseWindow) {
                    relaunch_after_close_ = false;
                    if (single_instance_ && !closing_after_saves_ && !closing_for_render_release_
                        && !destroy_window_called_ && !fatal_exit_pending_) {
                        single_instance_->set_accepting_handoffs(true);
                    }
                }
                if (pending.parsed_open) {
                    clear_active_open_if_matching(pending.parsed_open->request_id);
                }
            }
        } else if (closing_after_saves_ && !has_unacknowledged_saves() && !file_worker_.has_pending_saves()) {
            const bool can_close = inline_node_editor_.finish_for_command(*this);
            closing_after_saves_ = false;
            const bool approved_discard = (close_approved_doc_id_ != 0)
                && (controller_.store().document_id() == close_approved_doc_id_)
                && (controller_.store().current_state_token() == close_approved_state_token_);
            close_approved_doc_id_ = 0;
            close_approved_state_token_ = 0;
            if (can_close && (!controller_.store().is_dirty() || approved_discard)) {
                begin_render_release_for_close();
            } else {
                relaunch_after_close_ = false;
                if (single_instance_ && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
                    single_instance_->set_accepting_handoffs(true);
                }
            }
        }
    }

    // If a fatal Vulkan error was waiting for already-accepted async saves to finish before
    // showing diagnostics and destroying the window, finalize once all saves are acknowledged.
    if (pending_fatal_finalize_
        && !is_any_modal_open()
        && !has_unacknowledged_saves()
        && !file_worker_.has_pending_saves()
        && render_lifecycle_ == RenderLifecycle::SurfaceGone
        && !fatal_dialog_handled_
        && !exiting_message_loop_) {
        pending_fatal_finalize_ = false;
        handle_fatal_render_after_surface_gone();
    }

    if (startup_failure_exit_pending_
        && !closing_for_render_release_
        && !destroy_window_called_
        && !fatal_exit_pending_
        && !is_any_modal_open()
        && !has_unacknowledged_saves()
        && !file_worker_.has_pending_saves()
        && !file_worker_.has_pending_settings_saves()) {
        begin_render_release_for_close();
    }

    if (any_save_failed_in_batch || any_open_failed_in_batch) {
        pending_run_ = {};
    } else if (!only_save_results && pending_run_.active && !startup_failure_exit_pending_
               && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
        check_pending_run();
    }

    refresh_io_status();
}

void Win32App::show_node_list_failure(std::string_view error, bool fetch_failed) {
    if (!hwnd_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    write_app_log("Node list could not be read: " + std::string(error));
    const NodeListFailureText text = node_list_failure_text(translator_, error, fetch_failed);
    bool exit = false;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        exit = prompt_critical_error_exit(hwnd_, utf8_to_wide(text.title), utf8_to_wide(text.message),
            utf8_to_wide(translator_.translate("alert.button.openLogsFolder", "Open Logs Folder")),
            utf8_to_wide(translator_.translate("alert.button.exitApplication", "Exit Application")),
            [this] { action_help_open_logs_folder(); });
    }
    if (exit && hwnd_ && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
        ::PostMessageW(hwnd_, WM_CLOSE, 0, 0);
    }
}

void Win32App::handle_offline_catalog_result(FileWorkResult& res) {
    offline_catalog_load_pending_ = false;
    offline_catalog_path_ = res.path;

    if (!res.ok || res.offline_catalog.empty()) {
        const bool had_offline = (offline_catalog_ != nullptr && !offline_catalog_->empty());
        offline_catalog_.reset();
        offline_catalog_ready_ = false;
        offline_catalog_complete_ = false;
        offline_catalog_node_count_ = 0;
        offline_staged_edit_only_count_ = 0;
        if (res.catalog_missing) {
            offline_catalog_state_ = OfflineCatalogState::Missing;
            offline_catalog_error_.clear();
            run_semantics_state_ = RunSemanticsStatus::Missing;
            run_semantics_error_.clear();
        } else {
            offline_catalog_state_ = OfflineCatalogState::Invalid;
            offline_catalog_error_ = !res.error.empty()
                ? res.error
                : "Offline node catalog could not be loaded.";
            run_semantics_state_ = RunSemanticsStatus::Invalid;
            run_semantics_error_ = offline_catalog_error_;
        }
        if (had_offline) {
            rebuild_editor_catalog();
        }
        // Missing release manifest is non-fatal (files still open with fallback labels/colors);
        // disclose a corrupt/unreadable manifest gracefully without blocking editing.
        if (!res.catalog_missing && !offline_catalog_error_.empty()) {
            show_node_list_failure(offline_catalog_error_, false);
        }
        sync_startup_splash_state();
        return;
    }

    offline_catalog_ = std::make_shared<const SchemaCatalog>(std::move(res.offline_catalog));
    offline_catalog_ready_ = true;
    offline_catalog_complete_ = res.complete_editor_catalog;
    offline_catalog_node_count_ = offline_catalog_->node_count();
    offline_staged_edit_only_count_ = offline_catalog_->edit_only_node_count();
    offline_catalog_state_ = OfflineCatalogState::Ready;
    offline_catalog_error_.clear();
    run_semantics_state_ = res.run_semantics_status;
    run_semantics_error_ = std::move(res.run_semantics_error);

    if (run_semantics_state_ == RunSemanticsStatus::Invalid && !run_semantics_error_.empty()) {
        set_notice(run_semantics_error_, true);
    }

    // Compose with any already-loaded live catalog so live schemas remain authoritative while
    // offline-only schemas remain available for editing (and survive backend reset).
    rebuild_editor_catalog();
    if (editor_catalog_source_ == CatalogSource::OfflineManifest) track_staged_catalog_document();
    sync_startup_splash_state();
}

void Win32App::handle_isolated_settings_result(FileWorkResult& res) {
    isolated_settings_load_pending_ = false;

    if (!res.ok) {
        startup_template_applied_ = true;
        isolated_settings_loaded_ = false;
        isolated_settings_error_ = !res.error.empty()
            ? res.error
            : ("Isolated settings file could not be loaded: " + path_to_utf8(res.path));
        pending_run_ = {};
        write_app_log("Settings could not be loaded: " + isolated_settings_error_);
        // Disclose invalid isolated config gracefully without making the editor unusable.
        set_notice(isolated_settings_error_, true);
        return;
    }

    isolated_settings_loaded_ = !res.settings_missing;
    isolated_settings_error_.clear();
    if (!res.settings_set_aside_path.empty()) {
        write_app_log("Settings could not be loaded: " + res.settings_set_aside_reason + " The file was moved to '"
            + path_to_utf8(res.settings_set_aside_path) + "' and the default settings are used.");
    }

    if (settings_mutated_since_load_enqueue_) {
        // User already modified settings before this older async disk load returned; keep live edits authoritative.
        startup_template_applied_ = true;
        notify_advanced_flags_hook_if_changed();
        schedule_settings_save();
        return;
    }

    bool should_persist =
        (res.settings_migrated && !res.settings_missing) || res.settings_restored_legacy_favorites;
    if (track_main_window_size_) {
        // Reload adopts the other settings and leaves the live window's restore size alone.
        res.settings.last_window_size = settings_.last_window_size;
    }
    const auto* saved_zoom = get_settings_storage_value(res.settings, kEditorZoomStorageKey);
    if (!editor_zoom_initialized_) {
        editor_zoom_initialized_ = true;
        if (saved_zoom && saved_zoom->is_number()) {
            set_editor_zoom_level(saved_zoom->as_number(), false);
        }
    } else if (saved_zoom ? !saved_zoom->is_number() || saved_zoom->as_number() != editor_zoom_level_
                          : editor_zoom_level_ != 0.0) {
        // A menu action can arrive while the settings worker is loading. Reload
        // also keeps the current page zoom even if the disk save is pending.
        ::cn::app::set_settings_storage_value(res.settings, kEditorZoomStorageKey, JsonValue(editor_zoom_level_));
        should_persist = true;
    }
    if (const auto* local = get_settings_storage_value(settings_, kSelectorCollapsedStorageKey)) {
        const auto* stored = get_settings_storage_value(res.settings, kSelectorCollapsedStorageKey);
        if (!stored || *local != *stored) {
            ::cn::app::set_settings_storage_value(res.settings, kSelectorCollapsedStorageKey, *local);
            should_persist = true;
        }
    }
    if (const auto* local = get_settings_storage_value(settings_, "lastDirectories"); local && local->is_object()) {
        const auto* stored = get_settings_storage_value(res.settings, "lastDirectories");
        JsonValue merged = stored && stored->is_object() ? *stored : JsonValue::make_object();
        for (const auto& [key, directory] : local->as_object()) merged.set(key, directory);
        if (!stored || merged != *stored) {
            ::cn::app::set_settings_storage_value(res.settings, "lastDirectories", std::move(merged));
            should_persist = true;
        }
    }
    apply_settings(std::move(res.settings), should_persist);
    schedule_automatic_source_previews();

    // Honor Environment -> Startup Template ONLY on the first cold-launch settings load
    // (never on View > Reload, matching src/main/gui/main-window.ts get-auto-open), when no
    // explicit CLI document/mode was requested and the user has not edited or opened another file.
    const bool first_settings_load = !startup_template_applied_;
    startup_template_applied_ = true;
    if (first_settings_load
        && !res.settings_missing
        && !settings_.startup_template.empty()
        && !startup_opts_.initial_file.has_value()
        && startup_opts_.additional_open_files.empty()
        && !startup_opts_.open_empty
        && !startup_opts_.open_example
        && controller_.store().document_id() == initial_empty_doc_id_
        && latest_open_request_id_ == initial_empty_open_req_id_
        && pending_second_instance_opens_.empty()
        && controller_.store().nodes().empty()
        && !controller_.store().is_dirty()) {
        (void)enqueue_open_path(utf8_to_path(settings_.startup_template), true);
    }
}

void Win32App::handle_settings_save_result(FileWorkResult& res) {
    // The load failure is already on screen; a refused automatic save leaves the file as it is.
    if (res.settings_refused_damaged) {
        write_app_log(res.error);
        return;
    }
    if (!res.ok) {
        const std::string err = !res.error.empty()
            ? res.error
            : ("Failed saving settings to " + path_to_utf8(res.path));
        if (settings_dialog_.is_open()) {
            settings_dialog_.notify_status_message("Save failed: " + err);
        } else {
            set_notice(err, true);
        }
        return;
    }
    isolated_settings_loaded_ = true;
    isolated_settings_error_.clear();
}

void Win32App::handle_cache_dir_result(FileWorkResult& res) {
    std::string directory_key;
    if (!res.cache_clear_contents) {
        const auto pending = pending_cache_enables_.find({res.cache_package_id, res.cache_setting_key});
        if (pending == pending_cache_enables_.end() || pending->second.request_id != res.request_id) return;
        directory_key = std::move(pending->second.directory_key);
        pending_cache_enables_.erase(pending);
    }
    if (!res.ok) {
        const std::string err = !res.error.empty()
            ? res.error
            : ("Cache operation failed for " + path_to_utf8(res.path));
        if (settings_dialog_.is_open()) {
            settings_dialog_.notify_status_message(err);
        } else {
            set_notice(err, true);
        }
        return;
    }
    if (res.cache_clear_contents) {
        if (settings_dialog_.is_open()) {
            settings_dialog_.notify_status_message("Cache cleared.");
        } else {
            set_notice("Cleared package cache.", false);
        }
        return;
    }

    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    const auto packages = backend_.live_packages();
    if (!packages) return;
    const auto package = std::ranges::find(*packages, res.cache_package_id, &PackageSettingsGroup::id);
    if (package == packages->end() || package->disabled) return;
    const auto setting = std::ranges::find(package->settings, res.cache_setting_key, &PackageSettingSchema::key);
    if (setting == package->settings.end() || setting->disabled
        || setting->type != PackageSettingType::Cache || setting->cache_directory != directory_key) return;

    ChainnerSettings next = settings_;
    set_settings_package_value(next, res.cache_package_id, res.cache_setting_key, JsonValue(path_to_utf8(res.path)));
    apply_settings(std::move(next), /*schedule_save=*/true);
    settings_dialog_.notify_package_cache_enabled(settings_.package_settings, res.cache_package_id, res.cache_setting_key);
}

void Win32App::sync_localized_canvas_labels() {
    node_footer_input_.invalidate_time_tip(*this);
    const auto translate = [&](std::string& value, std::string_view key, std::string_view fallback) {
        auto label = translator_.translate(key, fallback);
        if (label == value) return;
        value = std::move(label);
        force_present_ = true;
    };
    translate(chrome_.model_data_unavailable, "outputs.model.modelNotAvailable", "Model data not available.");
    translate(chrome_.image_unavailable, "outputs.largeImage.imageNotAvailable", "Image not available.");
    node_docs_.set_image_unavailable_caption(chrome_.image_unavailable);
    translate(chrome_.image_outdated, "node.outdated", "Outdated");
    translate(chrome_.optional_input_label, "typeTags.optional", "optional");
    translate(chrome_.file_input_placeholder, "inputs.file.clickToSelectFile", "Click to select a file...");
    translate(chrome_.directory_input_placeholder, "inputs.directory.clickToSelect", "Click to select...");
    translate(preview_backdrop_labels_[0], "outputs.largeImage.backgroundTheme", "Background: theme colour");
    translate(preview_backdrop_labels_[1], "outputs.largeImage.backgroundWhite", "Background: white");
    translate(preview_backdrop_labels_[2], "outputs.largeImage.backgroundBlack", "Background: black");
    translate(preview_maximize_label_, "outputs.largeImage.maximize", "Maximize");
    translate(preview_swap_label_, "outputs.largeImage.swap", "Swap A and B");
    translate(viewer_real_size_label_, "outputs.largeImage.realSize", "Real size");
    translate(viewer_fit_label_, "outputs.largeImage.fit", "Fit to the window (double click)");
    translate(viewer_fullscreen_label_, "outputs.largeImage.fullscreen", "Full screen (F)");
    translate(viewer_close_label_, "outputs.largeImage.close", "Close (Esc)");
    translate(chrome_.node_progress_eta, "node.eta", "ETA:");
    translate(chrome_.node_progress_paused, "node.paused", "Paused");
    translate(chrome_.node_progress_finished, "node.finished", "Finished");
    const std::string active_language = translator_.language();
    if (chrome_.ui_language != active_language) {
        chrome_.ui_language = active_language;
        force_present_ = true;
    }
    SeekBarLabels seek_labels{};
    seek_labels.set_start = translator_.translate("inputs.videoSeek.in", "Set start");
    seek_labels.set_end = translator_.translate("inputs.videoSeek.out", "Set end");
    seek_labels.run_this_frame = translator_.translate("inputs.videoSeek.runThisFrame", "Run this frame");
    seek_labels.waiting_for_video = translator_.translate("inputs.videoSeek.waitingForVideo",
        "The seek bar works once the node has read the video.");
    seek_labels.waiting_for_videos = translator_.translate("inputs.videoSeek.waitingForVideos",
        "The seek bar works once the nodes before this one have read their videos.");
    seek_labels.loop_runs_all_items = translator_.translate("inputs.videoSeek.loopRunsAllItems",
        "Run this frame is off here: a loop source without a seek bar (such as Load Images) also feeds this viewer.");
    if (chrome_.set_seek_labels(std::move(seek_labels))) force_present_ = true;
    if (menu_handles_.bar) {
        relabel_stock_menu_bar(menu_handles_, translator_);
        rebuild_open_recent_submenu(menu_handles_.open_recent_menu, recent_files_, stock_renderer_menu_enabled(), translator_);
        shell_.reload_menu_labels(menu_handles_.bar);
        if (!shell_.active() && hwnd_ && ::GetMenu(hwnd_) == menu_handles_.bar) ::DrawMenuBar(hwnd_);
    }
}

void Win32App::handle_locale_load_result(FileWorkResult& res) {
    if (res.locale_english_bundle) {
        translator_.set_english_fallback(res.locale_english_bundle);
        node_footer_input_.invalidate_time_tip(*this);
    }
    if (latest_locale_request_id_ != 0 && res.request_id < latest_locale_request_id_) {
        return;
    }
    if (res.request_id == latest_locale_request_id_) {
        pending_locale_language_.clear();
    }

    const std::string desired = normalize_language_code(settings_.language);
    if (res.locale_language != desired) {
        if (desired == "en" && res.locale_english_bundle) {
            sync_localized_canvas_labels();
            shell_.set_translator(translator_);
            pane_search_.set_translator(translator_);
            if (settings_dialog_.is_open()) {
                settings_dialog_.notify_translator_updated(translator_);
            }
            if (dependency_dialog_.is_open()) {
                dependency_dialog_.notify_translator_updated(translator_);
            }
            if (filter_library_dialog_.is_open()) {
                filter_library_dialog_.notify_translator_updated(translator_);
            }
        }
        if (desired == "en") {
            initial_locale_ready_ = true;
            sync_startup_splash_state();
        }
        return;
    }

    if (res.ok && res.locale_bundle) {
        translator_.set_active_language(desired, res.locale_bundle);
    } else {
        // Recover cleanly to stock English fallback if selected locale JSON is missing or invalid.
        translator_.set_active_language(desired, nullptr);
    }

    initial_locale_ready_ = true;
    sync_localized_canvas_labels();
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    shell_.set_translator(translator_);
    pane_search_.set_translator(translator_);
    if (settings_dialog_.is_open()) {
        settings_dialog_.notify_translator_updated(translator_);
    }
    if (dependency_dialog_.is_open()) {
        dependency_dialog_.notify_translator_updated(translator_);
    }
    if (filter_library_dialog_.is_open()) {
        filter_library_dialog_.notify_translator_updated(translator_);
    }
    sync_startup_splash_state();
}

const JsonValue* Win32App::settings_storage_value(std::string_view key) const noexcept {
    return get_settings_storage_value(settings_, key);
}

void Win32App::set_settings_storage_value(std::string key, JsonValue value) {
    if (key.empty()) {
        return;
    }
    const JsonValue* prev = get_settings_storage_value(settings_, key);
    if (prev && *prev == value) {
        return;
    }
    const bool recent_changed = key == "recent";
    ::cn::app::set_settings_storage_value(settings_, std::move(key), std::move(value));
    settings_mutated_since_load_enqueue_ = true;
    if (recent_changed) {
        recent_files_.sync_from_settings(get_settings_recent_files(settings_));
        refresh_open_recent_menu();
    }
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    schedule_settings_save();
}

void Win32App::update_settings_storage_value(
    std::string key,
    const std::function<JsonValue(const JsonValue*)>& mutator
) {
    if (key.empty() || !mutator) {
        return;
    }
    const JsonValue* prev = get_settings_storage_value(settings_, key);
    JsonValue next = mutator(prev);
    if (prev && *prev == next) {
        return;
    }
    const bool recent_changed = key == "recent";
    ::cn::app::set_settings_storage_value(settings_, std::move(key), std::move(next));
    settings_mutated_since_load_enqueue_ = true;
    if (recent_changed) {
        recent_files_.sync_from_settings(get_settings_recent_files(settings_));
        refresh_open_recent_menu();
    }
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    schedule_settings_save();
}

std::vector<std::string> Win32App::recent_files() const {
    return get_settings_recent_files(settings_);
}

void Win32App::push_recent_file(std::string_view path) {
    if (!push_settings_recent_file(settings_, path, kMaxRecentFiles)) {
        return;
    }
    settings_mutated_since_load_enqueue_ = true;
    recent_files_.sync_from_settings(get_settings_recent_files(settings_));
    refresh_open_recent_menu();
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    schedule_settings_save();
}

void Win32App::remove_recent_file(std::string_view path) {
    if (!remove_settings_recent_file(settings_, path)) {
        return;
    }
    settings_mutated_since_load_enqueue_ = true;
    recent_files_.sync_from_settings(get_settings_recent_files(settings_));
    refresh_open_recent_menu();
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    schedule_settings_save();
}

void Win32App::clear_recent_files() {
    if (!clear_settings_recent_files(settings_)) {
        return;
    }
    settings_mutated_since_load_enqueue_ = true;
    recent_files_.sync_from_settings(get_settings_recent_files(settings_));
    refresh_open_recent_menu();
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    schedule_settings_save();
}

AdvancedRestartStatus Win32App::advanced_restart_status() const noexcept {
    return compute_advanced_restart_status(
        startup_advanced_flags_,
        settings_,
        startup_advanced_flags_captured_
    );
}

void Win32App::set_advanced_flags_hook(AdvancedFlagsHook hook) {
    advanced_flags_hook_ = std::move(hook);
    has_notified_advanced_status_ = false;
    notify_advanced_flags_hook_if_changed();
}

void Win32App::notify_advanced_flags_hook_if_changed() {
    if (!advanced_flags_hook_) {
        return;
    }
    const AdvancedRestartStatus status = advanced_restart_status();
    if (!has_notified_advanced_status_ || !(status == last_notified_advanced_status_)) {
        last_notified_advanced_status_ = status;
        has_notified_advanced_status_ = true;
        advanced_flags_hook_(status);
    }
}

void Win32App::on_shell_favorites_changed(const std::vector<std::string>& favorites) {
    std::vector<std::string> cleaned;
    std::unordered_set<std::string> seen;
    cleaned.reserve(favorites.size());
    for (const auto& id : favorites) {
        if (!id.empty() && seen.insert(id).second) {
            cleaned.push_back(id);
        }
    }
    if (cleaned == settings_.favorite_nodes) {
        return;
    }
    settings_.favorite_nodes = std::move(cleaned);
    settings_mutated_since_load_enqueue_ = true;
    ++settings_revision_;
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    schedule_settings_save();
}

void Win32App::request_locale_for_language(std::string_view language_code) {
    const std::string norm = normalize_language_code(language_code);
    const std::filesystem::path& exe_dir = startup_opts_.backend.exe_dir;
    if (norm == "en") {
        pending_locale_language_.clear();
        initial_locale_ready_ = true;
        const bool was_non_en = (translator_.language() != "en") || translator_.has_active_bundle();
        translator_.set_active_language("en", nullptr);
        if (was_non_en) {
            sync_localized_canvas_labels();
            shell_.set_translator(translator_);
            pane_search_.set_translator(translator_);
            if (settings_dialog_.is_open()) {
                settings_dialog_.notify_translator_updated(translator_);
            }
            if (dependency_dialog_.is_open()) {
                dependency_dialog_.notify_translator_updated(translator_);
            }
            if (filter_library_dialog_.is_open()) {
                filter_library_dialog_.notify_translator_updated(translator_);
            }
        }
        if (!translator_.has_english_fallback() && !english_locale_requested_ && !exe_dir.empty()) {
            english_locale_requested_ = true;
            latest_locale_request_id_ = file_worker_.enqueue_load_locale(exe_dir, "en", true);
        }
        return;
    }

    if ((translator_.language() == norm && translator_.has_active_bundle())
        || pending_locale_language_ == norm) {
        return;
    }

    if (exe_dir.empty()) {
        pending_locale_language_.clear();
        initial_locale_ready_ = true;
        translator_.set_active_language(norm, nullptr);
        sync_localized_canvas_labels();
        shell_.set_translator(translator_);
        pane_search_.set_translator(translator_);
        if (settings_dialog_.is_open()) {
            settings_dialog_.notify_translator_updated(translator_);
        }
        if (dependency_dialog_.is_open()) {
            dependency_dialog_.notify_translator_updated(translator_);
        }
        if (filter_library_dialog_.is_open()) {
            filter_library_dialog_.notify_translator_updated(translator_);
        }
        return;
    }

    const bool need_en = !translator_.has_english_fallback() && !english_locale_requested_;
    if (need_en) {
        english_locale_requested_ = true;
    }
    pending_locale_language_ = norm;
    latest_locale_request_id_ = file_worker_.enqueue_load_locale(exe_dir, norm, need_en);
    if (latest_locale_request_id_ == 0u) {
        pending_locale_language_.clear();
        initial_locale_ready_ = true;
    }
}

void Win32App::apply_settings(ChainnerSettings next, bool schedule_save) {
    next.theme = normalize_theme_id(next.theme);
    next.language = normalize_language_code(next.language);
    next.snap_to_grid_amount = std::clamp(next.snap_to_grid_amount, 1, 45);
    next.viewport_export_padding = std::clamp(next.viewport_export_padding, 0, 100);
    next.image_preview_background = normalize_preview_background(next.image_preview_background);
    if (!next.package_settings.is_object()) {
        next.package_settings = JsonValue::make_object();
    }
    if (!next.storage.is_object()) {
        next.storage = JsonValue::make_object();
    }

    const bool language_changed = (next.language != settings_.language);
    if (next.package_settings != settings_.package_settings) {
        std::erase_if(pending_cache_enables_, [&](const auto& pending) {
            const auto& [package_id, setting_key] = pending.first;
            const auto* previous = get_settings_package_value(settings_, package_id, setting_key);
            const auto* updated = get_settings_package_value(next, package_id, setting_key);
            return previous && updated ? *previous != *updated : previous != updated;
        });
        controller_.clear_runtime_output_types();
    }
    settings_ = std::move(next);
    recent_files_.sync_from_settings(get_settings_recent_files(settings_));
    refresh_open_recent_menu();

    shell_.set_favorites(settings_.favorite_nodes);
    const auto* selector_collapsed = get_settings_storage_value(settings_, kSelectorCollapsedStorageKey);
    if (shell_.set_selector_collapsed(selector_collapsed && selector_collapsed->as_bool())) update_shell_layout();
    sync_theme_from_settings(/*notify_observers=*/true);
    sync_preview_backdrop_from_settings();
    update_chain_animation_timer();
    notify_advanced_flags_hook_if_changed();

    if (language_changed || (settings_.language != "en" && !translator_.has_active_bundle())) {
        request_locale_for_language(settings_.language);
    }

    if (schedule_save) {
        settings_mutated_since_load_enqueue_ = true;
        schedule_settings_save();
    }
}

void Win32App::sync_theme_from_settings(bool notify_observers) {
    const bool system_light = (settings_.theme == "default-system") ? detect_windows_light_theme() : false;
    resolved_theme_ = resolve_theme_palette(settings_.theme, system_light);
    chrome_.theme = resolved_theme_;
    chrome_.show_minimap = settings_.show_minimap;
    chrome_.animate_chain = settings_.animate_chain;
    chrome_.snap_to_grid = settings_.snap_to_grid;
    chrome_.snap_to_grid_amount = settings_.snap_to_grid_amount;
    controller_.set_display_grid(chrome_.display_grid_spacing());
    if (!settings_.animate_chain) {
        chrome_.animation_phase = 0.0f;
    }
    shell_.set_theme(make_editor_shell_theme(resolved_theme_));
    node_docs_.set_theme(shell_.theme());
    update_native_chrome();
    ++settings_revision_;
    force_present_ = true;
    if (notify_observers) {
        settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
    }
}

void Win32App::sync_preview_backdrop_from_settings() {
    (void)preview_host_.set_backdrop(preview_backdrop_from_setting(settings_.image_preview_background));
}

void Win32App::show_main_window() {
    const bool normal_launch = show_cmd_ == SW_SHOWNORMAL || show_cmd_ == SW_SHOW
        || show_cmd_ == SW_SHOWDEFAULT;
    const bool restore_maximized = normal_launch && settings_.last_window_size.maximized;
    ::ShowWindow(hwnd_, restore_maximized ? SW_SHOWMAXIMIZED : show_cmd_);
    // Windows can give STARTUPINFO priority on the first ShowWindow call.
    if (restore_maximized && ::IsWindowVisible(hwnd_) && !::IsIconic(hwnd_) && !::IsZoomed(hwnd_)) {
        ::ShowWindow(hwnd_, SW_SHOWMAXIMIZED);
    }
    track_main_window_size_ = true;
    remember_main_window_size();
}

void Win32App::remember_main_window_size() {
    if (!track_main_window_size_ || !hwnd_ || closing_for_render_release_ || destroy_window_called_
        || !isolated_settings_error_.empty() || changing_window_fullscreen_
        || !::IsWindowVisible(hwnd_) || ::IsIconic(hwnd_)) {
        return;
    }

    auto size = settings_.last_window_size;
    if (fullscreen_state_.active) {
        size.maximized = fullscreen_state_.saved_placement.showCmd == SW_SHOWMAXIMIZED;
    } else if (preview_fullscreen_) {
        size.maximized = preview_fullscreen_->placement.showCmd == SW_SHOWMAXIMIZED;
    } else {
        size.maximized = ::IsZoomed(hwnd_) != FALSE;
    }
    // Stock remembers window.outerWidth/outerHeight in fullscreen when its
    // independent maximized flag is false. WINDOWPLACEMENT still owns Restore.
    if (!size.maximized) {
        RECT bounds{};
        const auto dpi = static_cast<int>(::GetDpiForWindow(hwnd_));
        if (!::GetWindowRect(hwnd_, &bounds) || dpi <= 0
            || bounds.right <= bounds.left || bounds.bottom <= bounds.top) {
            return;
        }
        size.width = std::max(kMainWindowMinWidth, ::MulDiv(bounds.right - bounds.left, USER_DEFAULT_SCREEN_DPI, dpi));
        size.height = std::max(kMainWindowMinHeight, ::MulDiv(bounds.bottom - bounds.top, USER_DEFAULT_SCREEN_DPI, dpi));
    }
    if (size == settings_.last_window_size) return;
    settings_.last_window_size = size;
    schedule_settings_save(/*window_size_only=*/true);
}

void Win32App::schedule_settings_save(bool window_size_only) {
    if (isolated_settings_file_path_.empty()) {
        return;
    }
    if (window_size_only) window_size_save_dirty_ = true;
    else settings_save_dirty_ = true;
    if (hwnd_ && !destroy_window_called_) {
        if (::SetTimer(hwnd_, kTimerSettingsSave, kSettingsSaveDebounceMs, nullptr) != 0) {
            settings_save_timer_active_ = true;
        } else {
            flush_pending_settings_save();
        }
    } else {
        flush_pending_settings_save();
    }
}

void Win32App::flush_pending_settings_save() {
    if (settings_save_timer_active_ && hwnd_) {
        ::KillTimer(hwnd_, kTimerSettingsSave);
        settings_save_timer_active_ = false;
    }
    if ((!settings_save_dirty_ && !window_size_save_dirty_) || isolated_settings_file_path_.empty()) {
        return;
    }
    const SettingsSaveScope scope = !settings_save_dirty_ ? SettingsSaveScope::WindowSize
        : (window_size_save_dirty_ ? SettingsSaveScope::All : SettingsSaveScope::OtherSettings);
    settings_save_dirty_ = false;
    window_size_save_dirty_ = false;
    (void)file_worker_.enqueue_save_isolated_settings(isolated_settings_file_path_, settings_, scope);
}

void Win32App::stop_settings_and_anim_timers() {
    schedule_node_progress_change(std::chrono::steady_clock::time_point::max());
    stop_node_selection_motion();
    stop_control_motion();
    stop_editor_toast_timers();
    stop_viewport_zoom_motion();
    stop_maximized_viewer_motion(false);
    stop_canvas_drag_auto_pan();
    clear_socket_tooltip();
    clear_input_hint();
    clear_automatic_source_previews();
    source_file_watcher_.stop();
    if (settings_save_timer_active_ && hwnd_) {
        ::KillTimer(hwnd_, kTimerSettingsSave);
        settings_save_timer_active_ = false;
    }
    if (chain_anim_timer_active_ && hwnd_) {
        ::KillTimer(hwnd_, kTimerChainAnim);
        chain_anim_timer_active_ = false;
    }
    if (splash_anim_timer_active_ && hwnd_) {
        ::KillTimer(hwnd_, kTimerSplashAnim);
        splash_anim_timer_active_ = false;
    }
}

void Win32App::stop_node_selection_motion() {
    if (node_selection_timer_active_ && hwnd_) ::KillTimer(hwnd_, kTimerNodeSelection);
    node_selection_timer_active_ = false;
    chrome_.node_selection_transitions.clear();
}

void Win32App::synchronize_node_selection_motion(const GraphStore& store) {
    auto& previous = node_selection_snapshot_;
    auto& transitions = chrome_.node_selection_transitions;
    const bool new_document = previous.instance != store.instance_id() || previous.document != store.document_id();
    const bool selection_changed = new_document || previous.revision != store.selection_revision();
    if (!selection_changed && transitions.empty()) return;

    constexpr float duration_ms = 150.0f;
    const auto now = std::chrono::steady_clock::now();
    const auto eased_progress = [now](const UiChromeState::NodeSelectionTransition& motion) {
        const float elapsed = std::chrono::duration<float, std::milli>(now - motion.started).count();
        const float progress = std::clamp(elapsed / (duration_ms * motion.shortening), 0.0f, 1.0f);
        // Node.tsx, NoteNode.tsx and CustomIcons.tsx use CSS ease-in-out.
        return editor_modal_motion::bezier_ease(progress, 0.42f, 0.0f, 0.58f, 1.0f);
    };

    if (selection_changed) {
        const bool animate = !new_document && editor_modal_motion::enabled();
        if (!animate) stop_node_selection_motion();
        if (new_document) previous.selected.clear();
        previous.instance = store.instance_id();
        previous.document = store.document_id();
        previous.revision = store.selection_revision();

        const auto retarget = [&](const NodeRecord& node) {
            // New copies already have their selected styles when their cards mount.
            if (!animate || !node.selection_touched || is_breakpoint_node(node)) return;
            const auto [iter, inserted] = transitions.try_emplace(node.id);
            auto& motion = iter->second;
            float from = node.selected ? 0.0f : 1.0f;
            float shortening = 1.0f;
            if (!inserted) {
                const float progress = eased_progress(motion);
                from = std::lerp(motion.from, static_cast<float>(motion.selected), progress);
                // CSS reverses from the current color and shortens by the old eased progress.
                shortening = std::clamp(1.0f - motion.shortening + motion.shortening * progress, 0.0f, 1.0f);
            }
            if (shortening == 0.0f) {
                transitions.erase(iter);
                return;
            }
            motion = {now, from, shortening, from, node.selected};
        };

        std::erase_if(transitions, [&](const auto& entry) { return !store.find_node(entry.first); });
        for (auto it = previous.selected.begin(); it != previous.selected.end();) {
            const auto* node = store.find_node(*it);
            if (node && node->selected) {
                ++it;
            } else {
                if (node) retarget(*node);
                it = previous.selected.erase(it);
            }
        }
        for (const size_t index : store.selected_node_indices()) {
            const auto& node = store.nodes()[index];
            if (previous.selected.insert(node.id).second) retarget(node);
        }
    }

    for (auto it = transitions.begin(); it != transitions.end();) {
        auto& motion = it->second;
        const float progress = eased_progress(motion);
        if (progress >= 1.0f) {
            it = transitions.erase(it);
        } else {
            motion.amount = std::lerp(motion.from, static_cast<float>(motion.selected), progress);
            ++it;
        }
    }
    if (transitions.empty()) {
        stop_node_selection_motion();
    } else if (!node_selection_timer_active_) {
        node_selection_timer_active_ = hwnd_ && ::SetTimer(hwnd_, kTimerNodeSelection, 16, nullptr) != 0;
        if (!node_selection_timer_active_) transitions.clear();
    }
}

void Win32App::schedule_node_progress_change(std::chrono::steady_clock::time_point deadline) {
    using namespace std::chrono;
    if (deadline == progress_deadline_) return;
    constexpr auto never = steady_clock::time_point::max();
    if (progress_deadline_ != never && hwnd_) ::KillTimer(hwnd_, kTimerNodeProgress);
    progress_deadline_ = never;
    if (deadline == never || !hwnd_) return;
    const auto delay = ceil<milliseconds>(deadline - steady_clock::now()).count();
    const UINT interval = static_cast<UINT>(std::clamp<int64_t>(delay, USER_TIMER_MINIMUM, USER_TIMER_MAXIMUM));
    if (::SetTimer(hwnd_, kTimerNodeProgress, interval, nullptr)) progress_deadline_ = deadline;
}

void Win32App::update_chain_animation_timer() {
    bool has_active_node = false;
    bool has_running_source = false;
    if (cached_exec_snap_.exec_status == ExecutionStatus::Running
        && cached_exec_snap_.document_revision == preview_host_.document_revision()) {
        for (const auto& [id, prog] : cached_exec_snap_.node_progress) {
            (void)id;
            if (prog.status == NodeExecStatus::Running) {
                has_active_node = true;
                has_running_source = true;
                break;
            }
            if (prog.status == NodeExecStatus::YetToRun) {
                has_active_node = true;
            }
        }
    }
    const bool want_stop_spinner = cached_exec_snap_.exec_status == ExecutionStatus::Killing
        && shell_.active();
    const bool want_anim = (has_active_node || want_stop_spinner || has_output_animation())
        && hwnd_ != nullptr
        && client_w_ > 0 && client_h_ > 0
        && !maximized_preview_.has_value()
        && !destroy_window_called_
        && !closing_for_render_release_
        && !fatal_exit_pending_;
    if (want_anim) {
        if (!chain_anim_timer_active_) {
            if (::SetTimer(hwnd_, kTimerChainAnim, kChainAnimIntervalMs, nullptr) != 0) {
                chain_anim_timer_active_ = true;
            }
        }
        if ((!settings_.animate_chain || cached_exec_snap_.frame_preview || !has_running_source)
            && chrome_.animation_phase != 0.0f) {
            chrome_.animation_phase = 0.0f;
            force_present_ = true;
        }
    } else {
        if (chain_anim_timer_active_ && hwnd_) {
            ::KillTimer(hwnd_, kTimerChainAnim);
            chain_anim_timer_active_ = false;
        }
        if (chrome_.animation_phase != 0.0f) {
            chrome_.animation_phase = 0.0f;
            force_present_ = true;
        }
    }
}

OutputActivity Win32App::output_activity() const noexcept {
    const auto* run = cached_exec_snap_.document_revision == preview_host_.document_revision() ? &cached_exec_snap_ : nullptr;
    const auto individual = source_document_ == controller_.store().document_id()
        ? std::span<const std::string>(chrome_.individual_output_sources) : std::span<const std::string>{};
    return chrome_.output_activity(run, individual);
}

bool Win32App::has_output_animation() {
    if (maximized_preview_ || !automatic_source_window_visible()) return false;
    if (inline_preview_loading_) return true;
    const auto activity = output_activity();
    if (!activity.individual_nodes.empty()) return true;
    if (!activity.run || activity.run->exec_status == ExecutionStatus::Ready) return false;
    return synced_scene_geometry().has_loading_outputs(controller_.store(), activity);
}

void Win32App::set_individual_output_loading(const std::string& node, bool loading) {
    auto& sources = chrome_.individual_output_sources;
    const auto found = std::ranges::find(sources, node);
    if (loading == (found != sources.end())) return;
    if (loading) sources.push_back(node);
    else sources.erase(found);
    force_present_ = true;
}

void Win32App::action_open_settings(SettingsModalTab initial_tab, bool keyboard_focus_visible) {
    if (!hwnd_
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_
        || is_any_modal_open()) {
        return;
    }

    pane_search_.dismiss();
    clear_input_hint();
    shell_.dismiss_popups();
    node_footer_input_.reset(*this);
    inline_node_editor_.finish(*this, true);
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    // Refresh latest live backend lifecycle and /packages snapshot once before opening.
    refresh_backend_state();
    // Lazily load stock English fallback (and active language JSON if non-English) off-UI.
    request_locale_for_language(settings_.language);

    SettingsDialogHostCallbacks callbacks;
    callbacks.on_settings_changed = [this](const ChainnerSettings& next_settings) -> ThemePalette {
        ChainnerSettings merged = next_settings;
        // Preserve live fields managed outside the Settings modal.
        merged.favorite_nodes = settings_.favorite_nodes;
        merged.storage = settings_.storage;
        merged.image_preview_background = settings_.image_preview_background;
        merged.last_window_size = settings_.last_window_size;
        merged.unknown_extras = settings_.unknown_extras;
        apply_settings(std::move(merged), /*schedule_save=*/true);
        submit_frame_if_changed(true);
        return resolved_theme_;
    };
    callbacks.on_cache_action = [this](
        const std::string& package_id,
        const std::string& setting_key,
        const std::string& cache_directory_key,
        bool clear_contents
    ) {
        auto key = std::make_pair(package_id, setting_key);
        if (!clear_contents) {
            const auto pending = pending_cache_enables_.find(key);
            if (pending != pending_cache_enables_.end()) {
                if (pending->second.directory_key == cache_directory_key) return true;
                pending_cache_enables_.erase(pending);
            }
        }
        const uint64_t request = file_worker_.enqueue_manage_cache_dir(
            isolated_settings_file_path_.parent_path(),
            cache_directory_key,
            clear_contents,
            package_id,
            setting_key
        );
        if (!request) return false;
        if (!clear_contents) {
            pending_cache_enables_.emplace(std::move(key), PendingCacheEnable{request, cache_directory_key});
        }
        return true;
    };
    callbacks.on_start_backend = [this]() {
        clear_notices();
        pending_run_ = {};
        BackendLaunchOptions launch = startup_opts_.backend;
        launch.report_missing_as_error = true;
        start_backend(std::move(launch));
        refresh_io_status();
    };
    callbacks.on_editor_zoom = [this](UINT id) { (void)apply_editor_zoom_command(id); };
    callbacks.on_show_path_hint = [this](const RECT& anchor, std::string_view path) {
        shell_.show_path_field_hint(anchor, path);
    };
    callbacks.on_hide_path_hint = [this]() noexcept { shell_.hide_input_hint(); };
    callbacks.open_dialog_session = &open_dialog_session_;

    bool want_restart = false;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        shell_.set_client_enabled(false);
        want_restart = settings_dialog_.show_modal(
            hinstance_,
            hwnd_,
            settings_,
            resolved_theme_,
            translator_,
            cached_exec_snap_.lifecycle,
            live_packages_,
            callbacks,
            shell_.body_font_face(),
            renderer_zoom_factor(),
            initial_tab,
            keyboard_focus_visible
        );
        shell_.set_client_enabled(true);
    }

    // Commit any debounced settings edit immediately upon closing the modal.
    flush_pending_settings_save();
    submit_frame_if_changed(true);

    if (want_restart) {
        request_relaunch_application();
    }
}

size_t Win32App::available_dependency_updates() const noexcept {
    if (cached_dep_snap_.lifecycle != BackendLifecycle::Ready
        || !cached_dep_snap_.packages_loaded
        || !cached_dep_snap_.packages
        || !cached_dep_snap_.installed_loaded
        || !cached_dep_snap_.installed_pypi) {
        return 0;
    }
    return count_available_updates(*cached_dep_snap_.packages, cached_dep_snap_.installed_pypi.get());
}

void Win32App::request_dependency_manager(bool keyboard_focus_visible) {
    if (!hwnd_
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_
        || is_any_modal_open()) {
        return;
    }

    inline_node_editor_.finish(*this, true);
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    // Refresh current owned backend state and request lazy stock translations off-UI.
    refresh_backend_state();
    request_locale_for_language(settings_.language);

    // If the owned backend is already live, issue an async read-only refresh of /python-info,
    // /packages, /installed-dependencies, and /features (never mutating packages on open).
    if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready && cached_exec_snap_.owned_backend) {
        backend_.request_refresh_dependencies(/*include_packages_and_python=*/true);
    }

    DependencyDialogHostCallbacks callbacks;
    callbacks.on_refresh_all = [this]() {
        if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready && cached_exec_snap_.owned_backend) {
            backend_.request_refresh_dependencies(/*include_packages_and_python=*/true);
        } else {
            clear_notices();
            pending_run_ = {};
            BackendLaunchOptions launch = startup_opts_.backend;
            launch.report_missing_as_error = true;
            start_backend(std::move(launch));
            refresh_io_status();
        }
    };
    callbacks.on_refresh_features = [this]() { refresh_feature_states(false); };
    callbacks.on_reload_backend = [this]() {
        if (cached_dep_snap_.mutation_in_progress) {
            return;
        }
        clear_notices();
        pending_run_ = {};
        BackendLaunchOptions launch = startup_opts_.backend;
        launch.report_missing_as_error = true;
        start_backend(std::move(launch));
        refresh_io_status();
    };
    callbacks.on_install_packages = [this](
        uint64_t expected_session_id,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    ) -> bool {
        if (pending_run_.active) {
            pending_run_ = {};
            refresh_io_status();
        }
        return backend_.request_install_packages(
            expected_session_id,
            std::move(package_ids),
            std::move(log_start_line),
            std::move(failure_title)
        );
    };
    callbacks.on_uninstall_packages = [this](
        uint64_t expected_session_id,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    ) -> bool {
        if (pending_run_.active) {
            pending_run_ = {};
            refresh_io_status();
        }
        return backend_.request_uninstall_packages(
            expected_session_id,
            std::move(package_ids),
            std::move(log_start_line),
            std::move(failure_title)
        );
    };
    callbacks.has_unsaved_changes = [this]() -> bool {
        return controller_.store().is_dirty();
    };
    callbacks.on_editor_zoom = [this](UINT id) { (void)apply_editor_zoom_command(id); };

    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        shell_.set_client_enabled(false);
        dependency_dialog_.show_modal(
            hinstance_,
            hwnd_,
            cached_dep_snap_,
            resolved_theme_,
            translator_,
            callbacks,
            shell_.body_font_face(),
            renderer_zoom_factor(),
            keyboard_focus_visible
        );
        shell_.set_client_enabled(true);
    }

    refresh_backend_state();
    submit_frame_if_changed(true);
}

void Win32App::request_filter_library(std::string identifier) {
    if (!hwnd_
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_
        || is_any_modal_open()) {
        return;
    }

    inline_node_editor_.finish(*this, true);
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    refresh_backend_state();
    request_locale_for_language(settings_.language);

    FilterLibraryHostCallbacks callbacks;
    callbacks.request_job = [this](FilterJob job) -> bool {
        // The commit, removal and layout change restart the worker: a pending run goes, as for a package change.
        if (filter_job_restarts_worker(job.kind) && pending_run_.active) {
            pending_run_ = {};
            refresh_io_status();
        }
        return backend_.request_filter_job(cached_dep_snap_.session_id, std::move(job));
    };
    callbacks.snapshot = [this]() { return backend_.filter_job_snapshot(); };
    callbacks.read_list = [this](std::string_view key) {
        return filter_ids_from_json(settings_storage_value(key));
    };
    callbacks.write_list = [this](std::string_view key, const std::vector<std::string>& ids) {
        set_settings_storage_value(std::string(key), filter_ids_to_json(ids));
    };
    callbacks.open_dialog_session = &open_dialog_session_;
    callbacks.backend_ready = [this]() {
        return cached_dep_snap_.lifecycle == BackendLifecycle::Ready && cached_dep_snap_.owned_backend;
    };
    callbacks.log = [](const std::string& line) { write_app_log(line); };
    callbacks.chain_functions = [this]() {
        // The Method input (id 1) of the open chain's VapourSynth nodes holds the function id they run.
        std::vector<std::string> ids;
        for (const NodeRecord& node : controller_.store().nodes()) {
            if (!node.schema_id.starts_with("chainner:vapoursynth:")) continue;
            const JsonValue* method = node.input_data.find("1");
            if (method && method->is_string()) ids.push_back(method->as_string());
        }
        return ids;
    };

    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        shell_.set_client_enabled(false);
        filter_library_dialog_.show_modal(
            hinstance_,
            hwnd_,
            resolved_theme_,
            translator_,
            callbacks,
            shell_.body_font_face(),
            renderer_zoom_factor(),
            std::move(identifier)
        );
        shell_.set_client_enabled(true);
    }

    refresh_backend_state();
    submit_frame_if_changed(true);
}

void Win32App::request_relaunch_application() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    flush_pending_settings_save();
    if (!validate_relaunch_plan_while_live()) {
        return;
    }
    relaunch_after_close_ = true;
    if (hwnd_) {
        ::PostMessageW(hwnd_, WM_CLOSE, 0, 0);
    }
}

void Win32App::restore_and_focus_window() {
    if (!hwnd_ || destroy_window_called_ || startup_failure_exit_pending_) {
        return;
    }
    if (::IsIconic(hwnd_)) {
        ::ShowWindow(hwnd_, SW_RESTORE);
    } else if (!::IsWindowVisible(hwnd_)) {
        if (show_cmd_ == SW_HIDE) {
            show_cmd_ = SW_SHOWNORMAL;
        }
        show_main_window();
    }
    HWND target = hwnd_;
    for (int depth = 0; depth < 8; ++depth) {
        HWND popup = ::GetLastActivePopup(target);
        if (!popup || popup == target || !::IsWindowVisible(popup)) {
            break;
        }
        target = popup;
    }
    (void)::SetForegroundWindow(target);
    (void)::BringWindowToTop(target);
    if (settings_dialog_.is_open()) {
        settings_dialog_.restore_focus();
    }
    if (dependency_dialog_.is_open()) {
        dependency_dialog_.restore_focus();
    }
    if (filter_library_dialog_.is_open()) {
        filter_library_dialog_.restore_focus();
    }
    restore_chakra_alert_focus(editor_alert_hwnd_);
}

UnsavedChangesChoice Win32App::prompt_unsaved_changes_for_transition() {
    UnsavedChangesChoice choice = UnsavedChangesChoice::Cancel;
    const auto query_progress = [this]() -> ChakraAlertProgress {
        const std::size_t current = unsaved_prompt_done_ + 1u;
        const std::size_t total = current + pending_second_instance_opens_.size();
        return {current, total};
    };
    const auto& store = controller_.store();
    const uint64_t previous_prompt_document = std::exchange(unsaved_prompt_document_,
        store.is_dirty() ? store.document_id() : 0);
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        choice = prompt_unsaved_changes_chakra_alert(
            hwnd_,
            hinstance_,
            resolved_theme_,
            renderer_zoom_factor(),
            editor_alert_window_changed(),
            query_progress
        );
        // The handoff can already be in the mailbox before its posted message is dispatched.
        drain_second_instance_handoffs(/*allow_focus=*/false);
    }
    unsaved_prompt_document_ = previous_prompt_document;
    if (!pending_second_instance_opens_.empty()) {
        ++unsaved_prompt_done_;
    } else {
        unsaved_prompt_done_ = 0;
    }
    return choice;
}

void Win32App::drain_second_instance_handoffs(bool allow_focus) {
    if (!single_instance_) {
        return;
    }
    std::vector<SecondInstanceHandoff> handoffs = single_instance_->take_pending_handoffs();
    if (handoffs.empty()) {
        return;
    }
    const auto& store = controller_.store();
    const bool needs_unsaved_choice = unsaved_prompt_document_ != 0
        && unsaved_prompt_document_ == store.document_id() && store.is_dirty();
    for (auto& handoff : handoffs) {
        for (auto& path : handoff.file_paths) {
            if (!path.empty()) {
                pending_second_instance_opens_.push_back({std::move(path), needs_unsaved_choice});
            }
        }
    }
    if (allow_focus) {
        restore_and_focus_window();
    }
}

void Win32App::process_pending_second_instance() {
    const bool can_focus =
        !closing_for_render_release_
        && !destroy_window_called_
        && !fatal_exit_pending_
        && !exiting_message_loop_;
    drain_second_instance_handoffs(can_focus);

    if (pending_second_instance_opens_.empty()) {
        return;
    }
    const bool open_in_flight = deferred_open_.has_value()
        || (in_flight_open_req_id_ != 0u && in_flight_open_req_id_ == latest_open_request_id_);
    // A forwarded path can arrive before the main loop presents the previous open's error.
    const uint64_t document_id = controller_.store().document_id();
    const bool open_error_pending = ::IsWindowVisible(hwnd_) && std::ranges::any_of(editor_errors_,
        [document_id](const EditorErrorAlert& alert) { return alert.from_file_open && alert.document_id == document_id; });
    if (is_any_modal_open()
        || modal_loop_depth_ > 0u
        || close_after_editor_alert_
        || pending_after_save_.kind != PendingAfterSave::Kind::None
        || open_in_flight
        || open_error_pending
        || has_unacknowledged_saves()
        || file_worker_.has_pending_saves()
        || relaunch_after_close_
        || closing_after_saves_
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_
        || exiting_message_loop_) {
        return;
    }

    auto open = std::move(pending_second_instance_opens_.front());
    pending_second_instance_opens_.pop_front();
    if (open.path.empty()) {
        if (pending_second_instance_opens_.empty()) {
            unsaved_prompt_done_ = 0;
        }
        return;
    }
    if (!controller_.store().is_dirty() && !open.needs_unsaved_choice) {
        unsaved_prompt_done_ = 0;
    }
    pane_search_.dismiss();
    shell_.dismiss_popups();
    if (maximized_preview_) {
        close_maximized_preview();
    }
    if (node_docs_.is_open()) {
        node_docs_.close();
    }
    if (!enqueue_open_path(open.path, /*is_startup_open=*/false, /*from_second_instance=*/true, open.needs_unsaved_choice)) {
        pending_second_instance_opens_.push_front(std::move(open));
        return;
    }

    const bool next_ready_now =
        !pending_second_instance_opens_.empty()
        && hwnd_
        && !is_any_modal_open()
        && pending_after_save_.kind == PendingAfterSave::Kind::None
        && !deferred_open_
        && !(in_flight_open_req_id_ != 0u && in_flight_open_req_id_ == latest_open_request_id_)
        && !closing_after_saves_
        && !closing_for_render_release_
        && !destroy_window_called_
        && !fatal_exit_pending_
        && !exiting_message_loop_;
    if (next_ready_now) {
        ::PostMessageW(hwnd_, kWmAppSecondInstance, 0, 0);
    }
}

void Win32App::clear_active_open_if_matching(uint64_t request_id) noexcept {
    if (active_open_.has_value() && active_open_->request_id == request_id) {
        active_open_.reset();
    }
}

void Win32App::requeue_or_clear_active_open_for_close(uint64_t request_id) {
    if (!active_open_.has_value() || active_open_->request_id != request_id) {
        return;
    }
    if (active_open_->from_second_instance && !active_open_->path.empty()) {
        pending_second_instance_opens_.push_front({std::move(active_open_->path), active_open_->needs_unsaved_choice});
    }
    active_open_.reset();
}

std::vector<std::filesystem::path> Win32App::collect_relaunch_open_paths() const {
    std::vector<std::filesystem::path> paths;
    if (active_open_.has_value() && !active_open_->path.empty()) {
        paths.push_back(active_open_->path);
    }
    for (const auto& queued : pending_second_instance_opens_) {
        if (!queued.path.empty()) {
            paths.push_back(queued.path);
        }
    }
    if (paths.empty() && !controller_.store().envelope().source_path.empty()) {
        paths.push_back(utf8_to_path(controller_.store().envelope().source_path));
    }
    return paths;
}

Win32App::RelaunchCommandPlan Win32App::build_relaunch_command_plan() const {
    RelaunchCommandPlan plan;
    plan.open_paths = collect_relaunch_open_paths();

    wchar_t exe_buf[32768]{};
    const DWORD len = ::GetModuleFileNameW(
        nullptr,
        exe_buf,
        static_cast<DWORD>(sizeof(exe_buf) / sizeof(exe_buf[0]))
    );
    if (len == 0 || len >= static_cast<DWORD>(sizeof(exe_buf) / sizeof(exe_buf[0]))) {
        plan.error_detail =
            L"Failed to resolve the chaiNNer executable path: " + format_win32_error_wide(::GetLastError());
        return plan;
    }

    constexpr size_t kMaxCreateProcessCmdlineChars = 32766u;
    plan.exe_path.assign(exe_buf, len);
    auto append_cmdline = [&](std::wstring_view piece) -> bool {
        if (piece.size() > kMaxCreateProcessCmdlineChars
            || plan.cmdline.size() > kMaxCreateProcessCmdlineChars - piece.size()) {
            return false;
        }
        plan.cmdline.append(piece);
        return true;
    };

    if (!append_cmdline(quote_windows_cmdline_arg(plan.exe_path))) {
        plan.error_detail = L"The executable path exceeds Windows command-line length limits.";
        return plan;
    }
    if (startup_opts_.backend.explicit_storage_dir.has_value()
        && !startup_opts_.backend.explicit_storage_dir->empty()) {
        if (!append_cmdline(L" --storage-dir ")
            || !append_cmdline(quote_windows_cmdline_arg(startup_opts_.backend.explicit_storage_dir->native()))) {
            plan.error_detail = L"The relaunch command line exceeds Windows command-line length limits.";
            return plan;
        }
    }
    if (startup_opts_.no_autostart_backend) {
        if (!append_cmdline(L" --no-backend")) {
            plan.error_detail = L"The relaunch command line exceeds Windows command-line length limits.";
            return plan;
        }
    }
    if (!plan.open_paths.empty()) {
        for (const auto& path : plan.open_paths) {
            if (path.empty()) {
                continue;
            }
            if (!append_cmdline(L" --open ") || !append_cmdline(quote_windows_cmdline_arg(path.native()))) {
                plan.error_detail = L"The queued file handoff exceeds Windows command-line length limits.";
                return plan;
            }
        }
    } else if (controller_.store().envelope().is_synthetic_example) {
        if (!append_cmdline(L" --example")) {
            plan.error_detail = L"The relaunch command line exceeds Windows command-line length limits.";
            return plan;
        }
    } else if (startup_opts_.open_empty && controller_.store().nodes().empty()) {
        if (!append_cmdline(L" --empty")) {
            plan.error_detail = L"The relaunch command line exceeds Windows command-line length limits.";
            return plan;
        }
    }
    plan.cmdline.push_back(L'\0');
    plan.ok = true;
    return plan;
}

bool Win32App::validate_relaunch_plan_while_live() {
    drain_second_instance_handoffs(/*allow_focus=*/false);
    const RelaunchCommandPlan plan = build_relaunch_command_plan();
    if (plan.ok) {
        return true;
    }
    relaunch_after_close_ = false;
    closing_after_saves_ = false;
    close_approved_doc_id_ = 0;
    close_approved_state_token_ = 0;
    if (single_instance_ && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
        single_instance_->set_accepting_handoffs(true);
    }
    const bool has_queued_opens = !pending_second_instance_opens_.empty()
        || (active_open_.has_value() && !active_open_->path.empty());
    const std::wstring reason = plan.error_detail.empty()
        ? L"The relaunch command line exceeds Windows command-line length limits."
        : plan.error_detail;
    std::wstring msg;
    if (has_queued_opens && !plan.open_paths.empty()) {
        msg = L"Cannot restart chaiNNer while " + std::to_wstring(plan.open_paths.size())
            + (plan.open_paths.size() == 1u ? L" queued file open is pending.\n\n" : L" queued file opens are pending.\n\n");
        msg += reason;
        msg += L"\n\nWait for or cancel the queued file opens in this window, then restart again.";
        msg += L"\n\nFirst file: ";
        msg += plan.open_paths.front().native();
    } else {
        msg = L"Cannot restart chaiNNer.\n\n" + reason;
    }
    ::OutputDebugStringW((msg + L"\n").c_str());
    const std::string utf8_msg = path_to_utf8(std::filesystem::path(msg));
    std::fprintf(stderr, "%s\n", utf8_msg.c_str());
    const std::string notice = (has_queued_opens && !plan.open_paths.empty())
        ? ("Cannot restart yet: " + std::to_string(plan.open_paths.size())
            + (plan.open_paths.size() == 1u
                ? " queued file open exceeds the Windows command-line limit. Finish or cancel it, then restart."
                : " queued file opens exceed the Windows command-line limit. Finish or cancel queued opens, then restart."))
        : ("Cannot restart chaiNNer: " + path_to_utf8(std::filesystem::path(reason)));
    set_notice(notice, true);
    refresh_io_status();
    submit_frame_if_changed(true);
    if (show_cmd_ != SW_HIDE && hwnd_ && !destroy_window_called_ && !is_any_modal_open()) {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        ::MessageBoxW(hwnd_, msg.c_str(), L"chaiNNer", MB_OK | MB_ICONERROR);
    }
    return false;
}

void Win32App::launch_restarted_instance_if_requested() {
    // Stock main-window.ts: ordinary close / app-quit ends the session cleanly; only an explicit
    // relaunch starts a replacement process and transfers accepted pending opens.
    if (!relaunch_after_close_ || fatal_exit_pending_ || startup_failure_exit_pending_) {
        return;
    }

    RelaunchCommandPlan plan = build_relaunch_command_plan();
    auto report_launch_failure = [&](const std::wstring& detail) {
        std::wstring msg;
        if (!plan.open_paths.empty()) {
            if (plan.open_paths.size() == 1u) {
                msg = L"Could not restart chaiNNer to open \"" + plan.open_paths.front().filename().native() + L"\".\n\n";
            } else {
                msg = L"Could not restart chaiNNer to open " + std::to_wstring(plan.open_paths.size()) + L" queued files.\n\n";
            }
            msg += detail;
            msg += L"\n\nFirst file: ";
            msg += plan.open_paths.front().native();
        } else {
            msg = L"Could not restart chaiNNer.\n\n" + detail;
        }
        ::OutputDebugStringW((msg + L"\n").c_str());
        const std::string utf8_msg = path_to_utf8(std::filesystem::path(msg));
        std::fprintf(stderr, "%s\n", utf8_msg.c_str());
        if (show_cmd_ != SW_HIDE) {
            ::MessageBoxW(nullptr, msg.c_str(), L"chaiNNer", MB_OK | MB_ICONERROR);
        }
        if (exit_code_ == 0) {
            exit_code_ = 1;
        }
    };

    if (!plan.ok) {
        report_launch_failure(
            plan.error_detail.empty()
                ? L"The relaunch command line exceeds Windows command-line length limits."
                : plan.error_detail
        );
        return;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (::CreateProcessW(
            plan.exe_path.c_str(),
            plan.cmdline.data(),
            nullptr,
            nullptr,
            FALSE,
            0,
            nullptr,
            nullptr,
            &si,
            &pi)) {
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
    } else {
        report_launch_failure(L"Process launch failed: " + format_win32_error_wide(::GetLastError()));
    }
}

void Win32App::handle_viewport_png_save_result(FileWorkResult& res) {
    if (pending_viewport_export_.active
        && pending_viewport_export_.file_work_request_id == res.request_id) {
        pending_viewport_export_ = {};
    }
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (!res.ok) {
        set_notice(res.error.empty() ? "Failed exporting viewport PNG." : res.error, true);
        return;
    }
    const std::string fname = path_to_utf8(res.path.filename());
    set_notice(
        "Exported viewport PNG (" + std::to_string(res.export_width) + "x"
            + std::to_string(res.export_height) + "): " + fname,
        false
    );
}

void Win32App::handle_viewport_clipboard_encode_result(FileWorkResult& res) {
    if (pending_viewport_export_.active
        && pending_viewport_export_.file_work_request_id == res.request_id) {
        pending_viewport_export_ = {};
    }
    if (startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (!res.ok) {
        set_notice(res.error.empty() ? "Failed encoding viewport for clipboard." : res.error, true);
        return;
    }
    if (!write_png_and_dib_to_win32_clipboard(hwnd_, res.encoded_png_bytes, res.encoded_dib_bytes)) {
        set_notice("Could not write exported viewport image to the Windows clipboard.", true);
        return;
    }
    set_notice("Viewport copied to clipboard.", false);
}

void Win32App::handle_clipboard_image_paste_result(FileWorkResult& res) {
    const auto& store = controller_.store();
    if (startup_failure_exit_pending_ || closing_for_render_release_ || closing_after_saves_
        || destroy_window_called_ || fatal_exit_pending_
        || res.doc_id != store.document_id() || !store.envelope().can_edit_and_save()) {
        return;
    }
    if (!res.ok) {
        if (!res.error.empty()) set_notice(res.error, true);
        return;
    }
    const auto pane = canvas_bounds();
    if (!pane.valid() || drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        // Wait for a usable pane and for the current canvas gesture to finish.
        deferred_file_results_.push_back(std::move(res));
        pending_file_drain_ = true;
        return;
    }

    const auto viewport = canvas_screen_viewport();
    AuthoringAction action;
    action.kind = AuthoringAction::Kind::ApplyEdit;
    action.edit = AuthoringEdit::make_add_node(
        "chainner:image:load", viewport.screen_to_world_x(pane.center_x()), viewport.screen_to_world_y(pane.center_y()),
        {}, true, {{0u, JsonValue(path_to_utf8(res.path))}}
    );
    dispatch_authoring_actions({std::move(action)});
}

void Win32App::handle_open_result(FileWorkResult& res) {
    if (res.request_id == in_flight_open_req_id_) in_flight_open_req_id_ = 0;
    if (startup_failure_exit_pending_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || closing_after_saves_ || relaunch_after_close_
        || pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow) {
        if (fatal_exit_pending_ || startup_failure_exit_pending_) {
            clear_active_open_if_matching(res.request_id);
        } else if (active_open_.has_value() && active_open_->request_id == res.request_id) {
            if (active_open_->from_second_instance) {
                requeue_or_clear_active_open_for_close(res.request_id);
            } else if (!closing_for_render_release_ && !destroy_window_called_) {
                if (res.ok && res.request_id == latest_open_request_id_) {
                    deferred_open_ = std::move(res);
                } else {
                    active_open_.reset();
                }
            }
        }
        return;
    }

    // Ignore stale superseded Open completions (e.g. user started a newer Open, New, or Example).
    if (res.request_id != latest_open_request_id_) {
        clear_active_open_if_matching(res.request_id);
        return;
    }

    if (!res.ok) {
        clear_active_open_if_matching(res.request_id);
        if (pending_second_instance_opens_.empty()) {
            unsaved_prompt_done_ = 0;
        }
        // Match stock GlobalNodeState.tsx: remove failing/missing paths from Open Recent.
        const std::string path = path_to_utf8(res.path);
        if (!path.empty()) remove_recent_file(path);
        // Pre-existing working document (or blank startup document on failed --open) survives untouched.
        auto message = translator_.translate_format("chain.unableToOpenFile",
            "Unable to open file {{path}}\n\n{{error}}", {{"path", path}, {"error", res.error}});
        editor_errors_.push_back({controller_.store().document_id(), std::move(message), {}, /*from_file_open=*/true,
            next_editor_alert_arrival_++});
        return;
    }

    const bool unresolved = res.document.envelope.can_run()
        && editor_catalog_source_ != CatalogSource::LiveBackend
        && document_has_missing_editor_schemas(res.document, editor_catalog());
    if (unresolved && offline_catalog_ready_ && request_catalog_for_open()) {
        const auto path = path_to_utf8(res.path);
        deferred_open_ = std::move(res);
        show_open_information(translator_.translate_format("chain.opensOnceLoaded",
            "{{path}} opens once chaiNNer has loaded all of its nodes.", {{"path", path}}));
        return;
    }

    if (!inline_node_editor_.finish_for_command(*this)) {
        clear_active_open_if_matching(res.request_id);
        return;
    }
    cancel_format_chain();
    if (has_save_for_current_state()) {
        pending_after_save_ = {PendingAfterSave::Kind::OpenPath, latest_save_req_id_,
            latest_save_doc_id_, latest_save_state_token_, std::move(res)};
        refresh_io_status();
        return;
    }
    const bool needs_unsaved_choice = active_open_ && active_open_->request_id == res.request_id
        && active_open_->needs_unsaved_choice;
    if (needs_unsaved_choice || controller_.store().is_dirty()) {
        const std::string name = res.document.envelope.display_name.empty()
            ? path_to_utf8(res.path.filename())
            : res.document.envelope.display_name;
        const UnsavedChangesChoice choice = prompt_unsaved_changes_for_transition();
        if (res.request_id != latest_open_request_id_) {
            clear_active_open_if_matching(res.request_id);
            return;
        }
        if (closing_for_render_release_
            || destroy_window_called_
            || fatal_exit_pending_
            || exiting_message_loop_) {
            if (fatal_exit_pending_) {
                clear_active_open_if_matching(res.request_id);
            } else {
                requeue_or_clear_active_open_for_close(res.request_id);
            }
            return;
        }
        if (choice == UnsavedChangesChoice::Cancel) {
            clear_active_open_if_matching(res.request_id);
            set_notice("Kept current chain (canceled opening " + name + ").", false);
            return;
        }
        if (choice == UnsavedChangesChoice::Save) {
            // A successful save resumes this request through handle_open_result again.
            if (active_open_ && active_open_->request_id == res.request_id) {
                active_open_->needs_unsaved_choice = false;
            }
            if (!controller_.store().envelope().can_edit_and_save()) {
                clear_active_open_if_matching(res.request_id);
                const auto& reason = controller_.store().envelope().read_only_reason;
                set_notice(reason.empty() ? "This chain is view-only and cannot be saved." : reason, true);
                return;
            }
            const uint64_t req_id = enqueue_save_current(false);
            if (req_id != 0 && res.request_id == latest_open_request_id_) {
                pending_after_save_ = {
                    PendingAfterSave::Kind::OpenPath, req_id, latest_save_doc_id_, latest_save_state_token_, std::move(res)};
                refresh_io_status();
            } else if (closing_for_render_release_ || destroy_window_called_ || exiting_message_loop_) {
                if (fatal_exit_pending_) {
                    clear_active_open_if_matching(res.request_id);
                } else {
                    requeue_or_clear_active_open_for_close(res.request_id);
                }
            } else {
                clear_active_open_if_matching(res.request_id);
            }
            return;
        }
    }

    clear_active_open_if_matching(res.request_id);
    apply_loaded_document(std::move(res.document));
    if (!res.path.empty()) push_recent_file(path_to_utf8(res.path));
    if (unresolved && editor_catalog_source_ != CatalogSource::LiveBackend) {
        show_open_information(translator_.translate_format("chain.openedWithUnresolvedNodes",
            "Opened {{path}} with unavailable nodes. Their saved data is preserved.",
            {{"path", path_to_utf8(res.path)}}));
    }
    if (res.is_startup_open && !chrome_.has_local_error) {
        // Keep startup isolated-config or catalog diagnostics visible after initial --open succeeds.
        if (!isolated_settings_error_.empty()) {
            set_notice(isolated_settings_error_, true);
        } else if (!offline_catalog_error_.empty()) {
            set_notice(offline_catalog_error_, true);
        } else if (run_semantics_state_ == RunSemanticsStatus::Invalid && !run_semantics_error_.empty()) {
            set_notice(run_semantics_error_, true);
        }
    }
}

void Win32App::handle_save_result(
    FileWorkResult& res,
    bool& any_save_failed_in_batch,
    std::optional<PendingAfterSave>& completed_transition,
    std::string& completed_transition_fname
) {
    // Explicitly acknowledge this durable save result on the UI thread.
    if (const auto it = std::find(
            outstanding_save_req_ids_.begin(),
            outstanding_save_req_ids_.end(),
            res.request_id);
        it != outstanding_save_req_ids_.end()) {
        outstanding_save_req_ids_.erase(it);
    }

    bool is_export_save = false;
    if (const auto eit = std::find(
            export_save_req_ids_.begin(),
            export_save_req_ids_.end(),
            res.request_id);
        eit != export_save_req_ids_.end()) {
        export_save_req_ids_.erase(eit);
        is_export_save = true;
    }

    const std::string fname = path_to_utf8(res.path.filename());
    const uint64_t cur_doc_id = controller_.store().document_id();
    const bool same_doc = (res.doc_id == cur_doc_id);
    const bool has_pending_dest =
        (pending_save_dest_.doc_id == cur_doc_id && !pending_save_dest_.path.empty());
    const bool completes_latest_pending_dest =
        has_pending_dest && (res.request_id == pending_save_dest_.request_id);

    if (!res.ok) {
        // Any actual save failure cancels deferred close/transition, shows error, keeps editor open,
        // and keeps prior source_path A and its exact dirty state intact.
        any_save_failed_in_batch = true;
        if (completed_transition.has_value()) {
            if (completed_transition->kind == PendingAfterSave::Kind::CloseWindow) {
                relaunch_after_close_ = false;
                if (single_instance_ && !closing_after_saves_ && !closing_for_render_release_
                    && !destroy_window_called_ && !fatal_exit_pending_) {
                    single_instance_->set_accepting_handoffs(true);
                }
            } else if (completed_transition->kind == PendingAfterSave::Kind::OpenPath
                && completed_transition->parsed_open.has_value()) {
                clear_active_open_if_matching(completed_transition->parsed_open->request_id);
            }
        }
        completed_transition.reset();
        completed_transition_fname.clear();
        if (completes_latest_pending_dest) {
            pending_save_dest_ = {};
        }
        if (latest_save_req_id_ == res.request_id) {
            latest_save_req_id_ = 0;
            latest_save_snapshot_.reset();
        }
        const std::string fail_msg = res.error.empty()
            ? ((is_export_save ? "Failed exporting " : "Failed saving ") + fname + ".")
            : res.error;
        const std::filesystem::path real_key = canonical_save_path_key(res.path);
        if (fatal_exit_pending_) {
            // Coalesce any earlier unreported failure for this same real path before recording
            // the terminal failure message.
            if (!unrendered_save_failures_.empty()) {
                unrendered_save_failures_.erase(
                    std::remove_if(
                        unrendered_save_failures_.begin(),
                        unrendered_save_failures_.end(),
                        [&real_key](const UnreportedSaveFailure& f) noexcept {
                            return same_path_key(f.real_path, real_key);
                        }
                    ),
                    unrendered_save_failures_.end()
                );
            }
            if (std::find(fatal_save_failures_.begin(), fatal_save_failures_.end(), fail_msg)
                == fatal_save_failures_.end()) {
                fatal_save_failures_.push_back(fail_msg);
            }
        } else {
            auto it_existing = std::find_if(
                unrendered_save_failures_.begin(),
                unrendered_save_failures_.end(),
                [&real_key](const UnreportedSaveFailure& f) noexcept {
                    return same_path_key(f.real_path, real_key);
                }
            );
            if (it_existing != unrendered_save_failures_.end()) {
                it_existing->message = fail_msg;
                it_existing->presented_target_frame_seq = 0u;
            } else {
                unrendered_save_failures_.push_back(UnreportedSaveFailure{real_key, fail_msg, 0u});
            }
        }
        if (startup_failure_exit_pending_) {
            const std::wstring werr = utf8_to_wide("Save failed during startup-failure exit: " + fail_msg);
            ::OutputDebugStringW((werr + L"\n").c_str());
            std::fprintf(stderr, "Save failed during startup-failure exit: %s\n", fail_msg.c_str());
        }
        set_notice(fail_msg, true);
        if (pending_after_save_.kind != PendingAfterSave::Kind::None
            && (pending_after_save_.save_request_id == res.request_id
                || pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow)) {
            if (pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow) {
                relaunch_after_close_ = false;
                if (single_instance_ && !closing_after_saves_ && !closing_for_render_release_
                    && !destroy_window_called_ && !fatal_exit_pending_) {
                    single_instance_->set_accepting_handoffs(true);
                }
            }
            if (pending_after_save_.kind == PendingAfterSave::Kind::OpenPath
                && pending_after_save_.parsed_open.has_value()) {
                clear_active_open_if_matching(pending_after_save_.parsed_open->request_id);
            }
            pending_after_save_ = {};
        }
        if (closing_after_saves_) {
            closing_after_saves_ = false;
            relaunch_after_close_ = false;
            close_approved_doc_id_ = 0;
            close_approved_state_token_ = 0;
            if (single_instance_ && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
                single_instance_->set_accepting_handoffs(true);
            }
        }
        update_window_title();
        sync_authoring_panel_if_visible();
        return;
    }

    // A later successful save resolves ONLY an unreported failure at the same real destination;
    // never clear an unreported failure from a different destination (e.g. Save As B fails then
    // Save As C succeeds) before visible acknowledgement or fatal display.
    if (!unrendered_save_failures_.empty()) {
        const std::filesystem::path real_key = canonical_save_path_key(res.path);
        unrendered_save_failures_.erase(
            std::remove_if(
                unrendered_save_failures_.begin(),
                unrendered_save_failures_.end(),
                [&real_key](const UnreportedSaveFailure& f) noexcept {
                    return same_path_key(f.real_path, real_key);
                }
            ),
            unrendered_save_failures_.end()
        );
    }

    // Export for Sharing saves a separate stripped copy without touching active document path,
    // dirty state, or Open Recent (matching stock GlobalNodeState.tsx exportTemplate).
    if (is_export_save) {
        const uint64_t presented_seq = render_worker_.last_presented_frame_seq();
        const bool has_unpresented_save_error = std::any_of(
            unrendered_save_failures_.begin(),
            unrendered_save_failures_.end(),
            [presented_seq](const UnreportedSaveFailure& f) noexcept {
                return f.presented_target_frame_seq == 0u
                    || presented_seq < f.presented_target_frame_seq;
            }
        );
        if (!any_save_failed_in_batch && !has_unpresented_save_error) {
            set_notice("Exported for sharing: " + fname, false);
        }
        return;
    }

    if (!res.path.empty()) push_recent_file(path_to_utf8(res.path));

    // Strict active-destination guard: never mark a state saved or update identity for a
    // different currently active/intended destination path.
    if (same_doc) {
        bool matches_active_dest = false;
        if (has_pending_dest) {
            matches_active_dest = same_path_key(res.path, pending_save_dest_.path);
        } else {
            const std::string& active_src = controller_.store().envelope().source_path;
            if (!active_src.empty()) {
                matches_active_dest = same_path_key(res.path, utf8_to_path(active_src));
            }
        }

        if (completes_latest_pending_dest) {
            pending_save_dest_ = {};
        }

        const bool is_newer = (last_committed_save_doc_id_ != res.doc_id)
            || (res.request_id > last_committed_save_req_id_);
        if (matches_active_dest && is_newer) {
            last_committed_save_doc_id_ = res.doc_id;
            last_committed_save_req_id_ = res.request_id;
            controller_.mark_saved(
                res.doc_id,
                res.state_token,
                std::move(res.saved_canonical_snapshot),
                path_to_utf8(res.path),
                fname,
                res.update_path
            );
            if (latest_save_req_id_ == res.request_id) {
                latest_save_snapshot_.reset();
            }
            update_window_title();
            sync_authoring_panel_if_visible();
            const uint64_t presented_seq = render_worker_.last_presented_frame_seq();
            const bool has_unpresented_save_error = std::any_of(
                unrendered_save_failures_.begin(),
                unrendered_save_failures_.end(),
                [presented_seq](const UnreportedSaveFailure& f) noexcept {
                    return f.presented_target_frame_seq == 0u
                        || presented_seq < f.presented_target_frame_seq;
                }
            );
            if (!any_save_failed_in_batch && !has_unpresented_save_error) {
                if (controller_.store().is_dirty()) {
                    set_notice("Saved earlier snapshot (" + fname + "); newer edits remain unsaved.", false);
                } else {
                    set_notice((res.update_path ? "Saved as " : "Saved ") + fname, false);
                }
            }
        }
    }

    if (pending_after_save_.kind != PendingAfterSave::Kind::None
        && pending_after_save_.save_request_id == res.request_id) {
        completed_transition = std::move(pending_after_save_);
        completed_transition_fname = fname;
        pending_after_save_ = {};
    }
}

void Win32App::drain_render_events() {
    auto events = render_worker_.take_events();
    for (auto& ev : events) {
        switch (ev.kind) {
            case RenderEventKind::Ready:
                // Never apply obsolete Ready if init failed or teardown already began.
                if (render_lifecycle_ == RenderLifecycle::Initializing
                    && !closing_for_render_release_
                    && !fatal_exit_pending_) {
                    render_lifecycle_ = RenderLifecycle::Ready;
                    // Report GPU maxImageDimension2D to PreviewHost before any preview decodes run.
                    if (ev.max_preview_texture_dimension > 0u) {
                        max_gpu_texture_dimension_ = ev.max_preview_texture_dimension;
                        preview_host_.set_max_texture_dimension(ev.max_preview_texture_dimension);
                    }
                    // Render owner is ready; request normal initial frame submission.
                    force_present_ = true;
                }
                break;
            case RenderEventKind::InitFailed:
                release_viewport_export_images(false);
                pending_viewport_export_ = {};
                if (!fatal_exit_pending_) {
                    fatal_exit_pending_ = true;
                    exit_code_ = 1;
                    fatal_error_message_ = "Failed to initialize Vulkan renderer:\n\n"
                        + (ev.message.empty() ? std::string("Vulkan initialization failed.") : ev.message);
                }
                if (render_lifecycle_ != RenderLifecycle::SurfaceGone) {
                    render_lifecycle_ = RenderLifecycle::Releasing;
                }
                break;
            case RenderEventKind::FatalError:
                release_viewport_export_images(false);
                pending_viewport_export_ = {};
                if (!fatal_exit_pending_) {
                    fatal_exit_pending_ = true;
                    exit_code_ = 1;
                    fatal_error_message_ = "Fatal Vulkan rendering error:\n\n"
                        + (ev.message.empty() ? std::string("Device or swapchain failure.") : ev.message);
                }
                if (render_lifecycle_ != RenderLifecycle::SurfaceGone) {
                    render_lifecycle_ = RenderLifecycle::Releasing;
                }
                break;
            case RenderEventKind::NonFatalError:
                if (!closing_for_render_release_ && !fatal_exit_pending_ && !ev.message.empty()) {
                    set_notice("Vulkan present error: " + ev.message, true);
                }
                break;
            case RenderEventKind::ViewportCaptured:
                handle_viewport_captured_event(ev);
                break;
            case RenderEventKind::SurfaceReleased:
                release_viewport_export_images(false);
                pending_viewport_export_ = {};
                render_lifecycle_ = RenderLifecycle::SurfaceGone;
                break;
        }
    }

    if (render_lifecycle_ == RenderLifecycle::SurfaceGone) {
        if (closing_for_render_release_) {
            if (!exiting_message_loop_) {
                destroy_window_once();
            }
            return;
        }
        if (fatal_exit_pending_ && !fatal_dialog_handled_) {
            // Let any already-accepted async saves finish and acknowledge their results (and
            // capture any save failures to surface to the user) before destroying the window.
            if (!is_any_modal_open() && (has_unacknowledged_saves() || file_worker_.has_pending_saves())) {
                drain_file_work_results();
                if (fatal_dialog_handled_) {
                    return;
                }
            }
            if (is_any_modal_open() || has_unacknowledged_saves() || file_worker_.has_pending_saves()) {
                pending_fatal_finalize_ = true;
            } else if (!exiting_message_loop_) {
                pending_fatal_finalize_ = false;
                handle_fatal_render_after_surface_gone();
            }
            return;
        }
    }

    if (pending_fatal_finalize_
        && !is_any_modal_open()
        && !has_unacknowledged_saves()
        && !file_worker_.has_pending_saves()
        && render_lifecycle_ == RenderLifecycle::SurfaceGone
        && !fatal_dialog_handled_
        && !exiting_message_loop_) {
        pending_fatal_finalize_ = false;
        handle_fatal_render_after_surface_gone();
    }
}

void Win32App::handle_viewport_captured_event(RenderEvent& ev) {
    if (!pending_viewport_export_.active
        || ev.capture_request_id != pending_viewport_export_.capture_request_id) {
        return;
    }
    release_viewport_export_images();
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        pending_viewport_export_ = {};
        refresh_io_status();
        return;
    }
    if (!ev.capture_ok || ev.capture_width == 0u || ev.capture_height == 0u || ev.capture_bgra_pixels.empty()) {
        pending_viewport_export_ = {};
        set_notice(ev.message.empty() ? "Failed capturing viewport image." : ev.message, true);
        refresh_io_status();
        return;
    }

    uint64_t fw_req = 0u;
    if (pending_viewport_export_.target == PendingViewportExport::Target::File) {
        fw_req = file_worker_.enqueue_save_viewport_png(
            pending_viewport_export_.output_path,
            ev.capture_width,
            ev.capture_height,
            std::move(ev.capture_bgra_pixels)
        );
    } else if (pending_viewport_export_.target == PendingViewportExport::Target::Clipboard) {
        fw_req = file_worker_.enqueue_encode_viewport_clipboard(
            ev.capture_width,
            ev.capture_height,
            std::move(ev.capture_bgra_pixels)
        );
    }

    if (fw_req == 0u) {
        pending_viewport_export_ = {};
        set_notice("Could not schedule PNG encoding (application is shutting down).", true);
    } else {
        pending_viewport_export_.file_work_request_id = fw_req;
    }
    refresh_io_status();
}

void Win32App::handle_fatal_render_after_surface_gone() {
    if (fatal_dialog_handled_) {
        return;
    }
    fatal_dialog_handled_ = true;
    closing_for_render_release_ = true;
    node_docs_.destroy();
    authoring_panel_.destroy();

    for (const UnreportedSaveFailure& f : unrendered_save_failures_) {
        if (std::find(fatal_save_failures_.begin(), fatal_save_failures_.end(), f.message)
            == fatal_save_failures_.end()) {
            fatal_save_failures_.push_back(f.message);
        }
    }
    unrendered_save_failures_.clear();

    std::string msg = fatal_error_message_.empty()
        ? std::string("Fatal Vulkan rendering error.")
        : fatal_error_message_;
    if (!fatal_save_failures_.empty()) {
        msg += "\n\nWARNING: One or more file saves FAILED before shutdown:\n";
        for (const std::string& serr : fatal_save_failures_) {
            msg += "  - " + serr + "\n";
        }
    }
    const std::wstring werr = utf8_to_wide(msg);
    ::OutputDebugStringW((werr + L"\n").c_str());
    std::fprintf(stderr, "%s\n", msg.c_str());

    // Safe to present a modal error box ONLY now that Vulkan surface/WSI is completely released
    // and every already-accepted durable save has been drained and acknowledged.
    // Preserve hidden show_cmd (SW_HIDE) behavior by avoiding a blocking modal popup when hidden.
    if (show_cmd_ != SW_HIDE && !exiting_message_loop_) {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        ::MessageBoxW(hwnd_, werr.c_str(), L"chaiNNer", MB_ICONERROR);
    }

    destroy_window_once();
}

// ---------------------------------------------------------------------------
// Editor Actions (File, Edit, Chain, View & Preview)
// ---------------------------------------------------------------------------

void Win32App::action_new() {
    begin_document_transition(PendingAfterSave::Kind::NewDocument);
}

void Win32App::action_open_dialog() {
    begin_document_transition(PendingAfterSave::Kind::OpenDialog);
}

void Win32App::action_open_recent(size_t index) {
    const auto entry = recent_files_.entry_at(index);
    if (!entry.has_value()) {
        return;
    }
    if (hwnd_ && ::IsIconic(hwnd_)) {
        ::ShowWindow(hwnd_, SW_RESTORE);
    }
    begin_document_transition(PendingAfterSave::Kind::OpenPath, *entry);
}

void Win32App::action_clear_recent() {
    if (!get_settings_recent_files(settings_).empty()) {
        clear_recent_files();
        set_notice("Cleared recently opened chains.", false);
    }
}

void Win32App::action_open_example() {
    begin_document_transition(PendingAfterSave::Kind::OpenExample);
}

void Win32App::action_save() {
    (void)enqueue_save_current(false);
}

void Win32App::action_save_as() {
    (void)enqueue_save_current(true);
}

void Win32App::action_export_for_sharing() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    if (!inline_node_editor_.finish_for_snapshot(*this)) return;
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    const auto& env = controller_.store().envelope();
    if (!env.can_edit_and_save()) {
        set_notice(
            env.read_only_reason.empty() ? "This chain is view-only and cannot be exported." : env.read_only_reason,
            true
        );
        return;
    }

    const auto picked = prompt_save_as_path(/*for_export_sharing=*/true);
    if (!picked.has_value()) {
        return;
    }

    const SaveSelectionState selection{chrome_.selected_edge_ids()};
    ChnSnapshotCaptureResult cap = capture_export_for_sharing_snapshot(
        controller_.store(),
        controller_.viewport(),
        editor_catalog(),
        &selection
    );
    if (!cap.ok) {
        set_notice(cap.error, true);
        return;
    }

    // doc_id = 0 marks a standalone export snapshot that never mutates document identity/dirty state.
    const uint64_t req_id = file_worker_.enqueue_save(
        *picked,
        0u,
        0u,
        false,
        std::move(cap.snapshot)
    );
    if (req_id == 0u) {
        set_notice("Could not schedule export (application is shutting down).", true);
        return;
    }
    outstanding_save_req_ids_.push_back(req_id);
    export_save_req_ids_.push_back(req_id);
    chrome_.io_status = "Exporting " + path_to_utf8(picked->filename()) + "...";
}

void Win32App::action_export_viewport(bool to_clipboard) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || maximized_preview_ || is_any_modal_open()) {
        return;
    }
    if (pending_viewport_export_.active) {
        set_notice("A viewport export is already in progress.", false);
        return;
    }
    if (render_lifecycle_ != RenderLifecycle::Ready) {
        set_notice("Renderer is not ready to export the viewport yet.", true);
        return;
    }
    if (!inline_node_editor_.finish_for_command(*this)) {
        return;
    }
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    const uint64_t document_id = controller_.store().document_id();
    const GraphSceneGeometry& initial_geom = synced_scene_geometry();
    if (controller_.store().nodes().empty() || initial_geom.empty()) {
        set_notice("Cannot export viewport because there are no nodes.", false);
        return;
    }

    constexpr uint32_t kMaxExportDimension = 16384u;
    constexpr uint64_t kMaxExportBytes = 256ULL * 1024ULL * 1024ULL;

    auto compute_export_bounds = [&](
        const GraphSceneGeometry& g,
        double& out_padded_x,
        double& out_padded_y,
        uint32_t& out_w,
        uint32_t& out_h,
        std::string& out_err
    ) -> bool {
        if (g.empty()) {
            out_err = "Cannot export viewport because there are no nodes.";
            return false;
        }
        const double pad = settings_.viewport_export_padding;
        const auto [min_x, min_y, max_x, max_y] = viewport_export_graph_bounds(g);
        out_padded_x = min_x - pad;
        out_padded_y = min_y - pad;
        const double padded_w = (max_x - min_x) + pad * 2.0;
        const double padded_h = (max_y - min_y) + pad * 2.0;
        if (!std::isfinite(out_padded_x) || !std::isfinite(out_padded_y)
            || !std::isfinite(padded_w) || !std::isfinite(padded_h)
            || padded_w <= 0.0 || padded_h <= 0.0) {
            out_err = "Cannot export viewport: node bounds are invalid.";
            return false;
        }
        const double cw = std::max(1.0, std::ceil(padded_w));
        const double ch = std::max(1.0, std::ceil(padded_h));
        if (cw > static_cast<double>(kMaxExportDimension) || ch > static_cast<double>(kMaxExportDimension)) {
            out_err = "Cannot export viewport: graph span ("
                + std::to_string(static_cast<long long>(cw)) + "x"
                + std::to_string(static_cast<long long>(ch))
                + " px) exceeds the 16384 px export limit.";
            return false;
        }
        out_w = static_cast<uint32_t>(cw);
        out_h = static_cast<uint32_t>(ch);
        const uint64_t bytes = static_cast<uint64_t>(out_w) * static_cast<uint64_t>(out_h) * 4ULL;
        if (bytes == 0u || bytes > kMaxExportBytes) {
            out_err = "Cannot export viewport: image size ("
                + std::to_string(out_w) + "x" + std::to_string(out_h)
                + ") exceeds the 256 MiB export memory limit.";
            return false;
        }
        return true;
    };

    double padded_x = 0.0;
    double padded_y = 0.0;
    uint32_t export_w = 0u;
    uint32_t export_h = 0u;
    std::string bounds_err;
    if (!compute_export_bounds(initial_geom, padded_x, padded_y, export_w, export_h, bounds_err)) {
        set_notice(bounds_err, true);
        return;
    }

    std::filesystem::path output_path;
    if (!to_clipboard) {
        const auto picked = prompt_export_viewport_png_path();
        if (!picked.has_value()) {
            return;
        }
        output_path = *picked;
    }

    // Re-sync geometry after any modal Save As dialog and re-verify export bounds.
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    if (controller_.store().document_id() != document_id) {
        set_notice("The open chain changed before export. Export again.", true);
        return;
    }
    const GraphSceneGeometry& geom = synced_scene_geometry();
    if (controller_.store().nodes().empty() || geom.empty()) {
        set_notice("Cannot export viewport because there are no nodes.", false);
        return;
    }
    if (!compute_export_bounds(geom, padded_x, padded_y, export_w, export_h, bounds_err)) {
        set_notice(bounds_err, true);
        return;
    }

    using preview::InlinePreviewExport;
    const Viewport export_viewport{-padded_x, -padded_y, 1.0};
    const preview::PaneRect export_bounds{0.0f, 0.0f, static_cast<float>(export_w), static_cast<float>(export_h)};
    std::vector<InlineCard> cards;
    collect_inline_cards(geom, export_viewport, export_bounds, false, cards);
    auto requests = inline_requests_;
    const auto reserve_image = [&](const InlineCard& card, int output, uint32_t contain_in_slot) -> uint32_t {
        auto slot = std::find_if(requests.begin() + 1, requests.end(), [&](const auto& request) {
            return request.node_id == card.node_id && request.output_id == output;
        });
        if (slot == requests.end()) {
            slot = std::find_if(requests.begin() + 1, requests.end(),
                [](const auto& request) { return request.node_id.empty(); });
        }
        if (slot == requests.end() && requests.size() < preview::kMaxInlinePreviewTextureSlots) {
            requests.emplace_back();
            slot = requests.end() - 1;
        }
        if (slot == requests.end()) {
            slot = std::find_if(requests.begin() + 1, requests.end(),
                [](const auto& request) { return !request.visible; });
        }
        if (slot == requests.end()) return 0u;
        *slot = {card.node_id, output, card.layout.pane.width(), true, InlinePreviewExport::Loading, contain_in_slot};
        return static_cast<uint32_t>(slot - requests.begin());
    };
    for (const auto& card : cards) {
        const auto slot_a = reserve_image(card, card.primary, 0u);
        if (!slot_a || (card.secondary && !reserve_image(card, *card.secondary, slot_a))) {
            set_notice("The exported chain has more image previews than the renderer can retain.", true);
            return;
        }
    }

    const auto& store = controller_.store();
    inline_requests_ = std::move(requests);
    pending_viewport_export_.active = true;
    pending_viewport_export_.target = to_clipboard
        ? PendingViewportExport::Target::Clipboard : PendingViewportExport::Target::File;
    pending_viewport_export_.document_id = store.document_id();
    pending_viewport_export_.graph_state = store.current_state_token();
    pending_viewport_export_.geometry_revision = store.geometry_revision();
    pending_viewport_export_.preview_revision = image_inventory_revision_;
    pending_viewport_export_.catalog_revision = editor_catalog_rev_;
    pending_viewport_export_.seek_videos_revision = chrome_.seek_layout_revision();
    pending_viewport_export_.seek_labels_revision = chrome_.seek_labels_revision();
    pending_viewport_export_.progress_layout_revision = geom.progress_layout_revision();
    pending_viewport_export_.graph_bounds = viewport_export_graph_bounds(geom);
    pending_viewport_export_.width = export_w;
    pending_viewport_export_.height = export_h;
    pending_viewport_export_.left = padded_x;
    pending_viewport_export_.top = padded_y;
    pending_viewport_export_.output_path = std::move(output_path);
    force_present_ = true;
    refresh_io_status();
    service_viewport_export();
}

void Win32App::service_viewport_export() {
    const auto& pending = pending_viewport_export_;
    if (!pending.active || pending.capture_request_id != 0u || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) return;
    // The export paints the normal header. The editor posts a retry on close.
    if (!chrome_.renaming_header_id().empty()) return;
    const auto& geom = synced_scene_geometry();
    const auto& store = controller_.store();
    if (store.document_id() != pending.document_id || store.current_state_token() != pending.graph_state
        || store.geometry_revision() != pending.geometry_revision || editor_catalog_rev_ != pending.catalog_revision
        || image_inventory_revision_ != pending.preview_revision
        || chrome_.seek_layout_revision() != pending.seek_videos_revision
        || chrome_.seek_labels_revision() != pending.seek_labels_revision
        || geom.progress_layout_revision() != pending.progress_layout_revision
        || viewport_export_graph_bounds(geom) != pending.graph_bounds
        || comparison_split_draft_) {
        fail_viewport_export("The chain or its previews changed before capture. Export again.");
        return;
    }
    refresh_inline_preview_textures();
    using preview::InlinePreviewExport;
    bool waiting = false;
    bool unavailable = false;
    for (size_t slot = 1u; slot < inline_requests_.size(); ++slot) {
        if (inline_requests_[slot].export_state != InlinePreviewExport::Loading) continue;
        const auto& image = inline_frames_[slot];
        waiting |= image.loading;
        unavailable |= !image.texture.valid;
    }
    if (waiting) return;
    if (unavailable) {
        fail_viewport_export("Could not retrieve an image preview for the export.");
        return;
    }

    const auto export_w = pending.width;
    const auto export_h = pending.height;
    const auto padded_x = pending.left;
    const auto padded_y = pending.top;
    ExecutionSnapshot export_exec = cached_exec_snap_;
    export_exec.last_error.clear();
    const auto export_time = std::chrono::steady_clock::now();

    const auto backdrop = preview_host_.display_info().backdrop;
    const auto export_slot = [&](const InlineCard& card, int output) {
        for (uint32_t i = 1u; i < inline_requests_.size() && i < inline_frames_.size(); ++i) {
            const auto& request = inline_requests_[i];
            if (request.export_state == InlinePreviewExport::Loading
                && request.node_id == card.node_id && request.output_id == output) return i;
        }
        return 0u;
    };
    const uint32_t tile_max = std::clamp<uint32_t>(max_gpu_texture_dimension_, 512u, 4096u);
    ViewportCaptureRequest req{};
    req.request_id = next_viewport_capture_id_++;
    req.total_width = export_w;
    req.total_height = export_h;

    for (uint32_t ty = 0u; ty < export_h; ty += tile_max) {
        const uint32_t th = std::min(tile_max, export_h - ty);
        for (uint32_t tx = 0u; tx < export_w; tx += tile_max) {
            const uint32_t tw = std::min(tile_max, export_w - tx);

            // Exact 1 pixel per graph unit (stock nodeScreenshot.ts parity), leaving live viewport untouched.
            const Viewport tile_vp{
                -(padded_x + static_cast<double>(tx)),
                -(padded_y + static_cast<double>(ty)),
                1.0
            };
            const preview::PaneRect tile_bounds{0.0f, 0.0f, static_cast<float>(tw), static_cast<float>(th)};

            UiChromeState export_chrome{};
            export_chrome.canvas_bounds = tile_bounds;
            export_chrome.dpi_scale = 1.0f;
            export_chrome.hide_canvas_controls = true;
            export_chrome.inline_invalid_number = chrome_.inline_invalid_number;
            export_chrome.inline_number_drafts = chrome_.inline_number_drafts;

            export_chrome.theme = chrome_.theme;
            export_chrome.animate_chain = chrome_.animate_chain;
            export_chrome.animation_phase = chrome_.animation_phase;
            export_chrome.node_timing_current = cached_exec_snap_.document_revision == preview_host_.document_revision();
            export_chrome.node_spinner_step = chrome_.node_spinner_step;
            export_chrome.individual_output_sources = chrome_.individual_output_sources;
            export_chrome.model_data_unavailable = chrome_.model_data_unavailable;
            export_chrome.image_unavailable = chrome_.image_unavailable;
            export_chrome.image_outdated = chrome_.image_outdated;
            export_chrome.optional_input_label = chrome_.optional_input_label;
            export_chrome.file_input_placeholder = chrome_.file_input_placeholder;
            export_chrome.directory_input_placeholder = chrome_.directory_input_placeholder;
            export_chrome.node_progress_eta = chrome_.node_progress_eta;
            export_chrome.node_progress_paused = chrome_.node_progress_paused;
            export_chrome.node_progress_finished = chrome_.node_progress_finished;
            export_chrome.ui_language = chrome_.ui_language;
            export_chrome.progress_sample_time = export_time;
            export_chrome.set_seek_labels(chrome_.seek_labels());
            export_chrome.replace_seek_videos(chrome_.seek_videos());
            export_chrome.node_footer_times = chrome_.node_footer_times;
            std::vector<InlineCard> capture_cards;
            collect_inline_cards(geom, tile_vp, tile_bounds, false, capture_cards);
            for (auto& card : capture_cards) {
                card.slot_a = export_slot(card, card.primary);
                if (card.secondary) card.slot_b = export_slot(card, *card.secondary);
                if (card.slot_a == 0u || (card.secondary && card.slot_b == 0u)) {
                    fail_viewport_export("An image preview changed before capture. Export again.");
                    return;
                }
                const auto& a = inline_frames_[card.slot_a];
                card.picture = contain_preview(card.layout.pane, a.source_width, a.source_height, 1.0f);
                export_chrome.inline_previews.push_back(card_preview_visual(
                    card, card.layout.pane, tile_bounds, backdrop, true, 1.0f, 1.0f, /*allow_provisional=*/false));
            }

            FrameScene tile_scene = build_frame_scene(
                geom,
                controller_.store(),
                tile_vp,
                editor_catalog(),
                export_exec,
                export_chrome,
                font_atlas_,
                tw,
                th
            );

            OffscreenCaptureTile tile{};
            tile.dst_x = tx;
            tile.dst_y = ty;
            tile.width = tw;
            tile.height = th;
            tile.scene = std::move(tile_scene);
            req.tiles.push_back(std::move(tile));
        }
    }

    refresh_inline_image_inventory();
    if (image_inventory_revision_ != pending.preview_revision) {
        fail_viewport_export("An image preview changed before capture. Export again.");
        return;
    }
    if (has_preview_updates(pending_render_preview_updates_)) {
        render_worker_.submit_preview_updates(std::exchange(pending_render_preview_updates_, {}));
    }

    const uint64_t cap_id = req.request_id;
    if (!render_worker_.submit_viewport_capture(std::move(req))) {
        fail_viewport_export("Could not schedule viewport export capture.");
        return;
    }

    for (auto& request : inline_requests_)
        if (request.export_state == InlinePreviewExport::Loading) request.export_state = InlinePreviewExport::Capturing;
    pending_viewport_export_.capture_request_id = cap_id;
}

void Win32App::release_viewport_export_images(bool renderer_available) {
    if (!pending_viewport_export_.active) return;
    using preview::InlinePreviewExport;
    if (renderer_available && pending_viewport_export_.capture_request_id != 0u) refresh_inline_preview_textures();
    for (uint32_t slot = 1u; slot < inline_requests_.size(); ++slot) {
        auto& request = inline_requests_[slot];
        if (request.export_state == InlinePreviewExport::None) continue;
        // A document or run reset can clear the host's metadata while the GPU
        // generation stays pinned for the submitted capture.
        if (renderer_available && request.export_state == InlinePreviewExport::Capturing
            && !inline_frames_[slot].texture.valid) {
            const auto generation = ++next_inline_texture_generation_;
            inline_texture_generations_[slot] = generation;
            queue_preview_texture_update(slot, {PreviewTextureOpKind::Clear, generation, {}});
        }
        request.export_state = InlinePreviewExport::None;
        request.visible = false;
    }
    if (renderer_available && has_preview_updates(pending_render_preview_updates_)) {
        render_worker_.submit_preview_updates(std::exchange(pending_render_preview_updates_, {}));
    }
    force_present_ = true;
}

void Win32App::fail_viewport_export(std::string message) {
    release_viewport_export_images();
    pending_viewport_export_ = {};
    set_notice(std::move(message), true);
    refresh_io_status();
}

namespace {

void clear_history_node_selection(GraphController& controller) {
    // Stock history restores the graph with nodes deselected. Keep wire selection independent.
    GraphCommand deselect;
    deselect.type = GraphCommand::Type::SelectNodes;
    controller.dispatch(deselect, /*record_undo=*/false);
}

}  // namespace

void Win32App::action_undo() {
    if (!controller_.store().envelope().can_edit_and_save()) {
        return;
    }
    if (!inline_node_editor_.finish_for_snapshot(*this, false)) return;
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    const bool reapplying_checkpoint = !controller_.store().can_undo();
    std::vector<std::string> restored_edges;
    if (controller_.undo(&restored_edges)) {
        clear_history_node_selection(controller_);
        if (reapplying_checkpoint && edge_selection_checkpoint_token_ == controller_.store().current_state_token()) {
            set_selected_edges(edge_selection_checkpoint_);
        } else if (!restored_edges.empty()) {
            const auto selected = chrome_.selected_edge_ids();
            restored_edges.insert(restored_edges.end(), selected.begin(), selected.end());
            set_selected_edges(std::move(restored_edges));
        }
        on_graph_mutated(true);
    }
}

void Win32App::action_redo() {
    if (!controller_.store().envelope().can_edit_and_save()) {
        return;
    }
    if (!inline_node_editor_.finish_for_snapshot(*this, false)) return;
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    const bool reapplying_checkpoint = !controller_.store().can_redo();
    if (controller_.redo()) {
        clear_history_node_selection(controller_);
        if (reapplying_checkpoint && edge_selection_checkpoint_token_ == controller_.store().current_state_token()) {
            set_selected_edges(edge_selection_checkpoint_);
        }
        on_graph_mutated(true);
    }
}

void Win32App::set_selected_edges(std::vector<std::string> ids) {
    const uint64_t prev_rev = chrome_.edge_selection_revision();
    chrome_.set_selected_edges(std::move(ids));
    if (chrome_.edge_selection_revision() != prev_rev) {
        controller_.mark_edges_selection_touched(chrome_.selected_edge_ids());
    }
}

void Win32App::record_edge_selection_checkpoint() {
    // Selection changes, including repeating a connection, leave the last history state intact.
    const uint64_t token = controller_.store().current_state_token();
    if (token == edge_selection_checkpoint_token_ || controller_.has_active_move_gesture()) return;
    const auto selected = chrome_.selected_edge_ids();
    edge_selection_checkpoint_.assign(selected.begin(), selected.end());
    edge_selection_checkpoint_token_ = token;
}

void Win32App::action_select_all() {
    const auto& nodes = controller_.store().nodes();
    if (nodes.empty()) return;
    const auto& edges = controller_.store().edges();
    std::vector<std::string> all_edges;
    all_edges.reserve(edges.size());
    for (const auto& edge : edges) all_edges.push_back(edge.id);
    set_selected_edges(std::move(all_edges));
    std::vector<std::string> all_ids;
    all_ids.reserve(nodes.size());
    for (const auto& n : nodes) {
        all_ids.push_back(n.id);
    }
    GraphCommand sel_cmd;
    sel_cmd.type = GraphCommand::Type::SelectNodes;
    sel_cmd.old_selection = controller_.store().selected_node_ids();
    sel_cmd.new_selection = std::move(all_ids);
    if (controller_.dispatch(sel_cmd)) {
        if (preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog())) {
            poll_preview_updates_for_render();
            update_preview_pane_layout();
        }
        sync_authoring_panel_if_visible();
    }
}

void Win32App::action_copy() {
    copy_nodes(controller_.store().selected_node_ids());
}

void Win32App::copy_nodes(const std::vector<std::string>& selected) {
    // Copy works even on view-only documents; empty selection leaves OS clipboard untouched.
    if (selected.empty()) return;
    const ClipboardExportResult exp = export_subgraph_to_clipboard(controller_.store(), selected, false);
    if (!exp.ok) {
        if (!exp.error.empty()) {
            set_notice(exp.error, true);
        }
        return;
    }
    if (!write_chain_to_win32_clipboard(hwnd_, exp.json)) {
        set_notice("Could not write selected nodes to the clipboard.", true);
        return;
    }
    set_notice("Copied " + std::to_string(exp.node_count) + (exp.node_count == 1u ? " node." : " nodes."), false);
}

void Win32App::action_cut() {
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    const auto selected = controller_.store().selected_node_ids();
    if (selected.empty()) return;

    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    // Validate editability, migration eligibility, byte/NUL caps, and full native-Paste invertibility
    // BEFORE touching the OS clipboard or deleting any nodes.
    const ClipboardExportResult exp = export_subgraph_to_clipboard(controller_.store(), selected, true);
    if (!exp.ok || !exp.invertible_for_cut) {
        const std::string& msg = !exp.cut_refusal_reason.empty()
            ? exp.cut_refusal_reason
            : (!exp.error.empty()
                ? exp.error
                : std::string("Selected nodes cannot be cut safely without data loss; nothing was removed."));
        set_notice(msg, true);
        return;
    }

    // Allocate, populate, and verify OpenClipboard / EmptyClipboard / SetClipboardData ALL succeed
    // BEFORE removing nodes; allocation/validation failures preserve existing OS clipboard data.
    if (!write_chain_to_win32_clipboard(hwnd_, exp.json)) {
        set_notice("Could not write selected nodes to the clipboard; nothing was removed.", true);
        return;
    }

    const AuthoringApplyResult res = controller_.apply_authoring(
        AuthoringEdit::make_delete_nodes(selected),
        editor_catalog(),
        true
    );
    if (!res.ok) {
        set_notice(res.error.empty() ? "Could not cut selected nodes." : res.error, true);
        return;
    }
    if (res.changed) {
        chrome_.clear_edge_selection();
        on_graph_mutated(true);
        set_notice("Cut " + std::to_string(exp.node_count) + (exp.node_count == 1u ? " node." : " nodes."), false);
    }
}

void Win32App::action_paste(std::optional<std::pair<double, double>> target_world_pos) {
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    const DWORD sequence = ::GetClipboardSequenceNumber();
    const bool chain_offered = is_chain_clipboard_available();
    const auto payload = chain_offered ? read_chain_from_win32_clipboard(hwnd_) : std::nullopt;
    if (!payload.has_value()) {
        if (!chain_offered && is_clipboard_image_available()) {
            (void)file_worker_.enqueue_paste_clipboard_image(
                sequence, chain_clipboard_format(), controller_.store().document_id()
            );
        }
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    ClipboardPastePlacement placement;
    placement.target_world_pos = target_world_pos;
    if (!target_world_pos) placement.offset = stock_copy_offset();

    // Single-parse paste directly onto GraphStore without copying or retaining the clipboard payload.
    AuthoringApplyResult res = controller_.paste_clipboard_chain(
        *payload,
        placement,
        true,
        true,
        {},
        &editor_catalog(),
        offline_catalog_complete_
    );
    if (!res.ok) {
        set_notice(res.error.empty() ? "Clipboard does not contain a valid chain." : res.error, false);
        return;
    }
    if (res.changed) {
        set_selected_edges(std::move(res.created_edge_ids));
        on_graph_mutated(true);
        const size_t n = res.created_node_ids.size();
        set_notice("Pasted " + std::to_string(n) + (n == 1u ? " node." : " nodes."), false);
    }
    std::vector<DocumentOpenWarning> alerts;
    for (auto& warning : res.clipboard_warnings) {
        switch (warning.kind) {
            case DocumentOpenWarningKind::UnknownNodes:
                warning.kind = DocumentOpenWarningKind::ClipboardUnknownNodes;
                alerts.push_back(std::move(warning));
                break;
            case DocumentOpenWarningKind::InvalidConnections:
                ::OutputDebugStringW((L"Pasted " + std::to_wstring(warning.count)
                    + L" connection(s) that do not fit their nodes.\n").c_str());
                break;
            case DocumentOpenWarningKind::InvalidInputs:
                ::OutputDebugStringW((L"Pasted value(s) that their inputs cannot take:\n"
                    + utf8_to_wide(warning.details) + L"\n").c_str());
                break;
            default:
                break;
        }
    }
    enqueue_document_warnings(std::move(alerts));
}

void Win32App::action_duplicate(
    bool include_inbound_edges, std::optional<std::vector<std::string>> node_ids
) {
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    auto selected = node_ids ? std::move(*node_ids) : controller_.store().selected_node_ids();
    if (selected.empty()) return;

    const auto [offset_x, offset_y] = stock_copy_offset();
    const AuthoringApplyResult res = controller_.apply_authoring(
        AuthoringEdit::make_duplicate_nodes(
            std::move(selected),
            include_inbound_edges,
            offset_x,
            offset_y,
            true
        ),
        editor_catalog(),
        true
    );
    if (!res.ok) {
        set_notice(res.error.empty() ? "Could not duplicate selected nodes." : res.error, true);
        return;
    }
    if (res.changed) {
        chrome_.clear_edge_selection();
        on_graph_mutated(true);
    }
}

void Win32App::action_format_chain() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (!inline_node_editor_.finish_for_command(*this)) return;
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (controller_.store().nodes().empty()) {
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    cancel_format_chain();
    const auto& geometry = synced_scene_geometry();
    format_chain_pending_ = format_chain_worker_.request(hwnd_, controller_.store(), geometry, format_chain_identity());
    if (!format_chain_pending_) set_notice("Could not start formatting chain.", true);
}

FormatChainIdentity Win32App::format_chain_identity() const noexcept {
    const auto& store = controller_.store();
    const double grid = settings_.snap_to_grid ? static_cast<double>(settings_.snap_to_grid_amount) : 0.0;
    return {store.document_id(), store.current_state_token(), store.geometry_revision(), editor_catalog_rev_, grid};
}

void Win32App::cancel_format_chain() {
    if (!format_chain_pending_) return;
    format_chain_worker_.cancel();
    format_chain_pending_ = false;
}

void Win32App::finish_format_chain() {
    if (!format_chain_pending_) return;
    auto result = format_chain_worker_.take_completed();
    if (!result) return;
    format_chain_pending_ = false;
    const auto& store = controller_.store();
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || closing_after_saves_ || pending_after_save_.kind != PendingAfterSave::Kind::None
        || !store.envelope().can_edit_and_save() || result->identity != format_chain_identity()
        || widget_resize_ || drag_mode_ == DragMode::ResizeNote || controller_.has_active_move_gesture()) {
        return;
    }
    if (result->failed) {
        set_notice("Could not format chain.", true);
        return;
    }
    if (!FormatChainWorker::same_node_sizes(store, synced_scene_geometry(), result->sizes)) return;
    if (result->moves.empty()) {
        set_notice("Chain is already formatted.", false);
        return;
    }

    GraphCommand cmd;
    cmd.type = GraphCommand::Type::MoveNodes;
    cmd.moves = std::move(result->moves);
    if (controller_.dispatch(cmd, true)) {
        on_graph_mutated(false);
        set_notice("Formatted chain.", false);
    }
}

void Win32App::action_delete_selected() {
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (chrome_.canvas_interaction_locked && !controller_.store().has_selection()) return;
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    if (auto edit = AuthoringEdit::make_delete_selection(controller_.store(), chrome_.selected_edge_ids())) {
        AuthoringAction act;
        act.kind = AuthoringAction::Kind::ApplyEdit;
        act.edit = std::move(*edit);
        dispatch_authoring_actions({std::move(act)});
    }
}

void Win32App::action_toggle_lock_selected() {
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    std::vector<std::string> selected;
    for (const auto& id : controller_.store().selected_node_ids()) {
        if (const NodeRecord* n = controller_.store().find_node(id); n && !is_breakpoint_node(*n)) {
            selected.push_back(id);
        }
    }
    if (selected.empty()) return;
    const bool target_locked = compute_selection_lock_target(controller_.store(), selected);
    if (selected.size() == 1u) {
        const NodeRecord* node = controller_.store().find_node(selected[0]);
        if (!node || node->is_locked == target_locked) return;
        AuthoringAction act;
        act.kind = AuthoringAction::Kind::ApplyEdit;
        act.edit = AuthoringEdit::make_set_node_locked(node->id, target_locked);
        dispatch_authoring_actions({std::move(act)});
        return;
    }

    std::vector<AuthoringEdit> sub_edits;
    sub_edits.reserve(selected.size());
    for (const auto& id : selected) {
        if (const NodeRecord* n = controller_.store().find_node(id); n && n->is_locked != target_locked) {
            sub_edits.push_back(AuthoringEdit::make_set_node_locked(id, target_locked));
        }
    }
    if (!sub_edits.empty()) {
        AuthoringAction act;
        act.kind = AuthoringAction::Kind::ApplyEdit;
        act.edit = AuthoringEdit::make_batch(std::move(sub_edits));
        dispatch_authoring_actions({std::move(act)});
    }
}

void Win32App::action_run(std::optional<ScopedRunRequest> scoped) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    // Socket loss can precede process exit. An explicit Run can arrive before the stream retries.
    if (!scoped) backend_.refresh_owned_process_state();
    // The pointer can replace a waiting seek frame several times between backend updates.
    if (!scoped || scoped->preview_mode != BackendPreviewMode::InterimSeek
        || backend_.execution_revision() != cached_exec_snap_.revision
        || backend_.dependency_revision() != cached_dep_snap_.revision) {
        refresh_backend_state();
    }
    const ExecutionSnapshot& snap = cached_exec_snap_;
    if (scoped && scoped->seek_gesture != 0 && scoped->seek_gesture == failed_frame_seek_gesture_) return;

    if (cached_dep_snap_.mutation_in_progress) {
        pending_run_ = {};
        refresh_io_status();
        report_run_failure(scoped, "Cannot run chain while installing or uninstalling dependencies.");
        return;
    }
    const bool ongoing_preview = snap.exec_status == ExecutionStatus::Running && snap.frame_preview;
    if ((snap.exec_status == ExecutionStatus::Running && !ongoing_preview) || snap.exec_status == ExecutionStatus::Killing) {
        return;
    }
    const bool preview = scoped && scoped->frame_preview();
    if (preview && pending_run_.active && (!pending_run_.scoped || !pending_run_.scoped->frame_preview())) return;
    if (snap.lifecycle == BackendLifecycle::Ready && snap.exec_status == ExecutionStatus::Paused) {
        if (scoped) return;
        pending_run_ = {};
        refresh_io_status();
        backend_.request_resume();
        return;
    }

    if (!preview) clear_notices();

    auto refuse_run = [&](std::string msg) {
        pending_run_ = {};
        refresh_io_status();
        report_run_failure(scoped, std::move(msg));
    };
    // Validate document runnability and isolated config upfront before starting Python processes on cold idle.
    const auto& env = controller_.store().envelope();
    if (env.read_only) {
        refuse_run(env.read_only_reason.empty()
            ? "This chain is view-only and cannot be executed directly."
            : env.read_only_reason);
        return;
    }
    if (!env.can_run()) {
        refuse_run("This chain uses migration "
            + std::to_string(env.migration.value_or(0))
            + " (current is " + std::to_string(kCurrentMigration)
            + ") and must be migrated before running on the current backend.");
        return;
    }
    if (controller_.store().nodes().empty()) {
        refuse_run(translator_.translate("execution.noNodes", "There are no nodes to run."));
        return;
    }
    if (!isolated_settings_load_pending_ && !isolated_settings_error_.empty()) {
        refuse_run(isolated_settings_error_);
        return;
    }
    const bool flush_focused_edit = !scoped || !scoped->preserve_focused_edit;
    // Finishing a clean seek EDIT normally requests a preview. A full run only needs its value.
    const bool settle_seek_before_flush = !preview && flush_focused_edit && frame_seek_steps_
        && inline_node_editor_.seek_number_target_ && !inline_node_editor_.dirty_
        && frame_seek_steps_->node == inline_node_editor_.seek_number_target_->node;
    if (settle_seek_before_flush) finish_frame_seek_steps(FrameSeekFinish::CommitOnly);
    if (flush_focused_edit) {
        // A full Run snapshots a focused graph input without ending its edit session.
        const auto* number = inline_node_editor_.number_target();
        const bool keep_input_focus = !scoped && inline_node_editor_.owns_edit(::GetFocus())
            && !inline_node_editor_.rename_target_ && !inline_node_editor_.note_edit_
            && (inline_node_editor_.edit_kind_ == InputEditorKind::Text || (number && number->input >= 0));
        const bool snapshot_ready = keep_input_focus
            ? inline_node_editor_.flush(*this, /*snapshot=*/true)
            : inline_node_editor_.finish_for_snapshot(*this);
        if (!snapshot_ready) return;
    }
    if (!preview && !settle_seek_before_flush) finish_frame_seek_steps(FrameSeekFinish::CommitOnly);

    if (ongoing_preview) {
        queue_run_request(std::move(scoped));
        refresh_io_status();
        return;
    }

    if (snap.lifecycle == BackendLifecycle::Offline || snap.lifecycle == BackendLifecycle::Error) {
        const bool already_starting_same_rev = pending_run_.active && (snap.revision == pending_run_.armed_exec_rev);
        // One-click Run from cold idle: capture exact owning doc/state, start isolated backend
        // asynchronously off the UI thread, then dispatch with authoritative live /nodes once Ready.
        queue_run_request(std::move(scoped));

        if (!already_starting_same_rev && !is_live_catalog_pending()) {
            BackendLaunchOptions launch = startup_opts_.backend;
            launch.report_missing_as_error = true;
            start_backend(std::move(launch));
        }
        set_notice("Starting packaged backend for Run...", false);
        refresh_io_status();
        return;
    }

    if (snap.lifecycle == BackendLifecycle::Starting || snap.lifecycle == BackendLifecycle::LoadingNodes) {
        queue_run_request(std::move(scoped));
        set_notice("Waiting for backend startup to finish before running...", false);
        refresh_io_status();
        return;
    }

    if (is_waiting_for_run_prerequisites()) {
        queue_run_request(std::move(scoped));
        set_notice("Waiting for local catalog and settings to finish loading before running...", false);
        refresh_io_status();
        return;
    }

    pending_run_ = {};
    refresh_io_status();
    dispatch_backend_run(scoped);
}

void Win32App::action_pause() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    refresh_backend_state();
    if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready
        && cached_exec_snap_.owned_backend
        && cached_exec_snap_.exec_status == ExecutionStatus::Running
        && !cached_exec_snap_.frame_preview) {
        backend_.request_pause();
    }
}

void Win32App::action_pause_resume() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    refresh_backend_state();
    if (cached_exec_snap_.lifecycle != BackendLifecycle::Ready || !cached_exec_snap_.owned_backend
        || cached_exec_snap_.frame_preview) {
        return;
    }
    if (cached_exec_snap_.exec_status == ExecutionStatus::Running) {
        backend_.request_pause();
    } else if (cached_exec_snap_.exec_status == ExecutionStatus::Paused) {
        backend_.request_resume();
    }
}

void Win32App::action_stop() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    refresh_backend_state();

    if (pending_run_.active && (!pending_run_.scoped || !pending_run_.scoped->frame_preview())) {
        pending_run_ = {};
        set_notice("Canceled queued Run.", false);
        refresh_io_status();
    }

    const ExecutionSnapshot& snap = cached_exec_snap_;
    const bool active_full_run = snap.owned_backend
        && !snap.frame_preview
        && (snap.exec_status == ExecutionStatus::Running || snap.exec_status == ExecutionStatus::Paused);
    if (!active_full_run) {
        return;
    }

    refresh_inline_preview_textures();
    const uint64_t run_revision = backend_.active_run_revision();
    auto pending_preview = preview_host_.pending_inline_stop_handle(run_revision);
    if (!backend_.request_stop(run_revision, pending_preview)) {
        refresh_backend_state();
        return;
    }
    preview_host_.on_run_stopped(pending_preview);
    poll_preview_updates_for_render();
    update_preview_pane_layout();
    refresh_backend_state();
    force_present_ = true;
}

void Win32App::action_view_reload(bool force_reload) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    if (!inline_node_editor_.finish_for_command(*this)) {
        return;
    }
    refresh_backend_state();
    if (cached_dep_snap_.mutation_in_progress) {
        set_notice("Cannot reload while installing or uninstalling dependencies.", true);
        return;
    }
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);

    // Rebuild shared scene geometry, shell layout, menu styling, and reload local assets off-UI.
    scene_geometry_.clear();
    (void)synced_scene_geometry();

    if (const auto manifest_path = offline_catalog_path(startup_opts_.backend.exe_dir); !manifest_path.empty()) {
        offline_catalog_path_ = manifest_path;
        if (file_worker_.enqueue_load_offline_catalog(manifest_path) != 0) {
            offline_catalog_load_pending_ = true;
        }
    }
    if (const auto settings_path = isolated_settings_path(
            startup_opts_.backend.exe_dir, startup_opts_.backend.explicit_storage_dir);
        !settings_path.empty()) {
        flush_pending_settings_save();
        if (file_worker_.enqueue_load_isolated_settings(settings_path) != 0) {
            // Reload supersedes cache enables that have not committed.
            pending_cache_enables_.clear();
            isolated_settings_load_pending_ = true;
            settings_mutated_since_load_enqueue_ = false;
        }
    }

    if (force_reload) {
        clear_notices();
        pending_run_ = {};
        backend_.invalidate_run_correlation();
        preview_host_.clear_preview();
        preview_has_ready_image_ = false;
        preview_has_available_preview_ = false;
        (void)clear_provisional_dock_texture();
        (void)clear_provisional_inline_texture();
        preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog());
        poll_preview_updates_for_render();
        refresh_backend_state();
        if (cached_exec_snap_.owned_backend
            || (!startup_opts_.no_autostart_backend && show_cmd_ != SW_HIDE)) {
            BackendLaunchOptions launch = startup_opts_.backend;
            launch.report_missing_as_error = cached_exec_snap_.owned_backend;
            start_backend(std::move(launch));
        }
    } else if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready && cached_exec_snap_.owned_backend) {
        backend_.request_refresh_dependencies(/*include_packages_and_python=*/true);
    }

    update_shell_layout();
    update_window_title();
    sync_authoring_panel_if_visible();
    refresh_io_status();
    force_present_ = true;
    set_notice(
        force_reload
            ? "Force reloaded editor view, backend session, and local settings."
            : "Reloaded editor view, backend metadata, and local settings.",
        false
    );
}

void Win32App::action_fit_view() {
    stop_viewport_zoom_motion();
    pane_search_.dismiss(true);
    controller_.set_viewport(fit_canvas_viewport());
    set_canvas_scroll({});
}

bool Win32App::accepts_editor_zoom() const noexcept {
    if (settings_dialog_.is_open()) return settings_dialog_.accepts_editor_zoom();
    if (dependency_dialog_.is_open()) return dependency_dialog_.accepts_editor_zoom();
    if (filter_library_dialog_.is_open()) return true;
    return !in_modal_dialog_ && !authoring_panel_.is_modal_dialog_open();
}

bool Win32App::apply_editor_zoom_command(UINT command) {
    if (!is_editor_zoom_command(command) || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return false;
    }
    if (command == kStockCmdViewResetZoom) set_editor_zoom_level(0.0);
    else set_editor_zoom_level(editor_zoom_level_ + (command == kStockCmdViewZoomIn ? 0.5 : -0.5));
    return true;
}

void Win32App::set_editor_zoom_level(double level, bool remember) {
    level = clamp_editor_zoom_level(level);
    editor_zoom_initialized_ = true;
    if (level != editor_zoom_level_) {
        if (::GetCapture() == hwnd_) cancel_active_interaction(true, true);
        node_footer_input_.close_menu(*this);
        node_footer_input_.clear_hover(*this);
        set_preview_button_hover({});
        chrome_.hovered_canvas_control = CanvasControlAction::None;
        editor_zoom_level_ = level;
        renderer_zoom_factor_ = editor_zoom_factor(level);
        update_shell_layout();
        settings_dialog_.notify_editor_zoom(renderer_zoom_factor());
        dependency_dialog_.notify_editor_zoom(renderer_zoom_factor());
        filter_library_dialog_.notify_editor_zoom(renderer_zoom_factor());
        force_present_ = true;
        if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(true);
    }
    if (remember && !isolated_settings_load_pending_ && isolated_settings_error_.empty()) {
        set_settings_storage_value(kEditorZoomStorageKey, JsonValue(level));
    }
}

void Win32App::action_toggle_fullscreen() {
    if (!hwnd_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (preview_fullscreen_) {
        toggle_preview_fullscreen();
        return;
    }
    remember_main_window_size();
    changing_window_fullscreen_ = true;
    (void)toggle_window_fullscreen(hwnd_, detached_editor_menu_ ? nullptr : menu_handles_.bar, fullscreen_state_);
    changing_window_fullscreen_ = false;
    update_shell_layout();
    remember_main_window_size();
    sync_chakra_alert_owner_bounds(editor_alert_hwnd_);
    restore_chakra_alert_focus(editor_alert_hwnd_);
}

void Win32App::action_help_open_url(const wchar_t* url) {
    std::string err;
    if (!open_external_url(hwnd_, url, err) && !err.empty()) {
        set_notice(err, true);
    }
}

void Win32App::action_help_about() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (const HWND alert = editor_alert_hwnd_) {
        std::string err;
        {
            ScopedDisabledWindow disable_alert(alert);
            show_about_chainner_dialog(hwnd_, hinstance_, err);
        }
        restore_chakra_alert_focus(alert);
        if (!err.empty()) set_notice(std::move(err), true);
        return;
    }
    if (is_any_modal_open()) return;
    if (!inline_node_editor_.finish_for_command(*this)) return;
    pane_search_.dismiss();
    shell_.dismiss_popups();
    clear_socket_tooltip();
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    std::string err;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        show_about_chainner_dialog(hwnd_, hinstance_, err);
    }
    if (!err.empty()) {
        set_notice(err, true);
    }
}

void Win32App::present_help_alert(ChakraAlertKind kind, const ChakraAlertPage& page, std::string_view failure_notice) {
    pane_search_.dismiss();
    shell_.dismiss_popups();
    clear_socket_tooltip();
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    const auto keep_open = [this] {
        return !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_;
    };
    bool presented;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        presented = prompt_message_chakra_alert(hwnd_, hinstance_, resolved_theme_, renderer_zoom_factor(),
            editor_alert_window_changed(), page, kind, utf8_to_wide(translate("alert.button.ok", "OK")),
            utf8_to_wide(translate("alert.button.copyToClipboard", "Copy to Clipboard")), keep_open);
    }
    if (!presented && keep_open()) set_notice(std::string(failure_notice), true);
    force_present_ = true;
}

namespace {

// The update dialog's buttons (AppInfo.tsx), in its order; Close is the least destructive.
enum UpdateDialogButton : int {
    kUpdateButtonClose = 300,
    kUpdateButtonIgnore,
    kUpdateButtonReleasePage,
    kUpdateButtonUpdateNow,
    kUpdateButtonCancel,
};

std::wstring update_downloading_text(const I18nTranslator& translator, std::string_view title, int percentage) {
    return utf8_to_wide(translator.translate_format("header.updateDownloading",
        "Downloading {{version}}: {{percentage}} %. chaiNNer-C then closes, installs it and starts again.",
        {{"version", title}, {"percentage", std::to_string(percentage)}}));
}

HRESULT CALLBACK update_dialog_callback(HWND dialog, UINT notification, WPARAM wparam, LPARAM, LONG_PTR data) {
    return (*reinterpret_cast<const std::function<HRESULT(HWND, UINT, WPARAM)>*>(data))(dialog, notification, wparam);
}

} // namespace

void Win32App::action_help_check_for_updates() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    if (!inline_node_editor_.finish_for_command(*this)) return;
    if (!update_context_) {
        present_help_alert(ChakraAlertKind::Warning,
            stock_update_check_failure_page(translator_, "The program's file name cannot be read."),
            "Could not open the update check dialog.");
        return;
    }
    // Help > Check for Updates...: also for a release the user chose not to be shown again
    if (!update_check_running_) start_update_job(UpdateJob::ManualCheck);
}

void Win32App::start_update_job(UpdateJob job) {
    if (!update_context_ || !update_host_ || !hwnd_) return;
    std::optional<update::StagedUpdate> replaced;
    if (job == UpdateJob::Stage || job == UpdateJob::Discard) {
        // a release downloaded before is replaced by this one (main-window.ts download-update)
        replaced = std::exchange(staged_update_, std::nullopt);
        install_staged_update_at_relaunch_ = false;
        const std::lock_guard lock(update_jobs_->mutex);
        update_jobs_->staging = true;
        update_jobs_->cancel = false;
        update_jobs_->percentage = 0;
    } else if (job == UpdateJob::ManualCheck) {
        update_check_running_ = true;
    }
    const std::shared_ptr<UpdateJobs> jobs = update_jobs_;
    const HWND window = hwnd_;
    // the backend object outlives the job: an exit asks the job to stop and waits up to 5 s for it
    // (finish_update_at_exit), and an exited backend lists no processes
    auto run = [jobs, window, job, context = *update_context_, host = *update_host_, backend = &backend_,
                check_at_start = settings_.check_for_updates_on_startup, replaced = std::move(replaced)] {
        UpdateJobResult result;
        result.job = job;
        try {
            switch (job) {
                case UpdateJob::TakeResult:
                    result.installed = update::take_update_result(context.result);
                    break;
                case UpdateJob::AutomaticCheck:
                case UpdateJob::ManualCheck: {
                    const update::BuildStamp build = update::current_build_stamp(context.install);
                    result.development_build = update::is_development_build(build);
                    if (job == UpdateJob::ManualCheck || update::checks_at_start(check_at_start, build)) {
                        result.release = update::latest_update_if_available(*update::make_winhttp_source(), kAppVersion,
                            build);
                    }
                    break;
                }
                case UpdateJob::Discard:
                    update::discard_update(*replaced);
                    break;
                case UpdateJob::Stage: {
                    if (replaced) update::discard_update(*replaced);
                    // a program left open from the install (a preview viewer) would keep the installer
                    // waiting until it gives up: nothing is downloaded while one runs
                    update::refuse_update_while_programs_open(context.install, backend->owned_process_ids());
                    const std::filesystem::path downloads = known_downloads_folder();
                    if (downloads.empty()) throw std::runtime_error("Windows names no Downloads folder.");
                    result.staged = update::stage_update(context, host, *update::make_winhttp_source(), downloads,
                        [&jobs, window](double percentage) {
                            const int whole = static_cast<int>(std::floor(percentage));
                            if (jobs->percentage.exchange(whole) != whole) {
                                ::PostMessageW(window, kWmAppUpdateEvent, 0, 0);
                            }
                        },
                        jobs->cancel);
                    // again right before the restart that starts the installer, for one opened during the
                    // download: the restart is not done, and the staged update goes as for any restart
                    // that did not happen (discard_update_without_restart)
                    if (!jobs->cancel) update::refuse_update_while_programs_open(context.install, backend->owned_process_ids());
                    break;
                }
            }
        } catch (const std::exception& error) {
            result.error = error.what();
        }
        {
            const std::lock_guard lock(jobs->mutex);
            jobs->results.push_back(std::move(result));
            if (job == UpdateJob::Stage || job == UpdateJob::Discard) jobs->staging = false;
        }
        if (job == UpdateJob::Stage || job == UpdateJob::Discard) jobs->staging_done.notify_all();
        ::PostMessageW(window, kWmAppUpdateEvent, 0, 0);
    };
    try {
        // a check may wait on the network for 10 s: an exit does not wait for it
        std::thread(std::move(run)).detach();
    } catch (const std::system_error& error) {
        UpdateJobResult failed;
        failed.job = job;
        failed.error = std::string("The update's thread cannot be started: ") + error.what();
        const std::lock_guard lock(update_jobs_->mutex);
        update_jobs_->results.push_back(std::move(failed));
        if (job == UpdateJob::Stage || job == UpdateJob::Discard) update_jobs_->staging = false;
        ::PostMessageW(window, kWmAppUpdateEvent, 0, 0);
    }
}

void Win32App::on_update_window_ready() {
    if (update_window_ready_) return;
    update_window_ready_ = true;
    // the last update's result is reported once per start
    start_update_job(UpdateJob::TakeResult);
    // one automatic check per start, about 10 s after the window is ready; the job reads the setting
    // and the build, and a failure is logged, not shown or retried
    if (update_context_ && ::SetTimer(hwnd_, kTimerUpdateCheck, 10'000, nullptr) == 0) {
        write_app_log("Could not check for updates: no timer (Windows error " + std::to_string(::GetLastError()) + ").");
    }
}

void Win32App::drain_update_results() {
    std::deque<UpdateJobResult> results;
    {
        const std::lock_guard lock(update_jobs_->mutex);
        results.swap(update_jobs_->results);
    }
    if (update_dialog_hwnd_ && update_dialog_staging_ && update_release_) {
        const int percentage = update_jobs_->percentage.load();
        update_dialog_text_ = update_downloading_text(translator_, update::release_title(*update_release_, kAppVersion),
            percentage);
        ::SendMessageW(update_dialog_hwnd_, TDM_SET_ELEMENT_TEXT, TDE_CONTENT,
            reinterpret_cast<LPARAM>(update_dialog_text_.c_str()));
        ::SendMessageW(update_dialog_hwnd_, TDM_SET_PROGRESS_BAR_POS, static_cast<WPARAM>(percentage), 0);
    }
    for (UpdateJobResult& result : results) {
        switch (result.job) {
            case UpdateJob::TakeResult:
                if (result.error) {
                    // a result that cannot be read says nothing of the update: not a failed one
                    write_app_log(*result.error);
                    update_alerts_.emplace_back(ChakraAlertKind::Warning, ChakraAlertPage{
                        utf8_to_wide(translate("header.updateResultUnreadableTitle", "Update result not read")),
                        utf8_to_wide(translator_.translate_format("header.updateResultUnreadable",
                            "The last update's result could not be read. The log in {{folder}} says why.",
                            {{"folder", path_to_utf8(resolve_isolated_logs_dir(startup_opts_.backend.exe_dir,
                                startup_opts_.backend.explicit_storage_dir))}}))});
                } else if (const auto& installed = result.installed) {
                    update_alerts_.push_back(installed->ok
                        ? std::pair{ChakraAlertKind::Information, ChakraAlertPage{
                              utf8_to_wide(translate("header.updateInstalledTitle", "Updated")),
                              utf8_to_wide(translator_.translate_format("header.updateInstalled",
                                  "chaiNNer-C was updated to {{release}}.", {{"release", installed->release}}))}}
                        : std::pair{ChakraAlertKind::Warning, ChakraAlertPage{
                              utf8_to_wide(translate("header.updateFailedTitle", "Update not installed")),
                              utf8_to_wide(translator_.translate_format("header.updateInstallFailed",
                                  "The update to {{release}} could not be installed: {{message}} Its zip is kept at {{zip}}.",
                                  {{"release", installed->release}, {"message", installed->message},
                                   {"zip", installed->zip}}))}});
                }
                break;
            case UpdateJob::AutomaticCheck:
                if (result.error) {
                    write_app_log("Could not check for updates: " + *result.error);
                } else if (result.release && !update_dialog_hwnd_) {
                    // the dialog a Help menu check opened already shows the release
                    update_release_ = std::move(result.release);
                    update_prompt_pending_ = !update::is_update_ignored(settings_, *update_release_);
                    shell_.set_update_release(update::release_title(*update_release_, kAppVersion));
                }
                break;
            case UpdateJob::ManualCheck:
                update_check_running_ = false;
                if (result.error) {
                    write_app_log("Could not check for updates: " + *result.error);
                    update_alerts_.emplace_back(ChakraAlertKind::Warning,
                        stock_update_check_failure_page(translator_, *result.error));
                } else if (result.release) {
                    update_release_ = std::move(result.release);
                    update_prompt_pending_ = true;
                    shell_.set_update_release(update::release_title(*update_release_, kAppVersion));
                } else {
                    std::string message = translator_.translate_format("header.upToDate",
                        "You're up to date: chaiNNer-C v{{version}}.", {{"version", kAppVersion}});
                    if (result.development_build) {
                        message += " " + translate("header.developmentBuildUpdates",
                            "This is a development build: only a newer version counts as an update.");
                    }
                    update_alerts_.emplace_back(ChakraAlertKind::Information, ChakraAlertPage{
                        utf8_to_wide(translate("header.checkForUpdates", "Check for Updates")), utf8_to_wide(message)});
                }
                break;
            case UpdateJob::Stage:
                if (update_dialog_hwnd_ && update_dialog_staging_) {
                    // the download ended while the dialog shows it: the dialog closes and reports it
                    update_stage_result_ = std::move(result);
                    ::SendMessageW(update_dialog_hwnd_, TDM_CLICK_BUTTON, kUpdateButtonCancel, 0);
                } else {
                    // canceled by the user: a release staged before the cancel reached it is removed at once,
                    // so that no restart installs it
                    if (result.error) write_app_log("The update's download was canceled: " + *result.error);
                    if (result.staged) {
                        staged_update_ = std::move(result.staged);
                        start_update_job(UpdateJob::Discard);
                    }
                }
                break;
            case UpdateJob::Discard:
                if (result.error) write_app_log("Unable to remove the staged update: " + *result.error);
                break;
        }
    }
}

void Win32App::discard_update_without_restart() {
    // the restart that was to install the update did not happen (the unsaved chain's prompt was
    // canceled, or the restart refused): the update goes at once, as main-window.ts install-update
    // discards it, so that no later restart installs it
    if (staged_update_ && !relaunch_after_close_ && !update_dialog_hwnd_) start_update_job(UpdateJob::Discard);
}

void Win32App::present_update_notices() {
    if ((update_alerts_.empty() && !update_prompt_pending_) || !hwnd_ || startup_splash_active_
        || startup_failure_exit_pending_ || editor_alert_hwnd_ || is_any_modal_open() || modal_loop_depth_ > 0
        || !::IsWindowEnabled(hwnd_) || ::IsIconic(hwnd_) || !::IsWindowVisible(hwnd_) || closing_after_saves_
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (!update_alerts_.empty()) {
        const auto [kind, page] = std::move(update_alerts_.front());
        update_alerts_.pop_front();
        present_help_alert(kind, page, "Could not show the update notice.");
        return;
    }
    update_prompt_pending_ = false;
    if (update_release_) show_update_dialog();
}

void Win32App::show_update_dialog() {
    pane_search_.dismiss();
    shell_.dismiss_popups();
    clear_socket_tooltip();
    if (drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    const update::GitHubRelease release = *update_release_;
    const std::string title = update::release_title(release, kAppVersion);
    const std::wstring window_title = utf8_to_wide(translator_.translate_format("header.updateAvailableTitle",
        "Update Available ({{version}})", {{"version", title}}));
    const std::wstring text = utf8_to_wide(translator_.translate_format("header.updateAvailableInstall",
        "There is an update available: {{version}}. Update now downloads and installs it, and chaiNNer-C starts again; your settings and installed packages stay.",
        {{"version", title}}));
    const std::wstring close = utf8_to_wide(translate("common.close", "Close"));
    const std::wstring ignore = utf8_to_wide(translate("header.ignoreRelease", "Don't show again for this release"));
    const std::wstring release_page = utf8_to_wide(translate("header.openReleasePage", "Open release page"));
    const std::wstring update_now = utf8_to_wide(translate("header.updateNow", "Update now"));
    const TASKDIALOG_BUTTON buttons[] = {
        {kUpdateButtonClose, close.c_str()},
        {kUpdateButtonIgnore, ignore.c_str()},
        {kUpdateButtonReleasePage, release_page.c_str()},
        {kUpdateButtonUpdateNow, update_now.c_str()},
    };
    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.hwndParent = hwnd_;
    config.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION | TDF_POSITION_RELATIVE_TO_WINDOW | TDF_SIZE_TO_CONTENT;
    config.pszMainIcon = TD_INFORMATION_ICON;
    config.pszWindowTitle = window_title.c_str();
    config.pszMainInstruction = window_title.c_str();
    config.pszContent = text.c_str();
    config.cButtons = static_cast<UINT>(std::size(buttons));
    config.pButtons = buttons;
    config.nDefaultButton = kUpdateButtonClose;
    config.pfCallback = update_dialog_callback;

    // Update now shows the download in the same dialog, with Cancel; the download's end closes it
    const std::wstring cancel_label = utf8_to_wide(translate("common.cancel", "Cancel"));
    const TASKDIALOG_BUTTON cancel{kUpdateButtonCancel, cancel_label.c_str()};
    TASKDIALOGCONFIG downloading = config;
    downloading.dwFlags |= TDF_SHOW_PROGRESS_BAR;
    downloading.pszContent = nullptr;
    downloading.cButtons = 1u;
    downloading.pButtons = &cancel;
    downloading.nDefaultButton = kUpdateButtonCancel;

    const std::function<HRESULT(HWND, UINT, WPARAM)> notify = [&](HWND dialog, UINT notification, WPARAM button) {
        switch (notification) {
            case TDN_CREATED:
            case TDN_NAVIGATED:
                update_dialog_hwnd_ = dialog;
                return S_OK;
            case TDN_DESTROYED:
                update_dialog_hwnd_ = nullptr;
                return S_OK;
            case TDN_BUTTON_CLICKED:
                if (button == kUpdateButtonUpdateNow) {
                    {
                        // a download canceled a moment ago still ends first
                        const std::lock_guard lock(update_jobs_->mutex);
                        if (update_jobs_->staging) return S_FALSE;
                    }
                    update_dialog_staging_ = true;
                    start_update_job(UpdateJob::Stage);
                    update_dialog_text_ = update_downloading_text(translator_, title, 0);
                    downloading.pszContent = update_dialog_text_.c_str();
                    ::SendMessageW(dialog, TDM_NAVIGATE_PAGE, 0, reinterpret_cast<LPARAM>(&downloading));
                    return S_FALSE;
                }
                if (update_dialog_staging_ && !update_stage_result_) update_jobs_->cancel = true;
                return S_OK;
            default:
                return S_OK;
        }
    };
    config.lpCallbackData = reinterpret_cast<LONG_PTR>(&notify);
    downloading.lpCallbackData = config.lpCallbackData;

    int pressed = kUpdateButtonClose;
    HRESULT shown;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        shown = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    }
    update_dialog_hwnd_ = nullptr;
    const bool staging = std::exchange(update_dialog_staging_, false);
    force_present_ = true;
    if (FAILED(shown)) {
        if (staging) update_jobs_->cancel = true;
        write_app_log("Could not show the update dialog (error " + std::to_string(static_cast<unsigned long>(shown)) + ").");
        set_notice("Could not show the update dialog.", true);
        return;
    }
    if (std::optional<UpdateJobResult> staged = std::exchange(update_stage_result_, std::nullopt)) {
        if (staged->error) {
            // a release staged before the second check refused the restart is discarded
            if (staged->staged) staged_update_ = std::move(staged->staged);
            write_app_log("Could not update: " + *staged->error);
            present_help_alert(ChakraAlertKind::Warning, {
                utf8_to_wide(translate("header.updateFailedTitle", "Update not installed")),
                utf8_to_wide(translator_.translate_format("header.updateFailed", "Could not update: {{error}}",
                    {{"error", *staged->error}}))}, "Could not update: " + *staged->error);
            return;
        }
        // installing restarts the app: the unsaved chain is asked about, the backend stops, the
        // settings are written, then the installer starts in place of the relaunch
        staged_update_ = std::move(staged->staged);
        install_staged_update_at_relaunch_ = true;
        request_relaunch_application();
        return;
    }
    if (staging) return;
    if (pressed == kUpdateButtonIgnore) {
        update::ignore_update(settings_, release);
        schedule_settings_save();
    } else if (pressed == kUpdateButtonReleasePage) {
        action_help_open_url(utf8_to_wide(release.url).c_str());
    }
}

bool Win32App::finish_update_at_exit() {
    std::vector<update::StagedUpdate> leftovers;
    {
        // a download still running is asked to stop
        std::unique_lock lock(update_jobs_->mutex);
        update_jobs_->cancel = true;
        // at most 5 s: what a staging cut short leaves, the next start removes
        // (update::check_unfinished_update: clear_update and remove_cut_download)
        if (!update_jobs_->staging_done.wait_for(lock, std::chrono::seconds(5), [this] { return !update_jobs_->staging; })) {
            write_app_log("Quit: the update's download or unpacking did not stop within 5 s; the next start removes what it left.");
        }
        for (UpdateJobResult& result : update_jobs_->results) {
            if (result.staged) leftovers.push_back(std::move(*result.staged));
        }
    }
    bool installing = false;
    if (staged_update_ && install_staged_update_at_relaunch_ && relaunch_after_close_ && !fatal_exit_pending_
        && !startup_failure_exit_pending_) {
        // the installer is handed the update even when it does not start: the zip then stays and
        // the next start reports why (updater.ts keptZip)
        try {
            update::start_installer(*update_context_, *update_host_, *staged_update_);
            installing = true;
        } catch (const std::exception& error) {
            write_app_log(std::string("Could not start the update's installer: ") + error.what());
        }
        staged_update_.reset();
    }
    if (staged_update_) leftovers.push_back(std::move(*staged_update_));
    staged_update_.reset();
    for (const update::StagedUpdate& leftover : leftovers) {
        try {
            update::discard_update(leftover);
        } catch (const std::exception& error) {
            write_app_log("Unable to remove the staged update in " + update::path_utf8(leftover.unpacked) + ": "
                + error.what());
        }
    }
    return installing;
}

void Win32App::action_help_collect_system_info() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    if (!inline_node_editor_.finish_for_command(*this)) return;

    SystemInfoContext ctx{};
    ctx.exe_dir = startup_opts_.backend.exe_dir;
    ctx.explicit_storage_dir = startup_opts_.backend.explicit_storage_dir;
    ctx.backend_status = cached_exec_snap_.status_text;
    switch (editor_catalog_source_) {
        case CatalogSource::None: ctx.catalog_source = "none"; break;
        case CatalogSource::OfflineManifest: ctx.catalog_source = "offline_manifest"; break;
        case CatalogSource::LiveBackend: ctx.catalog_source = "live_backend"; break;
    }
    ctx.catalog_node_count = editor_catalog().node_count();
    ctx.graph_node_count = controller_.store().nodes().size();
    ctx.graph_edge_count = controller_.store().edges().size();
    ctx.isolated_package_settings = settings_.package_settings;

    const ChakraAlertPage page{
        utf8_to_wide(translate("alert.title.systemInformation", "System information")),
        utf8_to_wide(collect_system_information_json(ctx)),
    };
    present_help_alert(ChakraAlertKind::Information, page, "Could not open the system information dialog.");
}

void Win32App::action_help_open_logs_folder() {
    std::filesystem::path dir;
    std::string err;
    if (!open_isolated_logs_folder(
            hwnd_,
            startup_opts_.backend.exe_dir,
            startup_opts_.backend.explicit_storage_dir,
            dir,
            err)) {
        if (!err.empty()) {
            set_notice(err, true);
        }
        return;
    }
    set_notice("Opened logs folder: " + path_to_utf8(dir), false);
}

void Win32App::action_toggle_disable_selected() {
    if (!controller_.store().envelope().can_edit_and_save()) {
        const auto& reason = controller_.store().envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    std::vector<std::string> selected;
    for (const auto& id : controller_.store().selected_node_ids()) {
        if (const NodeRecord* n = controller_.store().find_node(id); n && !is_breakpoint_node(*n)) {
            selected.push_back(id);
        }
    }
    if (selected.empty()) return;

    const SelectionDisableTarget target = compute_selection_disable_target(controller_.store(), selected);
    if (!target.has_eligible) {
        return;
    }
    if (!target.has_unlocked) {
        if (selected.size() == 1u) {
            set_notice("Node '" + selected[0] + "' is locked and cannot be toggled.", true);
        } else {
            set_notice("Selected nodes are locked and cannot be toggled.", true);
        }
        return;
    }

    if (selected.size() == 1u) {
        const NodeRecord* node = controller_.store().find_node(selected[0]);
        if (!node || is_note_schema(node->schema_id) || node->is_disabled == target.target_disable) return;
        GraphCommand cmd;
        cmd.type = GraphCommand::Type::SetNodeDisabled;
        cmd.target_node_id = node->id;
        cmd.old_disabled = node->is_disabled;
        cmd.new_disabled = target.target_disable;
        if (controller_.dispatch(cmd)) {
            on_graph_mutated(false);
        }
        return;
    }

    GraphCommand cmd;
    cmd.type = GraphCommand::Type::SetNodeDisabled;
    cmd.disables.reserve(selected.size());
    for (const auto& id : selected) {
        if (const NodeRecord* n = controller_.store().find_node(id);
            n && !is_note_schema(n->schema_id) && !n->is_locked && n->is_disabled != target.target_disable) {
            cmd.disables.push_back({n->id, n->is_disabled, target.target_disable});
        }
    }
    if (!cmd.disables.empty() && controller_.dispatch(cmd)) {
        on_graph_mutated(false);
    }
}

void Win32App::action_nudge_selected(double dx, double dy) {
    if (!controller_.store().envelope().can_edit_and_save()) return;
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    // Skip locked nodes and descendants whose selected ancestor already moves.
    const auto movable_ids = collect_movable_selected_node_ids(controller_.store());
    if (movable_ids.empty()) return;
    GraphCommand cmd;
    cmd.type = GraphCommand::Type::MoveNodes;
    cmd.moves.reserve(movable_ids.size());
    const int grid = chrome_.display_grid_spacing();
    for (const auto& id : movable_ids) {
        if (const NodeRecord* n = controller_.store().find_node(id)) {
            cmd.moves.push_back({n->id, n->x, n->y,
                snap_coordinate_to_grid(n->x, grid) + dx, snap_coordinate_to_grid(n->y, grid) + dy});
        }
    }
    if (!cmd.moves.empty() && controller_.dispatch(cmd)) {
        on_graph_mutated(false);
    }
}

void Win32App::action_toggle_preview_pane() {
    if (is_preview_pane_open()) {
        preview_user_hidden_ = true;
        preview_user_requested_dock_ = false;
        update_preview_pane_layout();
    } else {
        preview_user_hidden_ = false;
        preview_user_requested_dock_ = true;
        update_preview_pane_layout();
        // Drain any stale-texture clear produced when unhiding after a newer output arrived.
        poll_preview_updates_for_render();
    }
}

void Win32App::action_preview_fit() {
    if (maximized_preview_) {
        stop_viewport_zoom_motion();
        modal_preview_viewport_.reset_fit();
        force_present_ = true;
    } else {
        preview_host_.set_fit();
    }
}

void Win32App::action_preview_actual() {
    if (maximized_preview_) {
        stop_viewport_zoom_motion();
        force_present_ |= modal_preview_viewport_.set_actual_size_1to1(preview_modal_.image_rect,
            modal_preview_info_.source_width, modal_preview_info_.source_height);
    } else {
        preview_host_.set_actual_size_1to1();
    }
}

void Win32App::action_preview_cycle_output(int delta) {
    if (preview_host_.cycle_selected_output(delta)) {
        poll_preview_updates_for_render();
        update_preview_pane_layout();
    }
}

void Win32App::action_preview_cycle_backdrop() {
    if (maximized_preview_ || !preview_dock_.visible) {
        const auto current = preview_host_.display_info().backdrop;
        preview_host_.set_backdrop(current == preview::PreviewBackdrop::Theme ? preview::PreviewBackdrop::White
            : current == preview::PreviewBackdrop::White ? preview::PreviewBackdrop::Black : preview::PreviewBackdrop::Theme);
    } else {
        preview_host_.cycle_backdrop();
    }
    settings_.image_preview_background = setting_from_preview_backdrop(preview_host_.display_info().backdrop);
    settings_mutated_since_load_enqueue_ = true;
    ++settings_revision_;
    if (!isolated_settings_load_pending_ && isolated_settings_error_.empty()) {
        schedule_settings_save();
    }
    settings_observers_.notify(settings_revision_, settings_, resolved_theme_, advanced_restart_status());
}

void Win32App::action_preview_auto_follow() {
    if (preview_host_.set_selected_target({}, std::nullopt)) {
        poll_preview_updates_for_render();
        update_preview_pane_layout();
    }
}

void Win32App::action_preview_clear() {
    close_maximized_preview();
    preview_host_.clear_preview();
    backend_.release_preview_run();
    preview_has_ready_image_ = false;
    preview_has_available_preview_ = false;
    (void)clear_provisional_dock_texture();
    (void)clear_provisional_inline_texture();
    poll_preview_updates_for_render();
    update_preview_pane_layout();
}

void Win32App::action_open_documentation(std::optional<std::string_view> schema_id) {
    if (!hwnd_ || maximized_preview_ || is_any_modal_open()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    pane_search_.dismiss();
    inline_node_editor_.finish(*this, true);
    cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    node_docs_.set_theme(shell_.theme());
    node_docs_.set_catalog(editor_catalog_);
    node_docs_.set_translator(translator_);
    node_docs_.open(hwnd_, hinstance_, shell_, chrome_, font_atlas_, schema_id);
}

void Win32App::action_open_support() {
    if (!hwnd_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    action_help_open_url(kStockUrlKoFi);
}

void Win32App::execute_toolbar_action(ToolbarAction action) {
    switch (action) {
        case ToolbarAction::None: break;
        case ToolbarAction::New: action_new(); break;
        case ToolbarAction::Open: action_open_dialog(); break;
        case ToolbarAction::Example: action_open_example(); break;
        case ToolbarAction::Save: action_save(); break;
        case ToolbarAction::SaveAs: action_save_as(); break;
        case ToolbarAction::Run: action_run(); break;
        case ToolbarAction::PauseResume: action_pause_resume(); break;
        case ToolbarAction::Stop: action_stop(); break;
        case ToolbarAction::Fit: action_fit_view(); break;
        case ToolbarAction::DismissError: clear_notices(); break;
    }
}

// ---------------------------------------------------------------------------
// Mouse & Keyboard Input Translation (Never Mutates Graph Directly)
// ---------------------------------------------------------------------------

CanvasControlAction Win32App::canvas_control_at(float x, float y) const noexcept {
    if (maximized_preview_) return CanvasControlAction::None;
    const auto canvas = canvas_bounds();
    if (!canvas.contains(x, y)) return CanvasControlAction::None;
    return hit_test_canvas_controls(canvas_overlay_bounds(canvas), shell_scale(), x, y);
}

bool Win32App::minimap_at(float x, float y) const noexcept {
    if (!chrome_.show_minimap || maximized_preview_) return false;
    const auto canvas = canvas_bounds();
    if (!canvas.contains(x, y)) return false;
    const auto bounds = project_canvas_minimap_bounds(canvas_overlay_bounds(canvas), shell_scale());
    return bounds.valid() && bounds.contains(x, y);
}

void Win32App::execute_canvas_control(CanvasControlAction action, bool export_to_clipboard) {
    if (action == CanvasControlAction::Fit) {
        if (!controller_.store().nodes().empty()) action_fit_view();
    } else if (action == CanvasControlAction::Export) {
        if (!controller_.store().nodes().empty()) action_export_viewport(export_to_clipboard);
    } else if (action == CanvasControlAction::ToggleInteraction) {
        chrome_.canvas_interaction_locked = !chrome_.canvas_interaction_locked;
        chrome_.hovered_port.reset();
        chrome_.hovered_edge_id.clear();
        chrome_.hovered_edge_unlink = false;
        chrome_.hovered_breakpoint_node_id.clear();
    } else if (action == CanvasControlAction::ZoomIn || action == CanvasControlAction::ZoomOut) {
        const auto canvas = canvas_overlay_bounds(canvas_bounds());
        const double factor = action == CanvasControlAction::ZoomIn ? 1.2 : 1.0 / 1.2;
        zoom_canvas_at(canvas.center_x(), canvas.center_y(), factor);
    }
}

void Win32App::on_left_down(float mx, float my, bool double_click) {
    if (startup_splash_active_ || startup_failure_exit_pending_ || node_docs_.is_open()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (!inline_node_editor_.finish_for_command(*this, false)) return;
    stop_viewport_zoom_motion();
    set_output_eye_hover({});
    const bool seek_had_focus = !chrome_.focused_seek_node.empty();
    chrome_.focused_seek_node.clear();
    const bool note_link_had_focus = chrome_.focused_note_link.has_value();
    chrome_.focused_note_link.reset();
    force_present_ |= (seek_had_focus || note_link_had_focus);
    if (drag_mode_ != DragMode::None) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    if (maximized_preview_) {
        cancel_viewer_button_space();
        set_maximized_viewer_button_hover(maximized_viewer_button_at(mx, my));
        const auto index = controller_.store().find_node_index(maximized_preview_->node_id);
        if (index && inline_node_editor_.on_click(*this, *index, mx, my, double_click)) return;
        if (index && frame_seek_mouse_down(*index, mx, my)) return;
    }
    if (node_footer_input_.press_menu(*this, mx, my)) return;
    node_footer_input_.clear_focus(*this);
    node_footer_input_.clear_hover(*this);
    if (minimap_at(mx, my) && canvas_control_at(mx, my) == CanvasControlAction::None) {
        drag_mode_ = DragMode::PanMinimap;
        drag_last_mx_ = mx;
        drag_last_my_ = my;
        ::SetCapture(hwnd_);
        return;
    }
    const KeyModifiers mods = query_key_modifiers();
    const bool ctrl = mods.command_ctrl();
    const bool shift = mods.shift;
    const bool space = (::GetKeyState(VK_SPACE) & 0x8000) != 0;
    const bool alt = mods.alt && !mods.altgr;
    const bool starting_shift_marquee = !maximized_preview_
        && shift && !ctrl && !alt && !space && !chrome_.canvas_interaction_locked;

    bool over_marquee = !starting_shift_marquee && marquee_selection_contains(mx, my);
    if (over_marquee) {
        // Elevated selected edges sit above React Flow's retained nodesselection overlay.
        const CanvasHitResult marquee_hit = hit_test_canvas(
            synced_scene_geometry(), controller_.store(), canvas_screen_viewport(),
            mx, my, canvas_hit_height(), chrome_.selected_edge_ids()
        );
        if (marquee_hit.kind == CanvasHitResult::Kind::Edge && marquee_hit.edge.elevated) {
            over_marquee = false;
        }
    }
    if (!over_marquee && !starting_shift_marquee && begin_comparison_interaction(mx, my)) return;
    // Preview UI owns its hit regions, including the full viewer while maximized.
    const auto& active = active_preview_layout();
    if (active.contains_splitter(mx, my)) {
        drag_mode_ = DragMode::ResizePreviewSplit;
        drag_last_mx_ = mx;
        ::SetCapture(hwnd_);
        return;
    }
    if (maximized_preview_ || active.contains_outer(mx, my)) {
        const PreviewDockButton button = active.hit_test_button(mx, my);
        if (button != PreviewDockButton::None) {
            drag_mode_ = DragMode::PreviewHeaderButton;
            preview_pressed_btn_ = button;
            force_present_ |= maximized_preview_.has_value();
            ::SetCapture(hwnd_);
        } else if (active.contains_image(mx, my)
            && (maximized_preview_ ? modal_preview_info_.has_image : preview_has_ready_image_)) {
            drag_mode_ = DragMode::PanPreview;
            drag_last_mx_ = mx;
            drag_last_my_ = my;
            ::SetCapture(hwnd_);
        }
        return;
    }
    if (const auto control = canvas_control_at(mx, my); control != CanvasControlAction::None) {
        chrome_.hovered_canvas_control = control;
        chrome_.pressed_canvas_control = control;
        drag_mode_ = DragMode::CanvasControlButton;
        force_present_ = true;
        ::SetCapture(hwnd_);
        return;
    }

    // 1. Top toolbar & error-banner dismiss buttons take priority.
    const auto btns = compute_toolbar_buttons(
        static_cast<float>(client_w_), static_cast<float>(client_h_),
        controller_.store(), cached_exec_snap_, chrome_
    );
    const ToolbarAction hit_btn = hit_test_toolbar(btns, mx, my);
    if (hit_btn != ToolbarAction::None) {
        drag_mode_ = DragMode::ToolbarButton;
        chrome_.pressed_action = hit_btn;
        ::SetCapture(hwnd_);
        return;
    }

    // The retained React Flow selection rectangle owns pointer-down over its whole bounds.
    if (over_marquee) {
        (void)begin_selected_nodes_drag(mx, my, /*from_marquee=*/true);
        return;
    }

    if (!canvas_bounds().contains(mx, my)) return;

    const auto hit_idx = canvas_node_at(mx, my);
    if (!starting_shift_marquee && hit_idx) {
        if (const auto* producer = inline_preview_maximize_on_node(*hit_idx, mx, my)) {
            drag_mode_ = DragMode::MaximizePreview;
            pressed_preview_maximize_ = *producer;
            set_preview_button_hover(producer->node_id, InlinePreviewButtonKind::Maximize, true);
            ::SetCapture(hwnd_);
            if (::GetCapture() != hwnd_) cancel_active_interaction(false, true);
            return;
        }
        if (const auto* card = inline_preview_backdrop_on_node(*hit_idx, mx, my)) {
            comparison_drag_node_ = card->node_id;
            comparison_pressed_btn_ = PreviewDockButton::Backdrop;
            set_preview_button_hover(card->node_id, InlinePreviewButtonKind::Backdrop, true);
            drag_mode_ = DragMode::PreviewComparisonButton;
            ::SetCapture(hwnd_);
            return;
        }
    }

    const auto vp = canvas_screen_viewport();

    if (!space && !starting_shift_marquee && hit_idx) {
        if (auto eye = output_eye_at(*hit_idx, mx, my); eye
            && !hit_test_port(synced_scene_geometry(), controller_.store(), vp, mx, my, canvas_hit_height())) {
            drag_mode_ = DragMode::OutputEye;
            chrome_.pressed_output_eye = eye;
            set_output_eye_hover(std::move(eye));
            chrome_.hovered_port.reset();
            clear_socket_tooltip();
            ::SetCapture(hwnd_);
            return;
        }
    }
    if (!space && !ctrl && !shift && !alt && hit_idx && begin_widget_resize(*hit_idx, mx, my)) return;
    if (!space && !ctrl && !shift && !alt && hit_idx && frame_seek_mouse_down(*hit_idx, mx, my)) {
        return;
    }
    if (!space && !alt && !starting_shift_marquee && hit_idx && node_footer_input_.press_mode(*this, *hit_idx, mx, my)) return;
    if (!space && !alt && !starting_shift_marquee && hit_idx && inline_node_editor_.on_header_click(*this, *hit_idx, mx, my, double_click)) {
        return;
    }
    if (!space && !ctrl && !shift && !alt && hit_idx
        && controller_.store().envelope().can_edit_and_save()) {
        const NodeRecord& hit_node = controller_.store().nodes()[*hit_idx];
        if (is_note_schema(hit_node.schema_id) && !hit_node.is_locked) {
            const NoteNodeScreenLayout note_layout = project_note_layout(
                synced_scene_geometry().nodes()[*hit_idx], vp
            );
            if (note_layout.resize_handle.contains(mx, my)) {
                stop_note_wheel_scroll();
                const std::string note_id = hit_node.id;
                const NoteSize start_sz = resolve_note_size(hit_node);
                const std::optional<double> orig_nw = hit_node.node_width;
                const JsonValue orig_ih = hit_node.input_height;
                if (!chrome_.canvas_interaction_locked && !hit_node.selected) {
                    chrome_.clear_edge_selection();
                    const auto prev_sel = controller_.store().selected_node_ids();
                    GraphCommand sel_cmd;
                    sel_cmd.type = GraphCommand::Type::SelectNodes;
                    sel_cmd.old_selection = prev_sel;
                    sel_cmd.new_selection = {note_id};
                    controller_.dispatch(sel_cmd);
                    on_graph_mutated(true);
                }
                drag_mode_ = DragMode::ResizeNote;
                resize_note_id_ = note_id;
                resize_note_start_w_ = start_sz.width;
                resize_note_start_h_ = start_sz.body_height;
                resize_note_orig_node_width_ = orig_nw;
                resize_note_orig_input_height_ = orig_ih;
                resize_note_coalesce_id_ = next_drag_session_id_++;
                resize_note_changed_ = false;
                drag_start_mx_ = mx;
                drag_start_my_ = my;
                drag_last_mx_ = mx;
                drag_last_my_ = my;
                drag_start_viewport_ = vp;
                drag_start_world_x_ = vp.screen_to_world_x(static_cast<double>(mx));
                drag_start_world_y_ = vp.screen_to_world_y(static_cast<double>(my));
                ::SetCapture(hwnd_);
                return;
            }
        }
    }
    if (!space && !ctrl && !shift && !alt && hit_idx) {
        const NodeRecord& hit_node = controller_.store().nodes()[*hit_idx];
        if (is_note_schema(hit_node.schema_id)) {
            const auto& entry = synced_scene_geometry().nodes()[*hit_idx];
            const NoteNodeScreenLayout note_layout = project_note_layout(entry, vp);
            const bool editing_this = (chrome_.editing_note_node_id == hit_node.id);
            if (!editing_this && note_layout.body.contains(mx, my)) {
                const float cur_scroll = [&]() {
                    const auto it = chrome_.note_scroll_offsets.find(hit_node.id);
                    return (it != chrome_.note_scroll_offsets.end()) ? std::max(0.0f, it->second) : 0.0f;
                }();
                const NoteScrollbarLayout sb = compute_note_scrollbar_layout(
                    entry, hit_node, vp, editor_catalog(), font_atlas_, cur_scroll, false
                );
                if (sb.visible && (sb.thumb.contains(mx, my) || sb.track.contains(mx, my))) {
                    stop_note_wheel_scroll();
                    const std::string note_id = hit_node.id;
                    const float track_span = std::max(1.0f, sb.track.height() - sb.visual_thumb.height());
                    float start_scroll = sb.clamped_scroll_css;
                    if (!sb.thumb.contains(mx, my)) {
                        const float desired_top = my - sb.visual_thumb.height() * 0.5f;
                        const float frac = std::clamp((desired_top - sb.track.y0) / track_span, 0.0f, 1.0f);
                        start_scroll = frac * sb.max_scroll_css;
                        chrome_.note_scroll_offsets[note_id] = start_scroll;
                    }
                    drag_mode_ = DragMode::ScrollNoteThumb;
                    scroll_note_id_ = note_id;
                    scroll_note_start_my_ = my;
                    scroll_note_start_y_css_ = start_scroll;
                    scroll_note_track_span_px_ = track_span;
                    scroll_note_max_y_css_ = sb.max_scroll_css;
                    chrome_.scrolling_note_node_id = note_id;
                    force_present_ = true;
                    ::SetCapture(hwnd_);
                    return;
                }
                if (resolve_note_mode(hit_node) == NoteEditorMode::Markdown) {
                    if (const auto link_hit = hit_test_note_link(
                            entry, hit_node, vp, editor_catalog(), font_atlas_, cur_scroll, mx, my)) {
                        const std::string note_id = hit_node.id;
                        const NoteLinkTarget target = link_hit->target;
                        const size_t link_idx = link_hit->link_index;
                        if (!chrome_.canvas_interaction_locked && !hit_node.selected) {
                            chrome_.clear_edge_selection();
                            const auto prev_sel = controller_.store().selected_node_ids();
                            GraphCommand sel_cmd;
                            sel_cmd.type = GraphCommand::Type::SelectNodes;
                            sel_cmd.old_selection = prev_sel;
                            sel_cmd.new_selection = {note_id};
                            controller_.dispatch(sel_cmd);
                            on_graph_mutated(true);
                        }
                        chrome_.focused_note_link = UiChromeState::NoteLinkRef{note_id, link_idx};
                        force_present_ = true;
                        activate_note_link(target);
                        return;
                    }
                }
            }
        }
    }
    if (!space && !ctrl && !shift && !alt && hit_idx
        && inline_node_editor_.on_click(*this, *hit_idx, mx, my, double_click)) {
        return;
    }

    if (space || chrome_.canvas_interaction_locked) {
        begin_canvas_pan(mx, my, false);
        return;
    }

    if (try_edge_routing_left_down(mx, my, alt, ctrl, shift)) {
        return;
    }

    // 4. Semantic port wiring & edge click selection via CanvasAuthoringController.
    std::vector<AuthoringAction> actions;
    const bool consumed = canvas_authoring_.on_left_down(
        controller_.store(), editor_catalog(), vp,
        mx, my, canvas_hit_height(), chrome_, actions, ctrl, starting_shift_marquee
    );
    if (!actions.empty()) {
        dispatch_authoring_actions(actions);
    }
    if (consumed) {
        if (canvas_authoring_.is_dragging_connection()) {
            drag_mode_ = DragMode::ConnectPort;
            ::SetCapture(hwnd_);
            ::SetCursor(::LoadCursorW(nullptr, IDC_CROSS));
        }
        return;
    }

    // 5. Node selection (single-click, Ctrl+click toggle) & multi-node group drag.
    //    Ordinary Shift+drag skips node drag and enters Step 6 marquee selection even when
    //    pointer-down starts over a node card.
    if (hit_idx.has_value() && !starting_shift_marquee) {
        const NodeRecord& node = controller_.store().nodes()[*hit_idx];
        const std::string hit_node_id = node.id;
        const bool hit_is_locked = node.is_locked;
        focus_canvas_node_from_pointer(hit_node_id);
        // Mouse selection takes effect on release or at the drag threshold with the current modifier.
        if (!hit_is_locked && begin_selected_nodes_drag(mx, my, /*from_marquee=*/false, hit_node_id, ctrl)) return;
        select_canvas_node(hit_node_id, ctrl);
        return;
    }

    // 6. Ordinary Shift + canvas left-drag starts full-containment marquee selection (works view-only).
    if (starting_shift_marquee) {
        const auto rect = canvas_bounds();
        const float cmx = std::clamp(mx, rect.x0, rect.x1);
        const float cmy = std::clamp(my, rect.y0, rect.y1);

        const auto& store = controller_.store();
        marquee_started_with_outline_ = chrome_.marquee_selection_revision == store.selection_revision();
        marquee_initial_selection_ = store.selected_node_ids();
        const auto init_edges = chrome_.selected_edge_ids();
        marquee_initial_edge_selection_.assign(init_edges.begin(), init_edges.end());
        marquee_last_node_indices_.clear();
        marquee_selection_synced_ = false;
        clear_pane_selection();
        marquee_phase_ = MarqueePhase::Selecting;
        drag_mode_ = DragMode::MarqueeSelect;
        drag_start_mx_ = cmx;
        drag_start_my_ = cmy;
        drag_last_mx_ = cmx;
        drag_last_my_ = cmy;
        chrome_.selection_marquee = {false, cmx, cmy, cmx, cmy};
        ::SetCapture(hwnd_);
        return;
    }

    // React Flow commits a pane click on release. A pan keeps the selection.
    begin_canvas_pan(mx, my, true);
}

void Win32App::clear_pane_selection() {
    chrome_.marquee_selection_revision.reset();
    chrome_.clear_edge_selection();
    if (controller_.store().has_selection()) {
        AuthoringAction clear;
        clear.kind = AuthoringAction::Kind::SelectNodes;
        dispatch_authoring_actions({clear});
    }
}

void Win32App::begin_canvas_pan(float mx, float my, bool clear_selection_on_click) {
    drag_mode_ = DragMode::PanCanvas;
    pane_click_pending_ = clear_selection_on_click;
    drag_start_viewport_ = controller_.viewport();
    drag_last_mx_ = mx;
    drag_last_my_ = my;
    ::SetCapture(hwnd_);
    set_canvas_grab_cursor(true);
}

void Win32App::on_left_double_click(float mx, float my) {
    if (startup_splash_active_ || startup_failure_exit_pending_ || node_docs_.is_open()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    const auto& active = active_preview_layout();
    if (maximized_preview_ || active.contains_outer(mx, my)) {
        if (active.contains_image(mx, my) && (maximized_preview_ ? modal_preview_info_.has_image : preview_has_ready_image_)) {
            const preview::PreviewDisplayInfo info = preview_host_.display_info();
            if (maximized_preview_) {
                action_preview_fit();
            } else if (info.zoom_mode == preview::PreviewZoomMode::Fit) {
                action_preview_actual();
            } else {
                action_preview_fit();
            }
        }
        return;
    }
    if (minimap_at(mx, my) || marquee_selection_contains(mx, my) || inline_preview_maximize_at(mx, my)
        || inline_preview_backdrop_at(mx, my)) {
        on_left_down(mx, my);
        return;
    }
    if (begin_comparison_interaction(mx, my)) return;
    if (!canvas_bounds().contains(mx, my)) {
        return;
    }
    if (canvas_control_at(mx, my) != CanvasControlAction::None) {
        on_left_down(mx, my);
        return;
    }

    const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
    const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
    const bool space = (::GetKeyState(VK_SPACE) & 0x8000) != 0;
    const bool alt = (::GetKeyState(VK_MENU) & 0x8000) != 0;
    if (ctrl || space || alt || drag_mode_ == DragMode::MarqueeSelect) {
        on_left_down(mx, my);
        return;
    }

    auto hit = hit_test_canvas(
        synced_scene_geometry(), controller_.store(), canvas_screen_viewport(),
        mx, my, canvas_hit_height(), chrome_.selected_edge_ids()
    );
    prefer_inline_slider_thumb(hit, mx, my);
    if (shift && hit.kind != CanvasHitResult::Kind::None) {
        on_left_down(mx, my);
    } else if (hit.kind == CanvasHitResult::Kind::Node) {
        if (!chrome_.canvas_interaction_locked && try_edge_routing_double_click(hit.node_index)) {
            return;
        }
        on_left_down(mx, my, true);
    } else if (hit.kind == CanvasHitResult::Kind::Edge && !chrome_.canvas_interaction_locked) {
        action_remove_edge(hit.edge.edge_id);
    } else if (hit.kind == CanvasHitResult::Kind::None) {
        zoom_canvas_at(mx, my, shift ? 0.5 : 2.0, ViewportZoomInput::DoubleClick);
    }
}

void Win32App::on_middle_down(float mx, float my) {
    if (startup_splash_active_ || startup_failure_exit_pending_ || drag_from_marquee_ || node_docs_.is_open()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || drag_mode_ == DragMode::EdgeUnlink) {
        return;
    }
    inline_node_editor_.finish(*this, true);
    stop_viewport_zoom_motion();
    set_output_eye_hover({});
    set_preview_button_hover({});
    node_footer_input_.reset(*this);
    const auto& active = active_preview_layout();
    if (active.contains_image(mx, my) && (maximized_preview_ ? modal_preview_info_.has_image : preview_has_ready_image_)) {
        drag_mode_ = DragMode::PanPreview;
        drag_last_mx_ = mx;
        drag_last_my_ = my;
        ::SetCapture(hwnd_);
        return;
    }
    if (maximized_preview_ || active.contains_outer(mx, my)
        || !canvas_bounds().contains(mx, my) || minimap_at(mx, my)) {
        return;
    }
    begin_canvas_pan(mx, my, false);
}

void Win32App::set_checkbox_hover(std::optional<PortRef> checkbox) {
    if (chrome_.hovered_checkbox == checkbox) return;
    if (checkbox && !chrome_.hovered_checkbox) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
    }
    chrome_.hovered_checkbox = std::move(checkbox);
    force_present_ = true;
}

void Win32App::on_mouse_move(float mx, float my) {
    if (startup_splash_active_ || startup_failure_exit_pending_
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (maximized_preview_) {
        const bool over_controls = drag_mode_ == DragMode::None || drag_mode_ == DragMode::PreviewHeaderButton
            || drag_mode_ == DragMode::PreviewComparisonButton;
        set_maximized_viewer_button_hover(over_controls ? maximized_viewer_button_at(mx, my) : PreviewDockButton::None);
    }
    if (drag_mode_ != DragMode::None) {
        set_checkbox_hover({});
        set_inline_control_hover({});
        set_note_mode_button_hover({});
        if (drag_mode_ != DragMode::PreviewComparisonButton && drag_mode_ != DragMode::MaximizePreview) {
            set_preview_button_hover({});
        }
    }
    if (drag_mode_ == DragMode::OutputEye) {
        const auto& pressed = chrome_.pressed_output_eye;
        const auto index = pressed && canvas_bounds().contains(mx, my)
            ? controller_.store().find_node_index(pressed->node_id) : std::nullopt;
        auto eye = index ? output_eye_at(*index, mx, my) : std::nullopt;
        if (eye != pressed) eye.reset();
        if (eye) ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
        set_output_eye_hover(std::move(eye));
        return;
    }
    if (drag_mode_ == DragMode::EdgeUnlink) {
        if (canvas_bounds().contains(mx, my)) {
            update_edge_routing_hover(mx, my);
        } else {
            chrome_.hovered_port.reset();
            chrome_.hovered_edge_id.clear();
            chrome_.hovered_edge_unlink = false;
            chrome_.hovered_breakpoint_node_id.clear();
        }
        return;
    }
    if (widget_resize_pointer(mx, my, false)) {
        set_inline_control_hover({});
        set_note_mode_button_hover({});
        return;
    }
    if (frame_seek_pointer(mx, my, false)) {
        refresh_inline_control_hover(mx, my);
        set_note_mode_button_hover({});
        return;
    }
    if (drag_mode_ == DragMode::MaximizePreview) {
        const auto* over = inline_preview_maximize_at(mx, my);
        if (over && pressed_preview_maximize_ && pressed_preview_maximize_->same_stream(*over)) {
            set_preview_button_hover(over->node_id, InlinePreviewButtonKind::Maximize, true);
            ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
        } else {
            clear_pointer_input_hint();
            set_preview_button_hover({});
        }
        return;
    }
    if (inline_node_editor_.on_number_stepper_motion(*this, mx, my, false)) {
        set_inline_control_hover({});
        set_note_mode_button_hover({});
        return;
    }
    if (inline_node_editor_.on_slider_motion(*this, mx, false)) {
        refresh_inline_control_hover(mx, my);
        set_note_mode_button_hover({});
        return;
    }
    if (drag_mode_ == DragMode::PanMinimap) {
        const auto map = project_canvas_minimap(synced_scene_geometry(), canvas_screen_viewport(),
            canvas_overlay_bounds(canvas_bounds()), shell_scale());
        // React Flow v11 uses its unpadded viewScale and clamps the main-zoom
        // multiplier to one while zoomed out.
        const double movement = -map.world_units_per_dip * std::max(1.0, controller_.viewport().zoom) / shell_scale();
        controller_.pan_viewport((mx - drag_last_mx_) * movement, (my - drag_last_my_) * movement);
        drag_last_mx_ = mx;
        drag_last_my_ = my;
        return;
    }
    const bool over_minimap = minimap_at(mx, my);
    if (over_minimap) set_note_mode_button_hover({});
    const bool over_marquee = drag_mode_ == DragMode::None && marquee_selection_contains(mx, my);
    if (!maximized_preview_ && input_hint_ && input_hint_->under_pointer
        && (!input_hint_->anchor.contains(mx, my) || over_minimap || over_marquee
            || canvas_control_at(mx, my) != CanvasControlAction::None)) {
        clear_pointer_input_hint();
    }
    const bool hover_footer = drag_mode_ == DragMode::None
        && canvas_control_at(mx, my) == CanvasControlAction::None
        && !over_minimap && !over_marquee && !active_preview_layout().contains_outer(mx, my);
    if (!hover_footer) {
        set_output_eye_hover({});
        if (drag_mode_ != DragMode::PreviewComparisonButton) set_preview_button_hover({});
    }
    if (node_footer_input_.pointer_move(*this, mx, my, hover_footer)) {
        clear_pointer_input_hint();
        set_output_eye_hover({});
        set_preview_button_hover({});
        set_checkbox_hover({});
        set_inline_control_hover({});
        chrome_.hovered_port.reset();
        chrome_.hovered_edge_id.clear();
        if (chrome_.hovered_note_link.has_value()) {
            chrome_.hovered_note_link.reset();
            force_present_ = true;
        }
        chrome_.hovered_edge_unlink = false;
        chrome_.hovered_breakpoint_node_id.clear();
        chrome_.hovered_canvas_control = CanvasControlAction::None;
        chrome_.hovered_action = ToolbarAction::None;
        if (!maximized_preview_) preview_hovered_btn_ = PreviewDockButton::None;
        return;
    }
    if (drag_mode_ == DragMode::PreviewComparisonButton) {
        const bool swap = comparison_pressed_btn_ == PreviewDockButton::Swap;
        const bool select = is_comparison_select(comparison_pressed_btn_);
        if (!maximized_preview_ && (comparison_pressed_btn_ == PreviewDockButton::Backdrop || swap || select)) {
            const bool in_canvas = canvas_bounds().contains(mx, my) && !over_minimap
                && canvas_control_at(mx, my) == CanvasControlAction::None
                && !active_preview_layout().contains_outer(mx, my);
            const auto index = in_canvas ? canvas_node_at(mx, my) : std::nullopt;
            const auto* card = index ? find_inline_card(*index) : nullptr;
            const auto kind = card ? inline_preview_button_at(*card, mx, my) : std::nullopt;
            const bool same_button = kind && (select ? inline_comparison_select(*kind) == comparison_pressed_btn_
                : *kind == (swap ? InlinePreviewButtonKind::Swap : InlinePreviewButtonKind::Backdrop));
            if (card && same_button && card->node_id == comparison_drag_node_) {
                ::SetCursor(::LoadCursorW(nullptr, select ? IDC_ARROW : IDC_HAND));
                set_preview_button_hover(card->node_id, *kind, true);
            } else {
                clear_pointer_input_hint();
                set_preview_button_hover({});
            }
        }
        return;
    }
    if (drag_mode_ == DragMode::PreviewComparisonSplit) {
        const auto card = std::find_if(inline_cards_.begin(), inline_cards_.end(),
            [&](const InlineCard& c) { return c.node_id == comparison_drag_node_; });
        if (card != inline_cards_.end() && card->picture.valid()) {
            set_comparison_split(*card, (mx - card->picture.x0) / card->picture.width());
        }
        return;
    }
    if (drag_mode_ == DragMode::None || drag_mode_ == DragMode::CanvasControlButton) {
        const auto control = canvas_control_at(mx, my);
        if (chrome_.hovered_canvas_control != control) {
            chrome_.hovered_canvas_control = control;
            force_present_ = true;
        }
        if (drag_mode_ == DragMode::CanvasControlButton || control != CanvasControlAction::None || over_minimap || over_marquee) {
            set_preview_button_hover({});
            set_checkbox_hover({});
            set_inline_control_hover({});
            chrome_.hovered_port.reset();
            chrome_.hovered_edge_id.clear();
            if (chrome_.hovered_note_link.has_value()) {
                chrome_.hovered_note_link.reset();
                force_present_ = true;
            }
            chrome_.hovered_edge_unlink = false;
            chrome_.hovered_breakpoint_node_id.clear();
            return;
        }
    }

    if (drag_mode_ == DragMode::ResizePreviewSplit) {
        const auto area = canvas_area();
        const float scale = shell_scale();
        const float max_w = std::max(PreviewDockLayout::kMinPaneWidth,
                                      area.width() / scale - PreviewDockLayout::kMinCanvasWidth);
        preview_pane_width_dip_ = std::clamp((area.x1 - mx) / scale, PreviewDockLayout::kMinPaneWidth, max_w);
        update_preview_pane_layout();
        return;
    }

    if (drag_mode_ == DragMode::PanPreview) {
        const double dx = static_cast<double>(mx - drag_last_mx_);
        const double dy = static_cast<double>(my - drag_last_my_);
        drag_last_mx_ = mx;
        drag_last_my_ = my;
        if (maximized_preview_) {
            const double css_scale = shell_scale();
            force_present_ |= modal_preview_viewport_.pan_by(dx / css_scale, dy / css_scale);
        } else {
            preview_host_.pan_by(dx, dy);
        }
        return;
    }

    if (drag_mode_ == DragMode::ConnectPort) {
        const bool over_canvas = canvas_bounds().contains(mx, my) && !over_minimap
            && canvas_control_at(mx, my) == CanvasControlAction::None;
        (void)canvas_authoring_.on_mouse_move(
            controller_.store(), editor_catalog(), canvas_screen_viewport(),
            mx, my, canvas_hit_height(), chrome_, over_canvas);
        // The captured drag gets no WM_SETCURSOR: the old interface's arrow, a crosshair over a target point.
        ::SetCursor(::LoadCursorW(nullptr, chrome_.hovered_port ? IDC_CROSS : IDC_ARROW));
        update_canvas_drag_auto_pan(mx, my);
        synchronize_socket_tooltip();
        return;
    }

    if (drag_mode_ == DragMode::PanCanvas) {
        if (mx != drag_last_mx_ || my != drag_last_my_) pane_click_pending_ = false;
        const double dx = static_cast<double>(mx - drag_last_mx_);
        const double dy = static_cast<double>(my - drag_last_my_);
        drag_last_mx_ = mx;
        drag_last_my_ = my;
        controller_.pan_viewport(dx / shell_scale(), dy / shell_scale());
        return;
    }

    if (drag_mode_ == DragMode::MarqueeSelect) {
        if (marquee_phase_ == MarqueePhase::LeftPane) return;
        if (!canvas_bounds().contains(mx, my)) {
            // Leaving the React Flow pane commits the last visible box, even with the button held.
            marquee_phase_ = MarqueePhase::LeftPane;
            chrome_.selection_marquee = {};
            if (controller_.store().has_selection()) {
                chrome_.marquee_selection_revision = controller_.store().selection_revision();
            }
            return;
        }
        if (marquee_phase_ == MarqueePhase::ModifierReleased) return;
        chrome_.selection_marquee.active = true;
        chrome_.selection_marquee.x1 = mx;
        chrome_.selection_marquee.y1 = my;
        update_marquee_selection(mx, my);
        return;
    }

    if (drag_mode_ == DragMode::ResizeNote) {
        (void)update_active_note_resize_to_screen(mx, my);
        return;
    }

    if (drag_mode_ == DragMode::ScrollNoteThumb) {
        (void)update_active_note_scroll_thumb(my);
        return;
    }

    if (drag_mode_ == DragMode::DragNode && controller_.has_active_move_gesture()) {
        (void)update_active_node_drag_to_screen(mx, my);
        update_alt_wire_insertion_preview(mx, my);
        update_canvas_drag_auto_pan(mx, my);
        return;
    }

    // Idle hover updates (zero backend or preview mutexes acquired on mouse move).
    const auto btns = compute_toolbar_buttons(
        static_cast<float>(client_w_), static_cast<float>(client_h_),
        controller_.store(), cached_exec_snap_, chrome_
    );
    chrome_.hovered_action = hit_test_toolbar(btns, mx, my);

    const auto& active = active_preview_layout();
    if (maximized_preview_ || active.contains_outer(mx, my)) {
        if (!maximized_preview_) clear_pointer_input_hint();
        set_preview_button_hover({});
        set_note_mode_button_hover({});
        set_checkbox_hover({});
        if (maximized_preview_) refresh_inline_control_hover(mx, my);
        else set_inline_control_hover({});
        if (!maximized_preview_) preview_hovered_btn_ = active.hit_test_button(mx, my);
        chrome_.hovered_port.reset();
        chrome_.hovered_edge_id.clear();
        if (chrome_.hovered_note_link.has_value()) {
            chrome_.hovered_note_link.reset();
            force_present_ = true;
        }
        chrome_.hovered_edge_unlink = false;
        chrome_.hovered_breakpoint_node_id.clear();
        return;
    }
    preview_hovered_btn_ = PreviewDockButton::None;

    std::optional<UiChromeState::NoteLinkRef> next_note_link;
    std::optional<InlineNodeEditor::NoteModeButton> next_note_button;
    std::optional<PortRef> next_output_eye;
    std::string_view next_preview_node;
    InlinePreviewButtonKind next_preview_button = InlinePreviewButtonKind::Backdrop;
    std::optional<PortRef> next_checkbox;
    std::optional<UiChromeState::InlineControlHover> next_inline_control;
    if (chrome_.hovered_action == ToolbarAction::None && canvas_bounds().contains(mx, my)) {
        const Viewport vp = canvas_screen_viewport();
        if (!chrome_.canvas_interaction_locked) {
            const bool had_socket_hover = chrome_.hovered_port.has_value();
            update_edge_routing_hover(mx, my);
            if (chrome_.hovered_port && !had_socket_hover) {
                TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
                ::TrackMouseEvent(&leave);
            }
        } else {
            chrome_.hovered_port.reset();
            chrome_.hovered_edge_id.clear();
            chrome_.hovered_edge_unlink = false;
            chrome_.hovered_breakpoint_node_id.clear();
        }
        const auto hit_idx = chrome_.hovered_edge_id.empty() ? canvas_node_at(mx, my) : std::nullopt;
        if (hit_idx) {
            if (!chrome_.hovered_port) {
                next_output_eye = output_eye_at(*hit_idx, mx, my);
                if (const auto* card = find_inline_card(*hit_idx)) {
                    if (const auto kind = inline_preview_button_at(*card, mx, my)) {
                        next_preview_node = card->node_id;
                        next_preview_button = *kind;
                    }
                }
            }
            const auto& store = controller_.store();
            const NodeRecord& n = store.nodes()[*hit_idx];
            if (!chrome_.hovered_port && !n.is_locked && store.envelope().can_edit_and_save()) {
                if (const auto field = inline_field_at(*hit_idx, mx, my); field && !field->connected) {
                    if (field->checkbox_square.valid() && field->checkbox_square.contains(mx, my)) {
                        next_checkbox = PortRef{n.id, field->input->id, PortDirection::Input};
                    }
                    next_inline_control = field->hover_target(store.document_id(), n.id);
                    if (next_inline_control && next_inline_control->grouped_choice
                        && (!hover_footer || editor_toast_at(mx, my))) {
                        next_inline_control.reset();
                    }
                }
                if (!next_inline_control) next_inline_control = frame_seek_slider_hover_at(n, mx, my);
            }
            if (is_note_schema(n.schema_id)) {
                const auto& entry = synced_scene_geometry().nodes()[*hit_idx];
                if (!n.is_locked && store.envelope().can_edit_and_save()) {
                    const auto layout = project_note_layout(entry, vp);
                    if (const auto mode = hit_test_note_mode_button(layout, static_cast<float>(vp.zoom), mx, my)) {
                        next_note_button = InlineNodeEditor::NoteModeButton{store.document_id(), n.id, *mode};
                    }
                }
                if (!next_note_button && resolve_note_mode(n) == NoteEditorMode::Markdown) {
                    const auto sit = chrome_.note_scroll_offsets.find(n.id);
                    const float cur_scroll = (sit != chrome_.note_scroll_offsets.end()) ? std::max(0.0f, sit->second) : 0.0f;
                    if (const auto link_hit = hit_test_note_link(
                            entry, n, vp, editor_catalog(), font_atlas_, cur_scroll, mx, my)) {
                        next_note_link = UiChromeState::NoteLinkRef{n.id, link_hit->link_index};
                    }
                }
            }
        }
        const bool slider_hovered = next_inline_control && next_inline_control->is_slider();
        update_input_hint(mx, my, chrome_.hovered_port || slider_hovered ? std::nullopt : hit_idx);
    } else {
        clear_pointer_input_hint();
        chrome_.hovered_port.reset();
        chrome_.hovered_edge_id.clear();
        chrome_.hovered_edge_unlink = false;
        chrome_.hovered_breakpoint_node_id.clear();
    }
    if (chrome_.hovered_note_link != next_note_link) {
        chrome_.hovered_note_link = std::move(next_note_link);
        force_present_ = true;
    }
    set_output_eye_hover(std::move(next_output_eye));
    set_note_mode_button_hover(std::move(next_note_button));
    set_preview_button_hover(next_preview_node, next_preview_button);
    set_checkbox_hover(std::move(next_checkbox));
    set_inline_control_hover(std::move(next_inline_control));
}

void Win32App::on_mouse_up(float mx, float my, bool left_button) {
    stop_canvas_drag_auto_pan();
    clear_socket_tooltip();
    auto release_capture_guarded = [&]() {
        if (hwnd_ && ::GetCapture() == hwnd_) {
            ScopedBoolGuard guard(canceling_interaction_, true);
            ::ReleaseCapture();
        }
    };

    if (drag_mode_ == DragMode::PanCanvas) {
        const bool pane_click = left_button && pane_click_pending_ && ::GetCapture() == hwnd_
            && mx == drag_last_mx_ && my == drag_last_my_;
        if (controller_.viewport() != drag_start_viewport_) controller_.remember_viewport_move();
        drag_start_viewport_ = {};
        pane_click_pending_ = false;
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        if (pane_click) clear_pane_selection();
        if (canvas_bounds().contains(mx, my)) set_canvas_grab_cursor(false);
        return;
    }

    if (drag_mode_ == DragMode::EdgeUnlink) {
        if (!left_button) return;
        const bool captured = ::GetCapture() == hwnd_;
        const auto pressed = std::exchange(pressed_edge_unlink_, std::nullopt);
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        const auto& store = controller_.store();
        if (captured && pressed && pressed->document_id == store.document_id() && canvas_bounds().contains(mx, my)) {
            const auto hit = hit_test_edge_unlink_button(synced_scene_geometry(), store, canvas_screen_viewport(),
                chrome_, mx, my, canvas_hit_height());
            if (hit && hit->edge_id == pressed->edge_id) action_remove_edge(pressed->edge_id);
        }
        return;
    }

    if (drag_mode_ == DragMode::OutputEye) {
        const auto pressed = std::exchange(chrome_.pressed_output_eye, std::nullopt);
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        auto eye = output_eye_at(mx, my);
        if (pressed && eye == pressed) activate_output_eye(*pressed, true);
        set_output_eye_hover(std::move(eye));
        force_present_ = true;
        return;
    }
    if (drag_mode_ == DragMode::PanMinimap) {
        if (mx != drag_last_mx_ || my != drag_last_my_) on_mouse_move(mx, my);
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        graph_accessibility_.structure_changed();
        return;
    }
    if (drag_mode_ == DragMode::NodeFooter) {
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
            node_footer_input_.release(*this, mx, my);
        } else {
            node_footer_input_.reset(*this);
        }
        return;
    }
    if (drag_mode_ == DragMode::CanvasControlButton) {
        const auto pressed = chrome_.pressed_canvas_control;
        chrome_.pressed_canvas_control = CanvasControlAction::None;
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        force_present_ = true;
        if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_
            && canvas_control_at(mx, my) == pressed) {
            execute_canvas_control(pressed, (::GetKeyState(VK_CONTROL) & 0x8000) != 0);
        }
        return;
    }

    if (drag_mode_ == DragMode::ToolbarButton) {
        const ToolbarAction pressed = chrome_.pressed_action;
        chrome_.pressed_action = ToolbarAction::None;
        drag_mode_ = DragMode::None;
        release_capture_guarded();

        if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
            return;
        }
        const auto btns = compute_toolbar_buttons(
            static_cast<float>(client_w_), static_cast<float>(client_h_),
            controller_.store(), cached_exec_snap_, chrome_
        );
        if (hit_test_toolbar(btns, mx, my) == pressed) {
            execute_toolbar_action(pressed);
        }
        return;
    }

    if (drag_mode_ == DragMode::PreviewHeaderButton) {
        const PreviewDockButton pressed = preview_pressed_btn_;
        preview_pressed_btn_ = PreviewDockButton::None;
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        if (maximized_preview_) set_maximized_viewer_button_hover(maximized_viewer_button_at(mx, my));

        if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_
            && active_preview_layout().hit_test_button(mx, my) == pressed) {
            execute_preview_button(pressed);
        }
        return;
    }

    if (drag_mode_ == DragMode::MaximizePreview) {
        const auto pressed = std::exchange(pressed_preview_maximize_, std::nullopt);
        set_preview_button_hover({});
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_ && pressed) {
            if (const auto* over = inline_preview_maximize_at(mx, my)) {
                if (!pressed->same_stream(*over)) {
                    set_preview_button_hover(over->node_id, InlinePreviewButtonKind::Maximize);
                } else if (const auto index = controller_.store().find_node_index(over->node_id)) {
                    if (const auto* card = find_inline_card(*index)) {
                        open_maximized_preview(*over, card->layout.layout_output_id);
                    }
                }
            }
        }
        return;
    }

    if (drag_mode_ == DragMode::PreviewComparisonButton || drag_mode_ == DragMode::PreviewComparisonSplit) {
        const auto button = std::exchange(comparison_pressed_btn_, PreviewDockButton::None);
        const auto node_id = std::exchange(comparison_drag_node_, {});
        const auto draft = std::exchange(comparison_split_draft_, std::nullopt);
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        if (maximized_preview_) {
            set_maximized_viewer_button_hover(maximized_viewer_button_at(mx, my));
            force_present_ |= button == PreviewDockButton::Swap;
        }
        if (button != PreviewDockButton::None) {
            if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
                if (const auto* card = comparison_card_at(mx, my);
                    card && card->node_id == node_id && comparison_button_at(*card, mx, my) == button) {
                    execute_comparison_button(*card, button);
                } else if (button == PreviewDockButton::Backdrop) {
                    if (const auto* single = inline_preview_backdrop_at(mx, my);
                        single && single->node_id == node_id) {
                        execute_comparison_button(*single, button);
                    }
                }
            }
            if (button == PreviewDockButton::Backdrop && !maximized_preview_) {
                const auto* over = inline_preview_backdrop_at(mx, my, true);
                set_preview_button_hover(over ? std::string_view(over->node_id) : std::string_view{});
            } else if (button == PreviewDockButton::Swap && !maximized_preview_) {
                const bool inside = canvas_bounds().contains(mx, my) && !minimap_at(mx, my)
                    && canvas_control_at(mx, my) == CanvasControlAction::None
                    && !active_preview_layout().contains_outer(mx, my);
                const auto* over = inside ? comparison_card_at(mx, my) : nullptr;
                set_preview_button_hover(over && over->controls.swap.valid() && over->controls.swap.contains(mx, my)
                    ? std::string_view(over->node_id) : std::string_view{}, InlinePreviewButtonKind::Swap);
            }
        } else if (draft) {
            force_present_ = true;
            if (std::abs(*draft - comparison_split_start_) > 0.00001f
                && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
                const auto index = controller_.store().find_node_index(node_id);
                if (index && synced_scene_geometry().nodes()[*index].has_image_comparison) {
                    commit_comparison_split(node_id, *draft);
                }
            }
        }
        return;
    }

    if (drag_mode_ == DragMode::ConnectPort) {
        drag_mode_ = DragMode::None;
        release_capture_guarded();
        if (!canvas_bounds().contains(mx, my) || minimap_at(mx, my)
            || canvas_control_at(mx, my) != CanvasControlAction::None) {
            canvas_authoring_.cancel_drag(chrome_);
            return;
        }

        std::vector<AuthoringAction> actions;
        (void)canvas_authoring_.on_left_up(
            controller_.store(), editor_catalog(), canvas_screen_viewport(),
            mx, my, canvas_hit_height(), chrome_, actions
        );
        if (!actions.empty()) {
            dispatch_authoring_actions(actions);
        }
        return;
    }

    if (drag_mode_ == DragMode::MarqueeSelect) {
        if (!left_button) return;
        const bool inside = canvas_bounds().contains(mx, my);
        if (marquee_phase_ == MarqueePhase::ModifierReleased && inside
            && canvas_control_at(mx, my) == CanvasControlAction::None && !minimap_at(mx, my)
            && hit_test_canvas(synced_scene_geometry(), controller_.store(), canvas_screen_viewport(),
                mx, my, canvas_hit_height(), chrome_.selected_edge_ids()).kind == CanvasHitResult::Kind::None) {
            clear_pane_selection();
        }
        chrome_.selection_marquee = {};
        marquee_initial_selection_.clear();
        marquee_initial_edge_selection_.clear();
        marquee_last_node_indices_.clear();
        marquee_selection_synced_ = false;
        drag_mode_ = DragMode::None;
        release_capture_guarded();

        const bool retain_outline = marquee_phase_ != MarqueePhase::LeftPane || !inside;
        chrome_.marquee_selection_revision = retain_outline && controller_.store().has_selection()
            ? std::optional{controller_.store().selection_revision()} : std::nullopt;
        if (preview_host_.sync_selection_from_graph(controller_.store(), editor_catalog())) {
            poll_preview_updates_for_render();
            update_preview_pane_layout();
        }
        sync_authoring_panel_if_visible();
        return;
    }

    if (drag_mode_ == DragMode::ResizeNote) {
        if (mx != drag_last_mx_ || my != drag_last_my_) {
            (void)update_active_note_resize_to_screen(mx, my);
        }
        finish_or_cancel_note_resize(/*cancel=*/false);
        return;
    }

    if (drag_mode_ == DragMode::ScrollNoteThumb) {
        (void)update_active_note_scroll_thumb(my);
        finish_note_scroll_thumb();
        return;
    }

    if (drag_mode_ == DragMode::DragNode) {
        // d3-drag commits the last move. Keep the release sample for touch and pen.
        if (!node_drag_uses_css_mouse_coordinates_ && controller_.has_active_move_gesture()
            && (mx != drag_last_mx_ || my != drag_last_my_)) {
            (void)update_active_node_drag_to_screen(mx, my);
        }
        const bool moved = drag_moved_;
        if (!moved && left_button && node_drag_selection_ && controller_.has_active_move_gesture()
            && ::GetCapture() == hwnd_) {
            const auto hit = canvas_node_at(mx, my);
            if (hit && controller_.store().nodes()[*hit].id == node_drag_selection_->node) {
                (void)commit_node_drag_selection(/*starting_motion=*/false);
            }
        }
        node_drag_selection_.reset();
        const bool inserted_on_edge = moved && try_commit_alt_wire_insertion_on_drop(mx, my);
        if (moved && graph_pointer_tab_anchor_) graph_pointer_tab_anchor_->node_offset.reset();
        drag_mode_ = DragMode::None;
        drag_moved_ = false;
        drag_from_marquee_ = false;
        node_drag_started_with_control_ = false;
        drag_start_world_x_ = 0.0;
        drag_start_world_y_ = 0.0;
        drag_start_viewport_ = {};
        active_drag_session_id_ = 0;

        const bool committed = inserted_on_edge ? false : controller_.finish_move_gesture(true);
        release_capture_guarded();

        if (committed) {
            observe_authored_graph_change();
            record_edge_selection_checkpoint();
            cancel_pending_run_if_stale();
        }
        update_window_title();
        sync_authoring_panel_if_visible();
        return;
    }

    if (drag_mode_ != DragMode::None) {
        drag_mode_ = DragMode::None;
        drag_moved_ = false;
        marquee_initial_selection_.clear();
        marquee_initial_edge_selection_.clear();
        marquee_last_node_indices_.clear();
        marquee_selection_synced_ = false;
        chrome_.selection_marquee = {};
        active_drag_session_id_ = 0;
        release_capture_guarded();
    }
}

void Win32App::on_right_up(float mx, float my) {
    if (startup_splash_active_ || startup_failure_exit_pending_ || is_any_modal_open()
        || drag_mode_ != DragMode::None || frame_seek_press_ || widget_resize_
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    set_output_eye_hover({});
    node_footer_input_.reset(*this);
    if (minimap_at(mx, my)) return;
    if (!inline_node_editor_.finish_for_command(*this, false)) return;
    stop_viewport_zoom_motion();
    if (maximized_preview_) {
        if (const auto index = controller_.store().find_node_index(maximized_preview_->node_id)) {
            POINT point = maximized_viewer_presented_point(mx, my);
            if (::ClientToScreen(hwnd_, &point) && show_inline_field_context_menu(*index, mx, my, point)) return;
        }
        show_frame_seek_context_menu(mx, my);
        return;
    }
    show_canvas_or_preview_context_menu(mx, my);
}

StockContextMenuItem Win32App::graph_context_item(
    UINT command, std::string_view key, std::string_view fallback, std::string_view icon, bool enabled
) const {
    return {command, utf8_to_wide(translate(key, fallback)), {}, std::string(icon), enabled, false, {}};
}

UINT Win32App::track_graph_context_menu(POINT screen_point, std::span<const StockContextMenuItem> items,
                                       bool opened_by_keyboard) {
    if (is_any_modal_open() || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return 0;
    const auto theme = shell_.theme();
    ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
    return track_stock_context_menu(hwnd_, hinstance_, screen_point, shell_scale(), theme, items, opened_by_keyboard);
}

QueryInlinePopupPlacement Win32App::inline_popup_placement(const preview::PaneRect& field, bool clip_to_view) {
    return [this, field, origin = canvas_screen_viewport(), clip_to_view](UINT command) {
        if (command != 0) (void)apply_editor_zoom_command(command);
        const auto current = canvas_screen_viewport();
        const double factor = current.zoom / origin.zoom;
        const auto x = [&](float value) { return static_cast<float>(current.x + (value - origin.x) * factor); };
        const auto y = [&](float value) { return static_cast<float>(current.y + (value - origin.y) * factor); };
        preview::PaneRect projected{x(field.x0), y(field.y0), x(field.x1), y(field.y1)};
        if (clip_to_view) {
            const auto bounds = frame_seek_bounds();
            projected = {std::max(projected.x0, bounds.x0), std::max(projected.y0, bounds.y0),
                std::min(projected.x1, bounds.x1), std::min(projected.y1, bounds.y1)};
        }
        return InlinePopupPlacement{maximized_viewer_presented_rect(projected), shell_scale()};
    };
}

bool Win32App::apply_outgoing_list_choice(HWND popup) {
    if (is_any_modal_open() || editor_alert_hwnd_ || startup_splash_active_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) return false;
    const auto choice = take_outgoing_list_choice(hwnd_, popup);
    if (!choice) return false;
    const auto& id = choice->identity;
    const auto current_view = [&] {
        return id.view == controller_.store().document_id()
            && id.viewer_ticket == (maximized_preview_ ? maximized_view_ticket_ : 0u);
    };
    if (!current_view() || !inline_node_editor_.finish_for_command(*this, false)
        || !current_view() || ::GetActiveWindow() != hwnd_ || is_any_modal_open() || editor_alert_hwnd_) return false;
    const auto* node = controller_.store().find_node(id.item);
    if (!node || node->schema_id != id.node_schema || (!maximized_preview_ && node->is_collapsed)) return false;
    if (!inline_node_editor_.choose_option(*this, {id.view, id.item, id.input}, choice->value, true)) return false;
    graph_accessibility_focus_.reset();
    graph_pointer_tab_anchor_.reset();
    graph_accessibility_show_focus_ = false;
    force_present_ = true;
    return true;
}

std::optional<JsonValue> Win32App::choose_inline_input_popup(
    std::string_view node_id, const InputSchema& input, const NodeSelectedInputState& state, const JsonValue* selected,
    const preview::PaneRect& field
) {
    if (is_any_modal_open()) return std::nullopt;
    const bool simple = !inline_dropdown_use_list(input);
    const uint64_t document = controller_.store().document_id();
    if (const auto& closed = inline_select_reopen_suppressed_; simple && closed
        && closed->document == document && closed->node == node_id && closed->input == input.id) {
        return std::nullopt;
    }
    clear_input_hint();
    const auto catalog = editor_catalog_shared();
    InlineNodeEditor::Target origin{document, simple ? std::string(node_id) : std::string{}, input.id};
    const InlineSelectUpdate select_update = [this, document, &node = origin.node, input_id = origin.input](
        HWND popup, const JsonValue* value) {
        const bool expanded_changed = inline_select_popup_ != popup;
        inline_select_popup_ = popup;
        if (!popup) {
            chrome_.inline_select_preview.reset();
        } else if (value) {
            chrome_.inline_select_preview->provisional = *value;
        } else {
            chrome_.inline_select_preview.emplace(document, node, input_id, std::nullopt);
        }
        force_present_ = true;
        if (expanded_changed) notify_inline_select_expanded(document, node, input_id, popup != nullptr);
        // The normal presentation loop is inside this popup's message pump until it closes.
        if (value) submit_frame_if_changed(true);
    };
    std::optional<ListDropdownIdentity> identity;
    std::optional<InlineDropdownTabExit> tab_exit;
    std::optional<JsonValue> choice;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        std::optional<MSG> owner_input;
        if (!simple) {
            if (const auto* node = controller_.store().find_node(node_id)) {
                identity = ListDropdownIdentity{document, node->id, input.id,
                    maximized_preview_ ? maximized_view_ticket_ : 0u, node->schema_id};
            }
        }
        choice = show_inline_dropdown_popup(hwnd_, hinstance_, input, state, selected, inline_popup_placement(field, simple),
            shell_, *catalog, translator_, select_update, owner_input, identity, maximized_preview_ ? nullptr : &tab_exit);
        if (owner_input) pending_inline_select_input_ = InlineSelectOwnerInput{*owner_input, std::move(origin)};
        if (simple && chrome_.alt_held && !query_key_modifiers().alt) on_alt_key_transition(false);
    }
    if (!tab_exit || !identity || maximized_preview_ || is_any_modal_open() || modal_loop_depth_ > 0
        || editor_alert_hwnd_ || ::GetActiveWindow() != hwnd_ || !::IsWindowEnabled(hwnd_)) return choice;

    const auto& id = *identity;
    const auto* node = controller_.store().find_node(id.item);
    if (!node || node->is_collapsed || node->schema_id != id.node_schema) return choice;
    const InlineNodeEditor::Target target{id.view, id.item, id.input};
    const auto current_field = InlineNodeEditor::locate(*this, target);
    if (!current_field || !is_inline_dropdown_trigger(*current_field->input)
        || !inline_dropdown_searchable(*current_field->input)) return choice;

    // The searchable list sits after the workspace in stock's focus order.
    if (*tab_exit == InlineDropdownTabExit::Backward) {
        focus_graph_accessibility_input(id.view, id.item, id.input);
    } else if (!shell_.focus_from_graph(false)) {
        advance_graph_tab(std::nullopt, false);
    }
    return choice;
}

bool Win32App::inline_select_is_open(uint64_t document, std::string_view node_id, int input_id) const noexcept {
    return document == controller_.store().document_id()
        && chrome_.inline_select_preview && chrome_.inline_select_preview->matches(document, node_id, input_id)
        && inline_select_popup_ && ::IsWindow(inline_select_popup_);
}

bool Win32App::close_inline_select(uint64_t document, std::string_view node_id, int input_id) {
    if (!inline_select_is_open(document, node_id, input_id)) return false;
    ::SendMessageW(inline_select_popup_, WM_CLOSE, 0, 0);
    return true;
}

std::optional<std::string> Win32App::browse_inline_input_path(
    const InputSchema& input, std::string_view current, std::string_view initial_directory
) {
    if (is_any_modal_open()) return std::nullopt;
    OpenDialogResult result;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        result = browse_node_input_path(hwnd_, input, current, initial_directory, &open_dialog_session_);
    }
    if (!result.error.empty() && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_) {
        set_notice(std::move(result.error), true);
    }
    if (result.path.empty()) return std::nullopt;
    return path_to_utf8(result.path);
}

void Win32App::edit_inline_input_color(
    uint64_t document, std::string_view node, const InputSchema& input, ColorValue initial,
    const preview::PaneRect& field,
    const std::function<bool(const ColorValue&)>& apply
) {
    if (is_any_modal_open()) return;
    clear_input_hint();
    std::optional<MSG> outside_press;
    {
        ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
        outside_press = edit_inline_color(
            hwnd_, hinstance_, document, node, input, initial,
            inline_popup_placement(field), apply, shell_, translator_, resolved_theme_
        );
    }
    if (outside_press && ::IsWindow(outside_press->hwnd)) {
        ::TranslateMessage(&*outside_press);
        ::DispatchMessageW(&*outside_press);
    }
}

void Win32App::on_mouse_wheel(float mx, float my, int delta, bool horizontal, UINT key_state) {
    if (startup_splash_active_ || startup_failure_exit_pending_ || node_docs_.is_open()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || delta == 0) {
        return;
    }
    const bool ctrl = (key_state & MK_CONTROL) != 0;
    const bool shift = (key_state & MK_SHIFT) != 0;
    // React Flow's Space temporarily enables panOnScroll. Control activates zoom on Windows.
    const bool pan = !ctrl && (::GetKeyState(VK_SPACE) & 0x8000) != 0
        && (shift || classify_window_focus_kind(hwnd_, ::GetFocus()) != FocusTargetKind::TextEdit);
    if (horizontal && (!pan || shift)) return;
    node_footer_input_.close_menu(*this);
    node_footer_input_.clear_hover(*this);
    set_output_eye_hover({});
    if (widget_resize_) return;
    const double steps = static_cast<double>(delta) / static_cast<double>(WHEEL_DELTA);
    const auto dom_wheel = [&] {
        auto wheel = windows_wheel_delta(delta, horizontal);
        // Chromium scales pixel deltas to device pixels, then Blink divides by DPR.
        // Page deltas bypass the first scale, but Blink still divides them by DPR.
        wheel.amount /= wheel.by_page ? shell_scale() : renderer_zoom_factor();
        return wheel;
    };
    if (minimap_at(mx, my)) {
        if (!horizontal) {
            const auto wheel = dom_wheel();
            const auto canvas = canvas_overlay_bounds(canvas_bounds());
            // MiniMap's stock zoomStep=3 scales the same DOM wheel amount around the graph center.
            if (wheel.amount != 0.0) {
                zoom_canvas_at(canvas.center_x(), canvas.center_y(),
                    std::exp2(-3.0 * wheel.amount * (wheel.by_page ? 1.0 : 0.002)));
            }
        }
        return;
    }
    if (!horizontal && frame_seek_wheel(mx, my, delta)) return;

    const auto& active = active_preview_layout();
    if (maximized_preview_) {
        const auto& pane = active.image_rect;
        if (!horizontal && active.contains_image(mx, my) && pane.valid() && modal_preview_info_.has_image) {
            const auto wheel = dom_wheel();
            if (wheel.amount != 0.0) {
                const double css_scale = shell_scale();
                // Stock MaximizedImage uses deltaY directly, including when its unit is pages.
                force_present_ |= zoom_view_at((mx - pane.center_x()) / css_scale, (my - pane.center_y()) / css_scale,
                    std::exp(-wheel.amount * 0.0015), wheel_zoom_input(delta, ctrl), maximized_view_ticket_);
            }
        }
        return;
    }
    if (active.contains_outer(mx, my)) {
        if (!horizontal && active.contains_image(mx, my) && preview_has_ready_image_) {
            preview_host_.zoom_at(mx, my, std::pow(1.15, steps));
        }
        return;
    }

    if (!canvas_bounds().contains(mx, my) || drag_mode_ == DragMode::MarqueeSelect) return;
    if (drag_mode_ == DragMode::None) {
        const Viewport vp = canvas_screen_viewport();
        if (const auto hit_idx = canvas_node_at(mx, my)) {
            const NodeRecord& n = controller_.store().nodes()[*hit_idx];
            if (is_note_schema(n.schema_id)) {
                const auto& entry = synced_scene_geometry().nodes()[*hit_idx];
                const NoteNodeScreenLayout note_layout = project_note_layout(entry, vp);
                if (note_layout.body.contains(mx, my)) {
                    if (horizontal || !wheel_scrolls_vertical_pane(key_state)) return;
                    stop_viewport_zoom_motion();
                    scroll_note_with_wheel(n, entry, vp, delta);
                    // Match stock className="nodrag nowheel": never zoom canvas when wheeling inside Note body.
                    return;
                }
            }
        }
    }
    stop_note_wheel_scroll();
    const auto wheel = dom_wheel();
    if (wheel.amount == 0.0) return;
    bool changed = false;
    if (pan) {
        stop_viewport_zoom_motion();
        pane_search_.dismiss(true);
        const double distance = -0.5 * wheel.amount;
        changed = horizontal || shift ? controller_.pan_viewport(distance, 0.0) : controller_.pan_viewport(0.0, distance);
        if (changed) controller_.remember_viewport_move();
    } else {
        changed = zoom_canvas_at(mx, my, std::exp2(-wheel.amount * (wheel.by_page ? 1.0 : 0.002)),
            wheel_zoom_input(delta, ctrl));
    }
    if (changed) {
        if (drag_mode_ == DragMode::DragNode) {
            // A wheel gesture moves the view. The next mouse move updates the held card.
            if (!node_drag_uses_css_mouse_coordinates_ && controller_.has_active_move_gesture()
                && (pan || mx != drag_last_mx_ || my != drag_last_my_)) {
                (void)update_active_node_drag_to_screen(mx, my);
            }
        } else if (drag_mode_ == DragMode::ResizeNote) {
            (void)update_active_note_resize_to_screen(mx, my);
        } else if (drag_mode_ == DragMode::ConnectPort || (chrome_.hovered_port && !viewport_zoom_motion_)) {
            on_mouse_move(mx, my);
        }
    }
}

bool Win32App::handle_stock_accelerator_keydown(const MSG& msg) {
    if (!hwnd_ || msg.message != WM_KEYDOWN || startup_failure_exit_pending_) {
        return false;
    }
    if (accessibility::native_text_composing(msg.hwnd)) {
        return false;
    }
    const KeyModifiers mods = query_key_modifiers();

    const StockAcceleratorMatch match = match_stock_accelerator(
        hwnd_,
        msg.hwnd,
        msg.wParam,
        mods,
        recent_files_.size()
    );
    if (match.kind == StockAcceleratorMatch::Kind::None
        || (node_docs_.is_open() && !is_editor_zoom_command(match.command_id))
        || (!stock_renderer_menu_enabled() && match.command_id != kStockCmdViewFullscreen)) {
        return false;
    }
    if (match.kind == StockAcceleratorMatch::Kind::TextSelectAll) {
        ::SendMessageW(msg.hwnd, EM_SETSEL, 0, static_cast<LPARAM>(-1));
        return true;
    }
    if (match.commit_inline_edit) {
        if (!inline_node_editor_.finish_for_command(*this)) {
            return true;
        }
    }
    on_menu_command(match.command_id);
    return true;
}

void Win32App::on_key_down(WPARAM vk, bool repeated) {
    if (startup_splash_active_ || startup_failure_exit_pending_
        || closing_for_render_release_ || destroy_window_called_
        || fatal_exit_pending_ || is_any_modal_open()) {
        return;
    }
    if (widget_resize_ && vk == VK_ESCAPE) {
        finish_widget_resize(false);
        return;
    }
    if (accessibility::native_text_composing(::GetFocus())) return;
    if (vk == VK_ESCAPE && !maximized_preview_
        && (drag_mode_ == DragMode::PreviewComparisonSplit || drag_mode_ == DragMode::OutputEye
            || drag_mode_ == DragMode::EdgeUnlink)) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/false);
        return;
    }
    const KeyModifiers mods = query_key_modifiers();
    if (mods.alt || mods.altgr) return;
    const bool ctrl = mods.command_ctrl();
    const bool shift = mods.shift;
    if (!ctrl && on_comparison_split_key(vk)) return;
    if (maximized_preview_) {
        if (!ctrl && (graph_accessibility_show_focus_ || inline_node_editor_.button_focused_ || vk == VK_TAB)
            && on_graph_accessibility_key(vk, shift, repeated)) return;
        if (!ctrl && frame_seek_key(vk, shift)) return;
        if (!graph_accessibility_show_focus_ && !ctrl && on_graph_accessibility_key(vk, shift, repeated)) return;
        if (!ctrl) {
            if (vk == VK_ESCAPE) {
                if (preview_fullscreen_) {
                    toggle_preview_fullscreen();
                    return;
                }
                graph_accessibility_show_focus_ = true;
                request_close_maximized_preview();
            }
            if (vk == 'F') toggle_preview_fullscreen();
        }
        return;
    }

    if (node_footer_input_.on_key(*this, vk, ctrl, shift)) return;
    if (!ctrl && vk != VK_TAB && drag_mode_ == DragMode::None && frame_seek_key(vk, shift)) return;
    if (ctrl && vk == VK_TAB && drag_mode_ == DragMode::None && shell_.focus_from_graph(shift)) return;
    if (!ctrl && vk == VK_SPACE && on_graph_checkbox_space(true, repeated)) return;
    if (!ctrl && on_graph_accessibility_key(vk, shift)) return;
    if (vk == VK_TAB && drag_mode_ == DragMode::None && shell_.focus_from_graph(shift)) return;
    if (!ctrl && drag_mode_ == DragMode::None && inline_node_editor_.on_canvas_key(*this, vk, shift)) {
        return;
    }
    if (vk == VK_SPACE) return;

    if (!ctrl && vk == VK_ESCAPE) {
        cancel_format_chain();
        // React Flow leaves its mouse drag active on Escape and commits its last move on release.
        if (drag_mode_ == DragMode::DragNode || drag_mode_ == DragMode::MarqueeSelect) return;
        if (drag_mode_ == DragMode::ResizeNote) {
            finish_or_cancel_note_resize(/*cancel=*/true);
            return;
        }
        if (drag_mode_ == DragMode::ScrollNoteThumb) {
            finish_note_scroll_thumb();
            return;
        }
    }

    // Direct stock accelerator fallback (for synthetic/relayed WM_KEYDOWN to main HWND).
    {
        const StockAcceleratorMatch match = match_stock_accelerator(hwnd_, hwnd_, vk, mods, recent_files_.size());
        if (match.kind == StockAcceleratorMatch::Kind::Command) {
            if (match.commit_inline_edit) {
                if (!inline_node_editor_.finish_for_command(*this)) {
                    return;
                }
            }
            on_menu_command(match.command_id);
            return;
        }
    }

    // Escape clears a click-to-connect anchor. Delete / Backspace removes graph selection.
    {
        std::vector<AuthoringAction> actions;
        const bool handled = canvas_authoring_.on_key_down(
            controller_.store(), editor_catalog(), canvas_screen_viewport(),
            static_cast<uint32_t>(vk), ctrl, shift,
            visible_canvas_width(), static_cast<float>(client_h_),
            chrome_, actions
        );
        if (handled) {
            if (drag_mode_ == DragMode::ConnectPort && !canvas_authoring_.is_dragging_connection()) {
                stop_canvas_drag_auto_pan();
                clear_socket_tooltip();
                drag_mode_ = DragMode::None;
                if (hwnd_ && ::GetCapture() == hwnd_) {
                    ScopedBoolGuard guard(canceling_interaction_, true);
                    ::ReleaseCapture();
                }
            }
            if (!actions.empty()) {
                for (auto& action : actions) {
                    if (action.kind == AuthoringAction::Kind::OpenPalette) action.has_world_pos = false;
                }
                dispatch_authoring_actions(actions);
            }
            return;
        }
    }

    // Stock ReactFlow keyboard node movement: Arrow keys move selected unlocked nodes when canvas is unlocked.
    if (mods.unmodified_or_shift() && !chrome_.canvas_interaction_locked
        && can_nudge_canvas_selection()) {
        const double base_step = (settings_.snap_to_grid && settings_.snap_to_grid_amount >= 1)
            ? static_cast<double>(settings_.snap_to_grid_amount)
            : 5.0;
        const double step = shift ? (base_step * 4.0) : base_step;
        if (vk == VK_LEFT)  { action_nudge_selected(-step, 0.0); return; }
        if (vk == VK_RIGHT) { action_nudge_selected(step, 0.0); return; }
        if (vk == VK_UP)    { action_nudge_selected(0.0, -step); return; }
        if (vk == VK_DOWN)  { action_nudge_selected(0.0, step); return; }
    }
}

void Win32App::on_menu_command(UINT id, bool from_control_click) {
    if (startup_failure_exit_pending_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (is_editor_zoom_command(id)) {
        if (stock_renderer_menu_enabled() && accepts_editor_zoom()) (void)apply_editor_zoom_command(id);
        return;
    }
    if (node_docs_.is_open()) {
        if (id == kStockCmdFileExit) {
            ::PostMessageW(hwnd_, WM_CLOSE, 0, 0);
        } else if (id == kEditorShellDocumentationCommand) {
            node_docs_.close();
        }
        return;
    }
    if (!stock_renderer_menu_enabled()) {
        if (editor_alert_hwnd_ && (!::IsWindowEnabled(editor_alert_hwnd_) || !::IsWindowEnabled(hwnd_))) return;
        switch (id) {
            case kStockCmdFileExit:
                if (editor_alert_hwnd_) return;
                break;
            case kStockCmdViewFullscreen:
            case kStockCmdHelpHomepage:
            case kStockCmdHelpGitHub:
            case kStockCmdHelpDiscord:
            case kStockCmdHelpAbout:
            case kStockCmdHelpReleaseNotes:
            case kStockCmdHelpOpenLogsFolder:
            case kStockCmdHelpReportIssue:
                break;
            default:
                return;
        }
    }

    // Coordinated Settings modal trigger (WM_COMMAND 7202, owned by Settings worker).
    if (id == kStockCmdSettings) {
        if (!is_any_modal_open() && inline_node_editor_.finish_for_command(*this)) {
            action_open_settings(SettingsModalTab::Appearance, !from_control_click);
        }
        return;
    }
    // Coordinated Dependency Manager modal trigger (WM_COMMAND 7204).
    if (id == kEditorShellDependenciesCommand) {
        if (!is_any_modal_open() && inline_node_editor_.finish_for_command(*this)) {
            request_dependency_manager(!from_control_click);
        }
        return;
    }
    if (id == kEditorShellFilterLibraryCommand) {
        if (!is_any_modal_open() && inline_node_editor_.finish_for_command(*this)) {
            request_filter_library(std::exchange(filter_library_request_entry_, {}));
        }
        return;
    }
    // The header's update button reopens the prompt for the known release.
    if (id == kEditorShellUpdateCommand) {
        if (update_release_ && !update_dialog_hwnd_ && !is_any_modal_open()
            && inline_node_editor_.finish_for_command(*this)) {
            show_update_dialog();
        }
        return;
    }

    if (is_any_modal_open() && !editor_alert_hwnd_) {
        return;
    }

    if (id >= kStockCmdFileOpenRecentBase && id < kStockCmdFileOpenRecentEnd) {
        action_open_recent(static_cast<size_t>(id - kStockCmdFileOpenRecentBase));
        return;
    }

    // Focus-aware text editing: when a Win32 EDIT control has focus (e.g. InlineNodeEditor or
    // Nodes sidebar search), Edit > Undo / Redo / Cut / Copy / Paste operate on that text control.
    const FocusTargetState focus = inspect_focus_target(hwnd_);
    if (focus.is_text_edit() && dispatch_text_edit_command(focus, id)) {
        return;
    }

    switch (id) {
        case kStockCmdFileNew: action_new(); break;
        case kStockCmdFileOpen: action_open_dialog(); break;
        case kStockCmdFileClearRecent: action_clear_recent(); break;
        case kStockCmdFileExample: action_open_example(); break;
        case kStockCmdFileSave: action_save(); break;
        case kStockCmdFileSaveAs: action_save_as(); break;
        case kStockCmdFileExportForSharing: action_export_for_sharing(); break;
        case kStockCmdFileExportViewportPng: action_export_viewport(false); break;
        case kStockCmdFileExportViewportClipboard: action_export_viewport(true); break;
        case kStockCmdFileExit: ::PostMessageW(hwnd_, WM_CLOSE, 0, 0); break;

        case kStockCmdEditAddNode:
            if (pane_search_.visible()) {
                pane_search_.dismiss(true);
            } else {
                open_palette_at(std::nullopt);
            }
            break;
        case kStockCmdEditInspector:
            if (authoring_panel_.is_inspector_visible()) {
                authoring_panel_.hide_inspector(true);
            } else {
                open_inspector();
            }
            break;
        case kStockCmdEditUndo: action_undo(); break;
        case kStockCmdEditRedo: action_redo(); break;
        case kStockCmdEditCut: action_cut(); break;
        case kStockCmdEditCopy: action_copy(); break;
        case kStockCmdEditPaste: action_paste(); break;
        case kStockCmdEditDuplicate:
            inline_node_editor_.finish(*this, true);
            action_duplicate(false);
            break;
        case kStockCmdEditDuplicateWithConnections:
            inline_node_editor_.finish(*this, true);
            action_duplicate(true);
            break;
        case kStockCmdEditFormatChain: action_format_chain(); break;
        case kStockCmdEditSelectAll: action_select_all(); break;
        case kStockCmdEditDelete: action_delete_selected(); break;
        case kStockCmdEditToggleLock: action_toggle_lock_selected(); break;
        case kStockCmdEditToggleDisable: action_toggle_disable_selected(); break;

        case kStockCmdChainRun: action_run(); break;
        case kStockCmdChainPause: action_pause(); break;
        case kStockCmdChainPauseResume: action_pause_resume(); break;
        case kStockCmdChainStop: action_stop(); break;
        case kStockCmdChainStartBackend: {
            if (cached_dep_snap_.mutation_in_progress) {
                set_notice("Cannot restart backend while installing or uninstalling dependencies.", true);
                break;
            }
            clear_notices();
            pending_run_ = {};
            BackendLaunchOptions launch = startup_opts_.backend;
            launch.report_missing_as_error = true;
            start_backend(std::move(launch));
            refresh_io_status();
            break;
        }

        case kStockCmdViewReload: action_view_reload(false); break;
        case kStockCmdViewForceReload: action_view_reload(true); break;
        case kStockCmdViewFit: action_fit_view(); break;
        case kStockCmdViewFullscreen: action_toggle_fullscreen(); break;
        case kStockCmdViewTogglePreview: action_toggle_preview_pane(); break;
        case kStockCmdViewPreviewFit: action_preview_fit(); break;
        case kStockCmdViewPreviewActual: action_preview_actual(); break;
        case kStockCmdViewPreviewNextOutput: action_preview_cycle_output(+1); break;
        case kStockCmdViewPreviewPrevOutput: action_preview_cycle_output(-1); break;
        case kStockCmdViewPreviewBackdrop: action_preview_cycle_backdrop(); break;
        case kStockCmdViewPreviewAutoFollow: action_preview_auto_follow(); break;
        case kStockCmdViewPreviewClear: action_preview_clear(); break;

        case kStockCmdHelpHomepage: action_help_open_url(kStockUrlHomepage); break;
        case kStockCmdHelpGitHub: action_help_open_url(kStockUrlGitHub); break;
        case kStockCmdHelpDiscord: action_help_open_url(kStockUrlDiscord); break;
        case kStockCmdHelpAbout: action_help_about(); break;
        case kStockCmdHelpReleaseNotes: action_help_open_url(kStockUrlReleaseNotes); break;
        case kStockCmdHelpCheckForUpdates: action_help_check_for_updates(); break;
        case kStockCmdHelpCollectSystemInfo: action_help_collect_system_info(); break;
        case kStockCmdHelpOpenLogsFolder: action_help_open_logs_folder(); break;
        case kStockCmdHelpReportIssue: action_help_open_url(kStockUrlReportIssue); break;

        case kEditorShellDocumentationCommand: action_open_documentation(std::nullopt); break;
        case kEditorShellSupportCommand: action_open_support(); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// On-Demand Frame & Atomic Preview Submission to RenderWorker
// ---------------------------------------------------------------------------

void Win32App::append_docked_preview(FrameScene& scene, preview::PreviewDisplayInfo info, bool viewer_underlay) {
    if (!preview_dock_.visible) return;
    preview::PreviewDrawParams draw{};
    uint32_t draw_slot = preview::kMaxPreviewTextureSlots;
    uint64_t draw_gen = 0u;
    if (owns_uploaded_provisional_dock(info)
        && preview_host_.build_draw_params(client_w_, client_h_, draw, &*provisional_dock_producer_)) {
        draw_slot = preview::kProvisionalDockTextureSlot;
        draw_gen = provisional_dock_texture_gen_;
    } else if (owns_uploaded_preview(info)
        && preview_host_.build_draw_params(client_w_, client_h_, draw, &*preview_texture_producer_)) {
        draw_slot = 0u;
        draw_gen = preview_texture_gen_;
    }
    info.has_image = draw_slot != preview::kMaxPreviewTextureSlots;
    const auto hovered = viewer_underlay ? PreviewDockButton::None : preview_hovered_btn_;
    const auto pressed = viewer_underlay ? PreviewDockButton::None : preview_pressed_btn_;
    const std::string node_title = resolve_node_title(controller_.store(), editor_catalog(), info.node_id);
    append_preview_dock_chrome(scene, font_atlas_, preview_dock_, info, node_title, hovered, pressed, &resolved_theme_);
    if (info.has_image) scene.preview_draws.push_back({draw_slot, draw_gen, draw});
}

void Win32App::submit_frame_if_changed(bool force) {
    if (render_lifecycle_ != RenderLifecycle::Ready
        || closing_for_render_release_
        || destroy_window_called_
        || fatal_exit_pending_
        || client_w_ == 0
        || client_h_ == 0) {
        return;
    }

    if (startup_splash_active_) {
        ensure_splash_logo_textures();
        StartupSplashParams splash{};
        splash.viewport_width = client_w_;
        splash.viewport_height = client_h_;
        splash.content_top = shell_.menu_bar_height();
        splash.scale = shell_scale();
        const bool splash_is_dark = !resolved_theme_.is_light;
        splash.overall_progress = splash_anim_timer_active_
            ? splash_logo_progress_.sample(cached_exec_snap_.startup.overall_progress, ::GetTickCount64())
            : splash_logo_progress_.displayed();
        splash.status_progress = cached_exec_snap_.startup.status_progress;
        splash.dash_phase = splash_dash_phase_;
        splash.status_text = current_splash_status_text();
        splash.bg_texture_generation = splash_bg_texture_gen_;
        splash.front_texture_generation = splash_front_texture_gen_;

        const bool has_preview_op = has_preview_updates(pending_render_preview_updates_);
        const bool need_draw = force || force_present_ || has_preview_op || !last_submitted_.valid
            || !last_submitted_.startup_splash_active
            || last_submitted_.width != client_w_
            || last_submitted_.height != client_h_
            || last_submitted_.dpi_scale != splash.scale
            || last_submitted_.splash_is_dark != splash_is_dark
            || last_submitted_.splash_overall_progress != splash.overall_progress
            || last_submitted_.splash_status_progress != splash.status_progress
            || last_submitted_.splash_dash_phase != splash.dash_phase
            || last_submitted_.splash_status_text != splash.status_text
            || last_submitted_.splash_bg_gen != splash.bg_texture_generation
            || last_submitted_.splash_front_gen != splash.front_texture_generation;
        if (!need_draw) {
            return;
        }

        RenderFrameSubmission submission;
        submission.scene = build_startup_splash_scene(font_atlas_, splash, resolved_theme_);
        submission.frame_seq = ++next_submit_frame_seq_;
        if (has_preview_op) {
            submission.preview_updates = std::exchange(pending_render_preview_updates_, {});
        }
        if (!render_worker_.submit_frame(std::move(submission))) {
            return;
        }

        has_submitted_first_frame_ = true;
        last_submitted_ = SubmittedState{};
        last_submitted_.valid = true;
        last_submitted_.startup_splash_active = true;
        last_submitted_.width = client_w_;
        last_submitted_.height = client_h_;
        last_submitted_.dpi_scale = splash.scale;
        last_submitted_.splash_is_dark = splash_is_dark;
        last_submitted_.splash_overall_progress = splash.overall_progress;
        last_submitted_.splash_status_progress = splash.status_progress;
        last_submitted_.splash_dash_phase = splash.dash_phase;
        last_submitted_.splash_status_text = std::move(splash.status_text);
        last_submitted_.splash_bg_gen = splash.bg_texture_generation;
        last_submitted_.splash_front_gen = splash.front_texture_generation;
        force_present_ = false;
        return;
    }

    const auto& store = controller_.store();
    clamp_canvas_scroll();
    if (!maximized_preview_) synchronize_inline_control_hover();
    if (pane_search_anchor_ && pane_search_.visible()
        && (pane_search_runtime_revision_ != store.runtime_output_revision()
            || pane_search_catalog_revision_ != editor_catalog_rev_)) {
        pane_search_runtime_revision_ = store.runtime_output_revision();
        pane_search_catalog_revision_ = editor_catalog_rev_;
        pane_search_.set_candidates(editor_catalog_,
            pane_palette_candidates(store, editor_catalog(), pane_search_anchor_));
    }
    inline_node_editor_.synchronize(*this);
    node_footer_input_.synchronize(*this);
    canvas_authoring_.refresh_connection_draft(controller_.store(), editor_catalog(),
        canvas_screen_viewport(), canvas_hit_height(), chrome_);
    synchronize_socket_tooltip();
    const uint64_t preview_rev = preview_host_.ui_revision();
    const bool err_banner = has_active_error_banner();
    const bool has_preview_op = has_preview_updates(pending_render_preview_updates_);
    const float dock_w = preview_dock_.visible ? preview_dock_.outer_rect.width() : 0.0f;

    if (shell_.active()) {
        sync_shell_header();
        sync_shell_usage_source();
    }

    // Use cached_exec_snap_, editor_catalog_, and lock-free preview_host_.ui_revision() directly
    // (zero backend/catalog snapshotting per frame).
    const bool need_draw = force || force_present_ || has_preview_op || !last_submitted_.valid
        || last_submitted_.startup_splash_active
        || last_submitted_.store_rev != controller_.store().revision()
        || last_submitted_.viewport != controller_.viewport()
        || last_submitted_.canvas_scroll != canvas_scroll_
        || last_submitted_.exec_rev != cached_exec_snap_.revision
        || last_submitted_.catalog_rev != editor_catalog_rev_
        || last_submitted_.width != client_w_
        || last_submitted_.height != client_h_
        || last_submitted_.hovered != chrome_.hovered_action
        || last_submitted_.pressed != chrome_.pressed_action
        || last_submitted_.io_status != chrome_.io_status
        || last_submitted_.notice != chrome_.local_notice
        || last_submitted_.has_local_error != chrome_.has_local_error
        || last_submitted_.has_error_banner != err_banner
        || last_submitted_.edge_selection_revision != chrome_.edge_selection_revision()
        || last_submitted_.hovered_edge_id != chrome_.hovered_edge_id
        || last_submitted_.hovered_breakpoint_node_id != chrome_.hovered_breakpoint_node_id
        || last_submitted_.hovered_edge_unlink != chrome_.hovered_edge_unlink
        || last_submitted_.colliding_edge_id != chrome_.colliding_edge_id
        || last_submitted_.colliding_node_id != chrome_.colliding_node_id
        || last_submitted_.alt_held != chrome_.alt_held
        || !same_optional_port(last_submitted_.hovered_port, chrome_.hovered_port)
        || !same_connection_draft(last_submitted_.connection_draft, chrome_.connection_draft)
        || !same_selection_marquee(last_submitted_.selection_marquee, chrome_.selection_marquee)
        || last_submitted_.preview_ui_rev != preview_rev
        || last_submitted_.preview_texture_gen != preview_texture_gen_
        || last_submitted_.provisional_dock_texture_gen != provisional_dock_texture_gen_
        || last_submitted_.provisional_inline_texture_gen != provisional_inline_texture_gen_
        || last_submitted_.preview_dock_visible != preview_dock_.visible
        || last_submitted_.preview_dock_width != dock_w
        || last_submitted_.preview_hovered_btn != preview_hovered_btn_
        || last_submitted_.preview_pressed_btn != preview_pressed_btn_
        || last_submitted_.settings_rev != settings_revision_
        || last_submitted_.animation_phase != chrome_.animation_phase
        || last_submitted_.canvas_right_inset != dock_w
        || last_submitted_.dpi_scale != chrome_.dpi_scale
        || last_submitted_.hovered_canvas_control != chrome_.hovered_canvas_control
        || last_submitted_.pressed_canvas_control != chrome_.pressed_canvas_control
        || last_submitted_.canvas_interaction_locked != chrome_.canvas_interaction_locked
        || last_submitted_.maximized_preview_active != maximized_preview_.has_value()
        || last_submitted_.hovered_note_link != chrome_.hovered_note_link
        || last_submitted_.focused_note_link != chrome_.focused_note_link
        || last_submitted_.scrolling_note_node_id != chrome_.scrolling_note_node_id;

    if (!need_draw) {
        synchronize_input_hint();
        return;
    }

    synchronize_node_selection_motion(store);
    chrome_.canvas_right_inset = dock_w;
    auto pinfo = update_preview_pane_layout();
    const Viewport viewport = canvas_screen_viewport();
    const auto prior_viewer_buttons = preview_modal_.buttons;
    const auto prior_viewer_swap = maximized_preview_ && !inline_cards_.empty()
        ? inline_cards_.front().controls.swap : preview::PaneRect{};
    update_inline_card_previews(viewport);
    update_vsview_cards(viewport);
    chrome_.inline_previews.clear();
    std::vector<ScenePreviewDraw> modal_draws;
    bool modal_comparison_pictures = false;
    const auto clip = canvas_bounds();
    const float zoom = static_cast<float>(viewport.zoom);
    const float modal_scale = shell_scale();
    const auto viewer_bounds = editor_content_area();
    layout_maximized_frame_seek(viewer_bounds, modal_scale);
    const auto update_modal_layout = [&](float size_caption_width) {
        preview_modal_ = compute_maximized_preview_layout(viewer_bounds, modal_scale, size_caption_width);
        if (maximized_frame_seek_.footer.valid()) {
            preview_modal_.image_rect.y1 = maximized_frame_seek_.footer.y0;
            preview_modal_.footer_rect = maximized_frame_seek_.footer;
        }
    };
    if (maximized_preview_) {
        modal_preview_info_ = {};
        modal_preview_info_.backdrop = pinfo.backdrop;
        modal_preview_size_caption_.clear();
        update_modal_layout(0.0f);
    }
    for (auto& card : inline_cards_) {
        const auto& a = inline_frames_[card.slot_a];
        const bool prov_a = owns_uploaded_provisional_inline(a);
        const auto& tex_a = prov_a ? a.provisional_texture : a.texture;
        const auto [a_src_w, a_src_h] = effective_inline_source_dims(a, prov_a);
        auto pane = card.layout.pane;
        auto scissor = clip;
        const bool modal = maximized_preview_.has_value();
        const auto shares_modal_stream = [&](const preview::PreviewTextureMetadata& texture, int output) {
            if (!maximized_preview_) return false;
            const auto& producer = texture.producer;
            return texture.valid && producer.document_revision == maximized_preview_->document_revision
                && producer.node_id == maximized_preview_->node_id && producer.output_id == output;
        };
        const bool primary_current = !modal || shares_modal_stream(tex_a, card.primary);
        if (modal) {
            modal_preview_info_.node_id = card.node_id;
            modal_preview_info_.output_id = card.primary;
            modal_preview_info_.source_width = a_src_w;
            modal_preview_info_.source_height = a_src_h;
            modal_preview_info_.source_channels = tex_a.source_channels;
            modal_preview_info_.texture_width = tex_a.texture_width;
            modal_preview_info_.texture_height = tex_a.texture_height;
            modal_preview_info_.has_image = primary_current;
            modal_preview_info_.is_loading = !tex_a.valid && a.loading;
            modal_preview_info_.backdrop = pinfo.backdrop;
            modal_preview_info_.zoom_mode = modal_preview_viewport_.mode();
            modal_preview_info_.showing_provisional = prov_a && primary_current;
            modal_preview_info_.provisional_slot = preview::kProvisionalInlineTextureSlot;
            if (modal_preview_info_.showing_provisional) {
                modal_preview_info_.provisional_producer = tex_a.producer;
            }
            if (a.texture.valid) {
                modal_preview_info_.displayed_producer = a.texture.producer;
            }
            pane = scissor = preview_modal_.image_rect;
            const auto layout = modal_preview_viewport_.resolve_layout(pane, a_src_w, a_src_h, modal_scale);
            if (primary_current && layout.valid) {
                modal_preview_info_.zoom_percent = preview::MaximizedPreviewViewport::real_size_percent(layout);
                const auto percent = std::to_string(modal_preview_info_.zoom_percent);
                if (tex_a.texture_width > 0u && tex_a.texture_width < a_src_w) {
                    const auto width = std::to_string(tex_a.texture_width);
                    modal_preview_size_caption_ = translate_format("outputs.largeImage.zoomOfPreview",
                        "{{percent}} % (preview {{width}} px)", {{"percent", percent}, {"width", width}});
                } else {
                    modal_preview_size_caption_ = percent + " %";
                }
                update_modal_layout(measure_node_header_text_width(modal_preview_size_caption_,
                    kMaximizedPreviewCaptionSize * modal_scale, font_atlas_, TextWeight::SemiBold));
            }
            const float left = preview_modal_.header_rect.x0 + 8.0f * modal_scale;
            // Stock CompareToolbar and Spacer share the room before the first viewer action.
            const auto& actual = preview_modal_.buttons[0].rect;
            const auto& first_action = actual.valid() ? actual : preview_modal_.buttons[2].rect;
            const float right = (left + first_action.x0) * 0.5f - 8.0f * modal_scale;
            card.controls = card.secondary
                ? layout_preview_comparison_controls(
                    {left, preview_modal_.header_rect.y0 + 4.0f * modal_scale,
                        right, preview_modal_.header_rect.y1 - 4.0f * modal_scale}, modal_scale, false)
                : PreviewComparisonControls{};
            card.picture = layout.image_rect;
        } else {
            card.picture = contain_preview(pane, a_src_w, a_src_h, zoom);
        }
        auto visual = card_preview_visual(card, pane, scissor, pinfo.backdrop, !modal,
            modal ? modal_scale : zoom, static_cast<float>(controller_.viewport().zoom));
        if (modal) {
            if (primary_current) {
                const auto& b = inline_frames_[card.slot_b];
                const bool prov_b = card.secondary.has_value() && !prov_a && owns_uploaded_provisional_inline(b);
                const auto& tex_b = prov_b ? b.provisional_texture : b.texture;
                if (card.secondary && !shares_modal_stream(tex_b, *card.secondary)) {
                    if (visual.draws.size() > 1u) {
                        visual.draws.erase(visual.draws.begin() + 1, visual.draws.end());
                    }
                    card.comparison_split = {};
                } else {
                    modal_comparison_pictures = visual.has_comparison_pictures;
                }
                // The viewer picture area and chrome share stock's --window-bg token.
                const auto& background = resolved_theme_.window_bg;
                const float checker_scale = modal_scale * static_cast<float>(modal_preview_viewport_.view().zoom);
                for (auto& draw : visual.draws) {
                    draw.params.theme_bg_color[0] = background.r;
                    draw.params.theme_bg_color[1] = background.g;
                    draw.params.theme_bg_color[2] = background.b;
                    draw.params.theme_bg_color[3] = background.a;
                    draw.params.theme_bg_from_scene = true;
                    if (modal_comparison_pictures) {
                        // The checker follows the viewer transform and centers on each picture.
                        draw.params.checker_size_px *= checker_scale;
                        draw.params.checker_centered_on_image = true;
                    }
                }
                modal_draws = std::move(visual.draws);
            } else {
                card.comparison_split = {};
            }
        } else {
            chrome_.inline_previews.push_back(std::move(visual));
        }
    }

    if (maximized_preview_) {
        synchronize_inline_control_hover();
        const auto same_button = [](const PreviewHeaderButtonRect& a, const PreviewHeaderButtonRect& b) {
            return a.action == b.action && a.enabled == b.enabled && a.rect == b.rect;
        };
        const auto viewer_swap = inline_cards_.empty() ? preview::PaneRect{} : inline_cards_.front().controls.swap;
        if (drag_mode_ == DragMode::None && !frame_seek_press_ && !is_any_modal_open()
            && (maximized_preview_needs_initial_focus_ || prior_viewer_swap != viewer_swap
                || !std::ranges::equal(prior_viewer_buttons, preview_modal_.buttons, same_button))) {
            POINT cursor{};
            if (::GetCursorPos(&cursor) && ::WindowFromPoint(cursor) == hwnd_ && ::ScreenToClient(hwnd_, &cursor)) {
                const auto [x, y] = maximized_viewer_layout_point(static_cast<float>(cursor.x), static_cast<float>(cursor.y));
                set_maximized_viewer_button_hover(maximized_viewer_button_at(x, y));
            } else {
                set_maximized_viewer_button_hover(PreviewDockButton::None);
            }
        }
        initialize_maximized_preview_focus();
    } else {
        synchronize_inline_preview_buttons();
        // The restored opener can start its focus delay once the graph buttons are current.
        if (std::exchange(preview_opener_hint_pending_, false)) update_focused_input_hint();
    }
    // Preview buttons can move or disappear as the current frame resolves its pictures.
    synchronize_input_hint();
    chrome_.progress_sample_time = std::chrono::steady_clock::now();
    sample_control_motion(chrome_.progress_sample_time);
    std::optional<MaximizedViewerComposition> viewer;
    if (maximized_viewer_motion_) {
        const auto& motion = *maximized_viewer_motion_;
        const auto opacity = motion.last_frame_seq
            ? editor_modal_motion::sample(motion.fade, chrome_.progress_sample_time).opacity : motion.fade.initial_opacity;
        viewer.emplace();
        viewer->pose = maximized_viewer_pose(viewer_bounds, opacity);
        if (opacity < 1.0f && !shell_.paint_viewer_underlay(viewer->shell)) {
            if (motion.fade.exiting) {
                close_maximized_preview();
                return;
            }
            stop_maximized_viewer_motion();
            if (inline_node_editor_.edit_) inline_node_editor_.synchronize(*this);
            viewer.reset();
        }
    }
    const bool translucent_viewer = viewer && viewer->pose.opacity < 1.0f;
    if (translucent_viewer) {
        // Use admitted resident card images while the editor is showing through the viewer.
        // The maximized viewer still owns the active preview requests.
        std::vector<InlineCard> underlay_cards;
        collect_inline_cards(scene_geometry_, viewport, clip, false, underlay_cards);
        for (auto& card : underlay_cards) {
            (void)inline_preview_source(card, card.primary, &card.slot_a);
            if (card.secondary) (void)inline_preview_source(card, *card.secondary, &card.slot_b);
            const auto& image = inline_frames_[card.slot_a];
            const auto [width, height] = effective_inline_source_dims(image, owns_uploaded_provisional_inline(image));
            card.picture = contain_preview(card.layout.pane, width, height, zoom);
            chrome_.inline_previews.push_back(card_preview_visual(card, card.layout.pane, clip, pinfo.backdrop, true,
                zoom, static_cast<float>(controller_.viewport().zoom)));
        }
    }
    FrameScene scene = maximized_preview_ && !translucent_viewer ? FrameScene{} : build_frame_scene(
        scene_geometry_,
        controller_.store(),
        viewport,
        editor_catalog(),
        cached_exec_snap_,
        chrome_,
        font_atlas_,
        client_w_,
        client_h_
    );
    if (!maximized_preview_) {
        inline_node_editor_.append_keyboard_focus(*this, scene);
        node_footer_input_.append_overlays(*this, scene);
        append_socket_tooltip(scene);
        append_chakra_menu_shadow(scene, pane_search_.bounds(), shell_scale(), resolved_theme_.is_light);
        append_chakra_menu_shadow(scene, shell_.updates_popover_bounds(), shell_scale(), resolved_theme_.is_light);
    }

    RenderFrameSubmission submission;
    if (maximized_preview_) {
        if (viewer) {
            if (translucent_viewer) append_docked_preview(scene, pinfo, true);
            viewer->viewer_begin = {scene.chrome_rects.size(), scene.chrome_glyphs.size(),
                                    scene.chrome_text_runs.size(), scene.preview_draws.size()};
            const auto& edit = inline_node_editor_.maximized_edit_layout_;
            if (inline_node_editor_.edit_ && edit.valid()) {
                const auto shown = project_maximized_viewer_rect(edit, viewer->pose);
                const auto& shown_viewer = viewer->pose.presented_bounds;
                const float x = std::round(shown.x0);
                const float y = std::round(shown.y0);
                const preview::PaneRect opening{
                    std::max(x, std::ceil(shown_viewer.x0)), std::max(y, std::ceil(shown_viewer.y0)),
                    std::min(std::max(x + 1.0f, std::round(shown.x1)), std::floor(shown_viewer.x1)),
                    std::min(std::max(y + 1.0f, std::round(shown.y1)), std::floor(shown_viewer.y1))};
                if (opening.valid()) viewer->native_edit_bounds = opening;
            }
            scene.maximized_viewer = std::move(viewer);
        }
        scene.viewport_width = client_w_;
        scene.viewport_height = client_h_;
        append_maximized_preview_chrome(scene, font_atlas_, preview_modal_, modal_preview_info_,
            viewer_button_tints_, modal_scale, resolved_theme_, preview_fullscreen_.has_value(), modal_preview_size_caption_);
        const auto append_button_halo = [&](PreviewDockButton button, const preview::PaneRect& bounds) {
            append_chakra_focus_shadow(scene, bounds, modal_scale, 6.0f,
                viewer_button_halos_[static_cast<size_t>(button)], true);
        };
        for (const auto& button : preview_modal_.buttons) {
            if (button.enabled) append_button_halo(button.action, button.rect);
        }
        if (!inline_cards_.empty()) {
            const auto& card = inline_cards_.front();
            if (modal_comparison_pictures && !modal_draws.empty()
                && append_preview_comparison_captions(scene, font_atlas_, modal_draws.front().params,
                    card.label_a, card.label_b, modal_scale, false)) {
                scene.chrome_z_layers.push_back({
                    .rect_count = scene.chrome_rects.size(),
                    .glyph_count = scene.chrome_glyphs.size(),
                    .text_run_count = scene.chrome_text_runs.size(),
                });
            }
            append_preview_comparison_split(scene, card.comparison_split, modal_scale, false);
            const auto swap_index = static_cast<size_t>(PreviewDockButton::Swap);
            const bool swap_enabled = controller_.store().envelope().can_edit_and_save();
            append_preview_comparison_controls(scene, font_atlas_, card.controls, card.label_a, card.label_b,
                modal_scale, modal_scale, false, resolved_theme_, 1.0f, {},
                swap_enabled ? viewer_button_tints_[swap_index] : PreviewButtonTint{}, viewer_comparison_select_tints_);
            if (swap_enabled) append_button_halo(PreviewDockButton::Swap, card.controls.swap);
        }
        append_maximized_frame_seek(scene, modal_scale);
        scene.preview_draws.insert(scene.preview_draws.end(),
            std::make_move_iterator(modal_draws.begin()), std::make_move_iterator(modal_draws.end()));
    } else {
        append_docked_preview(scene, pinfo, false);
    }
    append_graph_accessibility_focus(scene);
    append_editor_toasts(scene);
    update_graph_accessibility_events();

    // If a prior submitted error banner has not yet presented and this newer submission no longer
    // displays that failure, reset its presentation target so a newer frame overwriting the 1-slot
    // mailbox can never falsely confirm that the old failure was shown.
    if (!unrendered_save_failures_.empty()) {
        const uint64_t presented_seq = render_worker_.last_presented_frame_seq();
        for (auto& f : unrendered_save_failures_) {
            if (f.presented_target_frame_seq != 0u
                && presented_seq < f.presented_target_frame_seq
                && !(chrome_.has_local_error && chrome_.local_notice == f.message)) {
                f.presented_target_frame_seq = 0u;
            }
        }
    }

    const uint64_t submit_seq = ++next_submit_frame_seq_;
    const bool viewer_composited = scene.maximized_viewer.has_value();
    const auto next_progress_change = scene.next_progress_change;
    submission.scene = std::move(scene);
    submission.frame_seq = submit_seq;
    if (has_preview_updates(pending_render_preview_updates_)) {
        submission.preview_updates = std::exchange(pending_render_preview_updates_, {});
    }

    // RenderWorker preserves the texture updates if a resize supersedes this scene.
    if (!render_worker_.submit_frame(std::move(submission))) {
        return;
    }

    schedule_node_progress_change(next_progress_change);
    if (viewer_composited && maximized_viewer_motion_ && !maximized_viewer_motion_->first_frame_seq)
        maximized_viewer_motion_->first_frame_seq = submit_seq;
    if (viewport_zoom_motion_) viewport_zoom_motion_->awaited_frame_seq = submit_seq;
    if (chrome_.has_local_error && !chrome_.local_notice.empty() && !unrendered_save_failures_.empty()) {
        for (auto& f : unrendered_save_failures_) {
            if (f.presented_target_frame_seq == 0u && f.message == chrome_.local_notice) {
                f.presented_target_frame_seq = submit_seq;
            }
        }
    }

    has_submitted_first_frame_ = true;
    last_submitted_.valid = true;
    last_submitted_.startup_splash_active = false;
    last_submitted_.store_rev = controller_.store().revision();
    last_submitted_.viewport = controller_.viewport();
    last_submitted_.canvas_scroll = canvas_scroll_;
    last_submitted_.exec_rev = cached_exec_snap_.revision;
    last_submitted_.catalog_rev = editor_catalog_rev_;
    last_submitted_.width = client_w_;
    last_submitted_.height = client_h_;
    last_submitted_.hovered = chrome_.hovered_action;
    last_submitted_.pressed = chrome_.pressed_action;
    last_submitted_.io_status = chrome_.io_status;
    last_submitted_.notice = chrome_.local_notice;
    last_submitted_.has_local_error = chrome_.has_local_error;
    last_submitted_.has_error_banner = err_banner;
    last_submitted_.edge_selection_revision = chrome_.edge_selection_revision();
    last_submitted_.hovered_edge_id = chrome_.hovered_edge_id;
    last_submitted_.hovered_breakpoint_node_id = chrome_.hovered_breakpoint_node_id;
    last_submitted_.hovered_edge_unlink = chrome_.hovered_edge_unlink;
    last_submitted_.colliding_edge_id = chrome_.colliding_edge_id;
    last_submitted_.colliding_node_id = chrome_.colliding_node_id;
    last_submitted_.alt_held = chrome_.alt_held;
    last_submitted_.hovered_port = chrome_.hovered_port;
    last_submitted_.connection_draft = chrome_.connection_draft;
    last_submitted_.selection_marquee = chrome_.selection_marquee;
    // A decode can finish after this scene sampled the card slots. Acknowledge only
    // the revision that triggered this frame so its notification still causes a drain.
    last_submitted_.preview_ui_rev = preview_rev;
    last_submitted_.seek_layout_revision = chrome_.seek_layout_revision();
    last_submitted_.progress_layout_revision = scene_geometry_.progress_layout_revision();
    last_submitted_.preview_texture_gen = preview_texture_gen_;
    last_submitted_.provisional_dock_texture_gen = provisional_dock_texture_gen_;
    last_submitted_.provisional_inline_texture_gen = provisional_inline_texture_gen_;
    last_submitted_.preview_dock_visible = preview_dock_.visible;
    last_submitted_.preview_dock_width = preview_dock_.visible ? preview_dock_.outer_rect.width() : 0.0f;
    last_submitted_.preview_hovered_btn = preview_hovered_btn_;
    last_submitted_.preview_pressed_btn = preview_pressed_btn_;
    last_submitted_.settings_rev = settings_revision_;
    last_submitted_.animation_phase = chrome_.animation_phase;
    last_submitted_.canvas_right_inset = dock_w;
    last_submitted_.dpi_scale = chrome_.dpi_scale;
    last_submitted_.hovered_canvas_control = chrome_.hovered_canvas_control;
    last_submitted_.pressed_canvas_control = chrome_.pressed_canvas_control;
    last_submitted_.canvas_interaction_locked = chrome_.canvas_interaction_locked;
    last_submitted_.maximized_preview_active = maximized_preview_.has_value();
    last_submitted_.hovered_note_link = chrome_.hovered_note_link;
    last_submitted_.focused_note_link = chrome_.focused_note_link;
    last_submitted_.scrolling_note_node_id = chrome_.scrolling_note_node_id;
    force_present_ = false;
}

// ---------------------------------------------------------------------------
// Win32 Window Procedure & Application Message Pump
// ---------------------------------------------------------------------------

void Win32App::refresh_text_display_settings(HWND hwnd) {
    force_present_ = true;
    if (render_lifecycle_ != RenderLifecycle::Ready && render_lifecycle_ != RenderLifecycle::Initializing) return;
    render_worker_.notify_text_display_settings_changed();
    // A synchronous broadcast can be dispatched inside a blocked GetMessage.
    // WM_PAINT wakes both the normal pump and nested move/size or modal loops.
    ::InvalidateRect(hwnd, nullptr, FALSE);
}

LRESULT CALLBACK Win32App::wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    Win32App* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<Win32App*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<Win32App*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT Win32App::wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg == kWmOutgoingListChoice) return apply_outgoing_list_choice(reinterpret_cast<HWND>(wparam));
    if (const auto reply = graph_accessibility_.message(msg, wparam, lparam)) return *reply;
    if (msg == WM_UNICHAR && wparam == UNICODE_NOCHAR && vsview_has_keyboard_focus()) return TRUE;
    if (msg >= WM_KEYFIRST && msg <= WM_UNICHAR && on_vsview_key(msg, wparam)) return 0;
    if (editor_alert_hwnd_ && msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST) return 0;
    const auto mouse_in_layout = [&] {
        advance_maximized_viewer_motion();
        return maximized_viewer_layout_point(static_cast<float>(GET_X_LPARAM(lparam)),
                                              static_cast<float>(GET_Y_LPARAM(lparam)));
    };
    const auto over_dismissible_toast = [&](float x, float y) {
        const auto* toast = editor_toast_at(x, y);
        return toast && toast->has_accessible_close();
    };
    switch (msg) {
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK: {
            if (maximized_preview_) {
                const auto [x, y] = mouse_in_layout();
                update_viewer_pointer_hint(x, y);
            } else {
                const float x = static_cast<float>(GET_X_LPARAM(lparam));
                const float y = static_cast<float>(GET_Y_LPARAM(lparam));
                if (!keep_preview_hint_on_press(x, y)) clear_input_hint(true);
            }
            break;
        }
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
            clear_input_hint(true);
            break;
        case WM_MOUSEWHEEL:
        case WM_MOUSEHWHEEL:
            if (!maximized_preview_) clear_input_hint(true);
            break;
        case WM_MOUSELEAVE:
            clear_pointer_input_hint();
            break;
        case WM_KILLFOCUS:
        case WM_CANCELMODE:
        case WM_ENTERMENULOOP:
            clear_input_hint();
            break;
        case WM_MOVE:
        case WM_SIZE:
        case WM_DPICHANGED:
            if (maximized_preview_) {
                if (input_hint_) input_hint_->anchor = {};
                if (secondary_viewer_hint_) secondary_viewer_hint_->anchor = {};
            } else {
                clear_input_hint();
            }
            break;
        default: break;
    }
    switch (msg) {
        case WM_ERASEBKGND:
            return 1; // Vulkan clears entire swapchain; avoid Win32 GDI flicker.
        case WM_MOUSEACTIVATE:
            if (inline_select_popup_ && ::IsWindow(inline_select_popup_)
                && reinterpret_cast<HWND>(wparam) == hwnd && LOWORD(lparam) == HTCLIENT
                && (HIWORD(lparam) == WM_LBUTTONDOWN || HIWORD(lparam) == WM_LBUTTONDBLCLK)) {
                // Keep the picker active until its pump can classify this original press.
                return MA_NOACTIVATE;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_SETCURSOR: {
            // A child window (node search popup, right-click menus, field editors) passes this message up before
            // using its own cursor; the canvas decides only for its own client area.
            if (reinterpret_cast<HWND>(wparam) != hwnd) return FALSE;
            if (LOWORD(lparam) == HTCLIENT && !startup_splash_active_
                && !startup_failure_exit_pending_
                && !closing_for_render_release_ && !fatal_exit_pending_) {
                if (!editor_toasts_.empty() && drag_mode_ == DragMode::None && ::GetCapture() != hwnd_) {
                    POINT cursor{};
                    if (::GetCursorPos(&cursor) && ::ScreenToClient(hwnd_, &cursor)) {
                        const auto [x, y] = maximized_viewer_layout_point(
                            static_cast<float>(cursor.x), static_cast<float>(cursor.y));
                        if (const auto* toast = editor_toast_at(x, y)) {
                            ::SetCursor(::LoadCursorW(nullptr, toast->close.contains(x, y) ? IDC_HAND : IDC_ARROW));
                            return TRUE;
                        }
                    }
                }
                if (drag_mode_ == DragMode::ConnectPort) {
                    ::SetCursor(::LoadCursorW(nullptr, chrome_.hovered_port ? IDC_CROSS : IDC_ARROW));
                    return TRUE;
                }
                if (drag_mode_ == DragMode::None && !maximized_preview_ && chrome_.hovered_port) {
                    // Every connection point, connected or not, is a crosshair; a connected input's field beside it
                    // shows "not allowed" through the field rule below.
                    const auto& store = controller_.store();
                    const NodeRecord* node = store.find_node(chrome_.hovered_port->node_id);
                    if (node && !node->is_locked && store.envelope().can_edit_and_save()) {
                        ::SetCursor(::LoadCursorW(nullptr, IDC_CROSS));
                        return TRUE;
                    }
                }
                if (drag_mode_ == DragMode::PanCanvas) {
                    set_canvas_grab_cursor(true);
                    return TRUE;
                }
                if (drag_mode_ == DragMode::MarqueeSelect) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
                    return TRUE;
                }
                if (drag_mode_ == DragMode::DragNode) {
                    // The pointer stays over what it pressed: a multi-selection's box keeps React Flow's
                    // `grab`, a node's inner elements their `cursor: default`.
                    if (drag_from_marquee_) set_canvas_grab_cursor(false);
                    else ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
                    return TRUE;
                }
                if (drag_mode_ == DragMode::ResizeNote) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_SIZENWSE));
                    return TRUE;
                }
                if (drag_mode_ == DragMode::PreviewComparisonSplit) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_SIZEWE));
                    return TRUE;
                }
                if (drag_mode_ == DragMode::ScrollNoteThumb) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                    return TRUE;
                }
                POINT pt{};
                if (::GetCursorPos(&pt) && ::ScreenToClient(hwnd, &pt)) {
                    advance_maximized_viewer_motion();
                    const auto [fx, fy] = maximized_viewer_layout_point(static_cast<float>(pt.x), static_cast<float>(pt.y));
                    if (preview_dock_.visible
                        && (drag_mode_ == DragMode::ResizePreviewSplit
                            || preview_dock_.contains_splitter(fx, fy))) {
                        ::SetCursor(::LoadCursorW(nullptr, IDC_SIZEWE));
                        return TRUE;
                    }
                    if (drag_mode_ == DragMode::None && marquee_selection_contains(fx, fy)) {
                        const auto& store = controller_.store();
                        const bool movable = store.envelope().can_edit_and_save()
                            && std::ranges::any_of(store.selected_node_indices(),
                                [&](size_t i) { return !store.nodes()[i].is_locked; });
                        if (movable) set_canvas_grab_cursor(false);
                        else ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
                        return TRUE;
                    }
                    const auto over_comparison_split = [fx, fy](const InlineCard& card) {
                        const auto& hit = card.comparison_split.hit;
                        return hit.valid() && hit.contains(fx, fy);
                    };
                    if (drag_mode_ == DragMode::None && std::ranges::any_of(inline_cards_, over_comparison_split)
                        && (maximized_preview_ || (canvas_bounds().contains(fx, fy)
                            && canvas_control_at(fx, fy) == CanvasControlAction::None && !minimap_at(fx, fy)))) {
                        if (const auto* card = comparison_card_at(fx, fy); card && over_comparison_split(*card)) {
                            ::SetCursor(::LoadCursorW(nullptr, IDC_SIZEWE));
                            return TRUE;
                        }
                    }
                    if (const auto action = drag_mode_ == DragMode::None ? canvas_control_at(fx, fy)
                            : CanvasControlAction::None; action != CanvasControlAction::None) {
                        // React Flow's control buttons: the pointer, and the panel's arrow when disabled.
                        const bool enabled = canvas_control_enabled(action,
                            canvas_screen_viewport().zoom / chrome_.dpi_scale, !synced_scene_geometry().empty());
                        ::SetCursor(::LoadCursorW(nullptr, enabled ? IDC_HAND : IDC_ARROW));
                        return TRUE;
                    }
                    if (widget_resize_cursor(fx, fy)) return TRUE;
                    if (const auto hit = vsview_at(fx, fy); hit && hit->toggle) {
                        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                        return TRUE;
                    }
                    if (!maximized_preview_ && drag_mode_ == DragMode::None
                        && canvas_bounds().contains(fx, fy)) {
                        const Viewport vp = canvas_screen_viewport();
                        if (const auto hit_idx = canvas_node_at(fx, fy)) {
                            const auto& store = controller_.store();
                            const NodeRecord& n = store.nodes()[*hit_idx];
                            const bool over_canvas_control = canvas_control_at(fx, fy) != CanvasControlAction::None
                                || minimap_at(fx, fy);
                            if (!over_canvas_control) {
                                if (const auto* card = find_inline_card(*hit_idx)) {
                                    if (const auto kind = inline_preview_button_at(*card, fx, fy)) {
                                        const bool select = inline_comparison_select(*kind) != PreviewDockButton::None;
                                        ::SetCursor(::LoadCursorW(nullptr, select ? IDC_ARROW : IDC_HAND));
                                        return TRUE;
                                    }
                                }
                                if (output_eye_at(*hit_idx, fx, fy)
                                    || inline_preview_backdrop_on_node(*hit_idx, fx, fy, true)) {
                                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                                    return TRUE;
                                }
                                if (const auto field = inline_field_at(*hit_idx, fx, fy)) {
                                    const auto& input = *field->input;
                                    const bool dropdown = is_inline_dropdown_trigger(input);
                                    if (field->on_slider_track || dropdown || input.kind == "text"
                                        || input.kind == "file" || input.kind == "directory"
                                        || field->checkbox_square.valid()) {
                                        const bool editable = !field->connected && !n.is_locked && store.envelope().can_edit_and_save();
                                        const auto cursor = input.kind == "text" ? IDC_IBEAM
                                            : dropdown && !inline_dropdown_use_list(input) ? IDC_ARROW : IDC_HAND;
                                        ::SetCursor(::LoadCursorW(nullptr, editable ? cursor : IDC_NO));
                                        return TRUE;
                                    }
                                }
                                // The old interface's add-input control is a button, which the global
                                // `cursor: default` rule exempts, so it keeps the pointer of a button.
                                const auto& geometry = synced_scene_geometry();
                                const auto& entry = geometry.nodes()[*hit_idx];
                                for (uint32_t i = 0; i < entry.optional_button_count; ++i) {
                                    const auto& button = geometry.optional_input_buttons()[entry.optional_button_begin + i];
                                    if (project_optional_input_button(entry, button, vp).contains(fx, fy)) {
                                        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                                        return TRUE;
                                    }
                                }
                                // The header's collapse chevron is a button too, and the footer's run switch
                                // declares `cursor: pointer`.
                                const auto chevron = project_node_header_layout(entry, vp, 0.0f).chevron;
                                const auto footer = node_footer_input_.locate(*this, *hit_idx);
                                if ((!is_note_schema(n.schema_id) && !is_breakpoint_node(n)
                                        && chevron.valid() && chevron.contains(fx, fy))
                                    || (footer && footer->layout.mode.valid() && footer->layout.mode.contains(fx, fy))) {
                                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                                    return TRUE;
                                }
                            }
                            if (is_note_schema(n.schema_id)) {
                                const auto& entry = synced_scene_geometry().nodes()[*hit_idx];
                                const NoteNodeScreenLayout note_layout = project_note_layout(entry, vp);
                                if (!n.is_locked && controller_.store().envelope().can_edit_and_save()
                                    && note_layout.resize_handle.contains(fx, fy)) {
                                    ::SetCursor(::LoadCursorW(nullptr, IDC_SIZENWSE));
                                    return TRUE;
                                }
                                if (note_layout.edit_button.contains(fx, fy)
                                    || note_layout.markdown_button.contains(fx, fy)) {
                                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                                    return TRUE;
                                }
                                if (chrome_.editing_note_node_id != n.id && note_layout.body.contains(fx, fy)) {
                                    const auto sit = chrome_.note_scroll_offsets.find(n.id);
                                    const float cur_scroll = (sit != chrome_.note_scroll_offsets.end())
                                        ? std::max(0.0f, sit->second) : 0.0f;
                                    const NoteScrollbarLayout sb = compute_note_scrollbar_layout(
                                        entry, n, vp, editor_catalog(), font_atlas_, cur_scroll, false
                                    );
                                    if (sb.visible && (sb.thumb.contains(fx, fy) || sb.track.contains(fx, fy))) {
                                        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                                        return TRUE;
                                    }
                                    if (resolve_note_mode(n) == NoteEditorMode::Markdown
                                        && hit_test_note_link(entry, n, vp, editor_catalog(), font_atlas_, cur_scroll, fx, fy).has_value()) {
                                        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                                        return TRUE;
                                    }
                                }
                            }
                            // Every other part of a node, its header included, is an element of the old
                            // interface's node that declares `cursor: default` over React Flow's `grab`: the
                            // window class's arrow.
                        } else if (!active_preview_layout().contains_outer(fx, fy)
                            && canvas_control_at(fx, fy) == CanvasControlAction::None && !minimap_at(fx, fy)
                            && !chrome_.hovered_port && !chrome_.hovered_edge_unlink
                            && chrome_.hovered_breakpoint_node_id.empty() && chrome_.hovered_edge_id.empty()) {
                            if (query_key_modifiers().shift && !chrome_.canvas_interaction_locked) {
                                ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                            } else {
                                set_canvas_grab_cursor(false);
                            }
                            return TRUE;
                        }
                    }
                    if (drag_mode_ == DragMode::None && !maximized_preview_ && !chrome_.canvas_interaction_locked
                        && (chrome_.hovered_edge_unlink || !chrome_.hovered_breakpoint_node_id.empty()
                            || !chrome_.hovered_edge_id.empty())) {
                        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                        return TRUE;
                    }
                }
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_ENABLE:
            update_menu_states(nullptr);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_NCPAINT:
        case WM_NCACTIVATE: {
            const LRESULT result = ::DefWindowProcW(hwnd, msg, wparam, lparam);
            if (msg == WM_NCPAINT || lparam != -1) shell_.paint_menu_bottom_edge();
            return result;
        }
        case WM_INITMENUPOPUP: {
            if (HIWORD(lparam) != 0) {
                return ::DefWindowProcW(hwnd, msg, wparam, lparam);
            }
            const auto menu = reinterpret_cast<HMENU>(wparam);
            update_menu_states(menu);
            shell_.menu_popup_changed(menu, true);
            return 0;
        }
        case WM_UNINITMENUPOPUP:
            shell_.menu_popup_changed(reinterpret_cast<HMENU>(wparam), false);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MENUSELECT:
            shell_.menu_popup_selection(reinterpret_cast<HMENU>(lparam), HIWORD(wparam));
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_ENTERIDLE:
            // The popup windows exist once the menu loop waits for input; a new submenu brings another wait.
            if (wparam == MSGF_MENU) round_menu_windows();
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MEASUREITEM:
            if (lparam && shell_.measure_menu_item(*reinterpret_cast<MEASUREITEMSTRUCT*>(lparam))) return TRUE;
            break;
        case WM_DRAWITEM:
            if (lparam && shell_.draw_menu_item(*reinterpret_cast<const DRAWITEMSTRUCT*>(lparam))) return TRUE;
            break;
        case WM_MENUCHAR:
            if (auto result = shell_.menu_char(reinterpret_cast<HMENU>(lparam),
                                               static_cast<wchar_t>(LOWORD(wparam)))) return *result;
            break;
        case WM_ENTERSIZEMOVE:
        case WM_ENTERMENULOOP:
            if (msg == WM_ENTERMENULOOP && chrome_.alt_held && drag_mode_ != DragMode::DragNode)
                on_alt_key_transition(false);
            stop_viewport_zoom_motion();
            pane_search_.dismiss();
            shell_.dismiss_popups();
            set_preview_button_hover({});
            set_inline_control_hover({});
            node_footer_input_.reset(*this);
            ++modal_loop_depth_;
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_EXITSIZEMOVE:
        case WM_EXITMENULOOP:
            if (modal_loop_depth_ > 0) {
                --modal_loop_depth_;
            }
            if ((msg == WM_EXITMENULOOP && !wparam
                 && (settings_dialog_.is_open() || dependency_dialog_.is_open() || filter_library_dialog_.is_open()
                     || node_docs_.is_open() || editor_alert_hwnd_))
                || (msg == WM_EXITSIZEMOVE && editor_alert_hwnd_)) {
                ::PostMessageW(hwnd, kWmAppRestoreModalFocus, 0, 0);
            }
            if (msg == WM_EXITSIZEMOVE) remember_main_window_size();
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = ::BeginPaint(hwnd, &ps);
            if (!has_submitted_first_frame_ && hdc) {
                const COLORREF bg = resolved_theme_.is_light ? RGB(255, 255, 255) : RGB(26, 32, 44);
                HBRUSH brush = ::CreateSolidBrush(bg);
                if (brush) {
                    ::FillRect(hdc, &ps.rcPaint, brush);
                    ::DeleteObject(brush);
                }
            }
            ::EndPaint(hwnd, &ps);
            if (!closing_for_render_release_ && !fatal_exit_pending_ && client_w_ > 0 && client_h_ > 0) {
                force_present_ = true;
                if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                    // Nonblocking mailbox submit during modal dialogs/menus/resize loops;
                    // never invalidates, preventing any WM_PAINT feedback loop.
                    submit_frame_if_changed(false);
                }
            }
            return 0;
        }
        case WM_GETMINMAXINFO: {
            const UINT dpi = ::GetDpiForWindow(hwnd);
            const int scale_dpi = static_cast<int>(dpi ? dpi : USER_DEFAULT_SCREEN_DPI);
            auto& info = *reinterpret_cast<MINMAXINFO*>(lparam);
            info.ptMinTrackSize.x = std::max(info.ptMinTrackSize.x,
                static_cast<LONG>(::MulDiv(kMainWindowMinWidth, scale_dpi, USER_DEFAULT_SCREEN_DPI)));
            info.ptMinTrackSize.y = std::max(info.ptMinTrackSize.y,
                static_cast<LONG>(::MulDiv(kMainWindowMinHeight, scale_dpi, USER_DEFAULT_SCREEN_DPI)));
            return 0;
        }
        case WM_WINDOWPOSCHANGED: {
            const auto* position = reinterpret_cast<const WINDOWPOS*>(lparam);
            constexpr UINT unchanged = SWP_NOMOVE | SWP_NOSIZE;
            if (position && (position->flags & unchanged) != unchanged) {
                const HMONITOR monitor = ::MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL);
                if (monitor != text_display_monitor_) {
                    text_display_monitor_ = monitor;
                    refresh_text_display_settings(hwnd);
                    vsview_bridge_.refresh_display_color(hwnd);
                    render_worker_.notify_resize(client_w_, client_h_, true);
                    force_present_ = true;
                }
            }
            // DefWindowProc still delivers the existing WM_MOVE and WM_SIZE handlers.
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_MOVE:
            shell_.dismiss_popups();
            node_docs_.sync_owner_bounds();
            settings_dialog_.sync_owner_bounds();
            dependency_dialog_.sync_owner_bounds();
            filter_library_dialog_.sync_owner_bounds();
            sync_chakra_alert_owner_bounds(editor_alert_hwnd_);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case kWmAppRestoreModalFocus:
            settings_dialog_.restore_focus();
            dependency_dialog_.restore_focus();
            filter_library_dialog_.restore_focus();
            node_docs_.restore_focus();
            if (modal_loop_depth_ == 0) restore_chakra_alert_focus(editor_alert_hwnd_);
            return 0;
        case WM_SIZE: {
            const uint32_t prev_w = client_w_;
            const uint32_t prev_h = client_h_;
            if (wparam == SIZE_RESTORED || wparam == SIZE_MAXIMIZED) remember_main_window_size();
            if (wparam == SIZE_MINIMIZED) {
                stop_viewport_zoom_motion();
                stop_canvas_drag_auto_pan();
                clear_socket_tooltip();
                stop_control_motion();
                set_inline_control_hover({});
                client_w_ = 0;
                client_h_ = 0;
            } else {
                client_w_ = static_cast<uint32_t>(LOWORD(lparam));
                client_h_ = static_cast<uint32_t>(HIWORD(lparam));
            }
            if (wparam == SIZE_MINIMIZED || client_w_ != prev_w || client_h_ != prev_h) {
                if (maximized_viewer_motion_ && maximized_viewer_motion_->fade.exiting) close_maximized_preview();
                else stop_maximized_viewer_motion();
                pane_search_.dismiss(wparam != SIZE_MINIMIZED);
            }
            update_shell_layout();
            node_docs_.sync_owner_bounds();
            settings_dialog_.sync_owner_bounds();
            dependency_dialog_.sync_owner_bounds();
            filter_library_dialog_.sync_owner_bounds();
            sync_chakra_alert_owner_bounds(editor_alert_hwnd_);
            update_chain_animation_timer();
            update_splash_animation_timer();
            schedule_automatic_source_previews();
            if (render_lifecycle_ != RenderLifecycle::NotStarted
                && render_lifecycle_ != RenderLifecycle::Releasing
                && render_lifecycle_ != RenderLifecycle::SurfaceGone) {
                render_worker_.notify_resize(client_w_, client_h_);
                if (client_w_ > 0 && client_h_ > 0) {
                    force_present_ = true;
                    if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                        submit_frame_if_changed(false);
                    }
                }
            }
            return 0;
        }
        case WM_SHOWWINDOW:
            if (!wparam) {
                stop_canvas_drag_auto_pan();
                clear_socket_tooltip();
                stop_control_motion();
                set_inline_control_hover({});
                clear_input_hint();
                pane_search_.dismiss();
                shell_.dismiss_popups();
            }
            sync_shell_usage_source(wparam != FALSE);
            node_docs_.sync_owner_bounds();
            // Check visibility after the pending show or hide has taken effect.
            ::PostMessageW(hwnd, kSourceFileChangedMessage, 0, 0);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_ACTIVATEAPP:
            if (wparam) refresh_feature_states(true);
            if (!wparam) {
                shell_.reset_menu_keyboard();
                stop_viewport_zoom_motion();
                finish_frame_seek_key_steps();
                inline_node_editor_.checkbox_space_press_.reset();
                cancel_viewer_button_space();
                if (maximized_preview_) set_maximized_viewer_button_hover(PreviewDockButton::None);
                stop_canvas_drag_auto_pan();
                clear_socket_tooltip();
                set_preview_button_hover({});
                set_inline_control_hover({});
                clear_input_hint();
                pane_search_.dismiss();
                shell_.dismiss_popups();
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_DISPLAYCHANGE:
            vsview_bridge_.refresh_display_color(hwnd);
            render_worker_.notify_resize(client_w_, client_h_, true);
            force_present_ = true;
            // The mode or orientation can change while the HMONITOR remains the same.
            text_display_monitor_ = ::MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL);
            refresh_text_display_settings(hwnd);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_DPICHANGED: {
            if (::GetCapture() == hwnd) cancel_active_interaction(true, true);
            node_footer_input_.close_menu(*this);
            node_footer_input_.clear_hover(*this);
            set_preview_button_hover({});
            monitor_scale_ = static_cast<float>(HIWORD(wparam)) / 96.0f;
            const auto* suggested = reinterpret_cast<const RECT*>(lparam);
            if (suggested) {
                ::SetWindowPos(hwnd, nullptr, suggested->left, suggested->top,
                    suggested->right - suggested->left, suggested->bottom - suggested->top,
                    SWP_NOZORDER | SWP_NOACTIVATE);
            }
            remember_main_window_size();
            update_shell_layout();
            node_docs_.sync_owner_bounds();
            settings_dialog_.sync_owner_bounds();
            dependency_dialog_.sync_owner_bounds();
            filter_library_dialog_.sync_owner_bounds();
            sync_chakra_alert_owner_bounds(editor_alert_hwnd_);
            update_native_chrome();
            refresh_text_display_settings(hwnd);
            return 0;
        }
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK: {
            const POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
            const auto [x, y] = mouse_in_layout();
            if (!editor_toasts_.empty() && drag_mode_ == DragMode::None && ::GetCapture() != hwnd_
                && press_editor_toast(x, y)) return 0;
            if (!startup_splash_active_ && !startup_failure_exit_pending_ && !node_docs_.is_open()
                && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_
                && drag_mode_ == DragMode::None && inline_node_editor_.on_active_stepper_click(*this, x, y)) return 0;
            if (on_vsview_pointer(msg == WM_LBUTTONDBLCLK ? VsviewInputKind::Double : VsviewInputKind::Down,
                    x, y, 1, static_cast<UINT>(wparam))) return 0;
            ::SetFocus(hwnd);
            const auto double_click_button = msg == WM_LBUTTONDBLCLK
                ? maximized_viewer_button_at(x, y) : PreviewDockButton::None;
            if (msg == WM_LBUTTONDBLCLK
                && (double_click_button == PreviewDockButton::None || is_comparison_select(double_click_button))) {
                on_left_double_click(x, y);
            } else if (!startup_splash_active_ && !startup_failure_exit_pending_) {
                graph_accessibility_pointer_focus(point);
                on_left_down(x, y);
                if (drag_mode_ == DragMode::ConnectPort || drag_mode_ == DragMode::MarqueeSelect
                    || drag_mode_ == DragMode::PanCanvas) graph_pointer_tab_anchor_.reset();
                if (inline_node_editor_.slider_target_ || frame_seek_press_) refresh_inline_control_hover(x, y);
            }
            return 0;
        }
        case WM_MBUTTONDOWN: {
            const auto [x, y] = mouse_in_layout();
            if (drag_mode_ == DragMode::None && over_dismissible_toast(x, y)) return 0;
            if (vsview_pointer_ && on_vsview_pointer(VsviewInputKind::Down, x, y, 4, static_cast<UINT>(wparam))) return 0;
            focus_vsview();
            ::SetFocus(hwnd);
            on_middle_down(x, y);
            return 0;
        }
        case WM_RBUTTONDOWN:
        case WM_RBUTTONDBLCLK: {
            const auto [x, y] = mouse_in_layout();
            if (drag_mode_ == DragMode::None && over_dismissible_toast(x, y)) return 0;
            if (on_vsview_pointer(msg == WM_RBUTTONDBLCLK ? VsviewInputKind::Double : VsviewInputKind::Down,
                    x, y, 2, static_cast<UINT>(wparam))) return 0;
            break;
        }
        case WM_MOUSEMOVE: {
            const auto [x, y] = mouse_in_layout();
            if (!editor_toasts_.empty() && drag_mode_ == DragMode::None && ::GetCapture() != hwnd_
                && update_editor_toast_hover(std::pair{x, y})) {
                clear_pointer_input_hint();
                clear_socket_tooltip();
                set_output_eye_hover({});
                set_preview_button_hover({});
                set_vsview_toggle_hover();
                set_note_mode_button_hover({});
                set_checkbox_hover({});
                set_inline_control_hover({});
                return 0;
            }
            if (on_vsview_pointer(VsviewInputKind::Move, x, y, 0, static_cast<UINT>(wparam))) return 0;
            if (maximized_preview_) update_viewer_pointer_hint(x, y);
            on_mouse_move(x, y);
            // Windows sends WM_SETCURSOR before this message, while the hover state (edges, connection points,
            // breakpoints) still describes the previous position; decide the cursor again from the new state.
            if (drag_mode_ == DragMode::None && ::GetCapture() != hwnd) {
                ::SendMessageW(hwnd, WM_SETCURSOR, reinterpret_cast<WPARAM>(hwnd), MAKELPARAM(HTCLIENT, WM_MOUSEMOVE));
            }
            return 0;
        }
        case WM_MOUSELEAVE:
            if (std::exchange(pressed_editor_toast_close_, std::nullopt)) force_present_ = true;
            set_vsview_toggle_hover();
            set_note_mode_button_hover({});
            (void)update_editor_toast_hover(std::nullopt);
            if (::GetCapture() != hwnd_) stop_canvas_drag_auto_pan();
            clear_socket_tooltip();
            node_footer_input_.clear_hover(*this);
            if (maximized_preview_) set_maximized_viewer_button_hover(PreviewDockButton::None);
            set_output_eye_hover({});
            set_preview_button_hover({});
            set_checkbox_hover({});
            set_inline_control_hover({});
            chrome_.hovered_port.reset();
            chrome_.hovered_edge_id.clear();
            if (chrome_.hovered_note_link.has_value()) {
                chrome_.hovered_note_link.reset();
                force_present_ = true;
            }
            chrome_.hovered_port.reset();
            chrome_.hovered_edge_id.clear();
            chrome_.hovered_edge_unlink = false;
            chrome_.hovered_breakpoint_node_id.clear();
            return 0;
        case WM_LBUTTONUP: {
            const auto [x, y] = mouse_in_layout();
            if (on_vsview_pointer(VsviewInputKind::Up, x, y, 1, static_cast<UINT>(wparam))) return 0;
            if (release_editor_toast(x, y)) return 0;
            if (widget_resize_pointer(x, y, true)) return 0;
            if (frame_seek_pointer(x, y, true)) {
                refresh_inline_control_hover(x, y);
                return 0;
            }
            if (inline_node_editor_.on_number_stepper_motion(*this, x, y, true)) return 0;
            if (inline_node_editor_.on_slider_motion(*this, x, true)) refresh_inline_control_hover(x, y);
            else if (!inline_node_editor_.on_choice_release(*this, x, y)) on_mouse_up(x, y, /*left_button=*/true);
            return 0;
        }
        case WM_MBUTTONUP: {
            const auto [x, y] = mouse_in_layout();
            if (on_vsview_pointer(VsviewInputKind::Up, x, y, 4, static_cast<UINT>(wparam))) return 0;
            if (!drag_from_marquee_) {
                on_mouse_up(x, y, /*left_button=*/false);
            }
            return 0;
        }
        case WM_RBUTTONUP: {
            const auto [x, y] = mouse_in_layout();
            if (on_vsview_pointer(VsviewInputKind::Up, x, y, 2, static_cast<UINT>(wparam))) return 0;
            if (drag_mode_ == DragMode::None && over_dismissible_toast(x, y)) return 0;
            ::SetFocus(hwnd);
            on_right_up(x, y);
            return 0;
        }
        case WM_CAPTURECHANGED:
            if (vsview_releasing_capture_) return 0;
            if (vsview_pointer_) {
                release_vsview_capture();
                focus_vsview();
                return 0;
            }
            if (std::exchange(pressed_editor_toast_close_, std::nullopt)) force_present_ = true;
            finish_widget_resize(true);
            cancel_frame_seek(true);
            inline_node_editor_.on_capture_lost(*this);
            cancel_active_interaction(/*release_capture=*/false, /*restore_selection_and_sync=*/true);
            return 0;
        case WM_SETFOCUS:
            if (editor_alert_hwnd_) {
                ::PostMessageW(hwnd, kWmAppRestoreModalFocus, 0, 0);
                return 0;
            }
            if (is_inline_color_fade_window(hwnd, reinterpret_cast<HWND>(wparam))
                && focus_graph_accessibility({}, false)) return 0;
            update_focused_input_hint();
            force_present_ |= graph_accessibility_show_focus_ || comparison_select_focus_key();
            graph_accessibility_.focus_changed(graph_accessibility_focus_.value_or(accessibility::Key{}));
            break;
        case WM_KILLFOCUS:
            focus_vsview();
            release_vsview_capture();
            finish_frame_seek_key_steps();
            stop_note_wheel_scroll();
            simple_select_typing_.reset();
            cancel_viewer_button_space();
            force_present_ |= graph_accessibility_show_focus_ || comparison_select_focus_key();
            if (::GetCapture() == hwnd) cancel_active_interaction(true, true);
            else canvas_authoring_.cancel_drag(chrome_);
            clear_socket_tooltip();
            set_output_eye_hover({});
            set_preview_button_hover({});
            set_note_mode_button_hover({});
            set_inline_control_hover({});
            clear_edge_routing_transient_state();
            node_footer_input_.reset(*this);
            inline_node_editor_.on_canvas_focus_lost(*this);
            break;
        case WM_CANCELMODE:
            if (std::exchange(pressed_editor_toast_close_, std::nullopt)) force_present_ = true;
            focus_vsview();
            release_vsview_capture();
            if (const auto& press = inline_node_editor_.pressed_control_; press
                && (std::holds_alternative<InlineNodeEditor::NoteModeButton>(*press)
                    || std::get<InlineNodeEditor::PressedField>(*press).grouped_choice)) {
                inline_node_editor_.cancel_control_press(*this);
            }
            set_note_mode_button_hover({});
            stop_viewport_zoom_motion();
            inline_node_editor_.checkbox_space_press_.reset();
            cancel_viewer_button_space();
            cancel_frame_seek(false);
            stop_canvas_drag_auto_pan();
            pane_search_.dismiss();
            shell_.dismiss_popups();
            clear_socket_tooltip();
            set_preview_button_hover({});
            set_inline_control_hover({});
            if (drag_mode_ == DragMode::NodeFooter || drag_mode_ == DragMode::OutputEye) cancel_active_interaction(true, true);
            node_footer_input_.reset(*this);
            break;
        case WM_MOUSEWHEEL:
        case WM_MOUSEHWHEEL: {
            advance_maximized_viewer_motion();
            POINT pt{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
            ::ScreenToClient(hwnd, &pt);
            const auto [x, y] = maximized_viewer_layout_point(static_cast<float>(pt.x), static_cast<float>(pt.y));
            if (drag_mode_ == DragMode::None && ::GetCapture() != hwnd_ && over_dismissible_toast(x, y)) return 0;
            if (on_vsview_pointer(VsviewInputKind::Wheel, x, y, GET_WHEEL_DELTA_WPARAM(wparam),
                    GET_KEYSTATE_WPARAM(wparam), msg == WM_MOUSEHWHEEL)) return 0;
            on_mouse_wheel(x, y, GET_WHEEL_DELTA_WPARAM(wparam), msg == WM_MOUSEHWHEEL, GET_KEYSTATE_WPARAM(wparam));
            return 0;
        }
        case WM_CONTEXTMENU:
            if (reinterpret_cast<HWND>(wparam) == hwnd && ::GetFocus() == hwnd
                && GET_X_LPARAM(lparam) == -1 && GET_Y_LPARAM(lparam) == -1) {
                on_key_down(VK_APPS);
                return 0;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_KEYDOWN:
            if (wparam == VK_SHIFT && drag_mode_ == DragMode::MarqueeSelect
                && marquee_phase_ == MarqueePhase::ModifierReleased) {
                marquee_phase_ = MarqueePhase::Selecting;
            }
            advance_maximized_viewer_motion();
            // Let Windows send one keyboard-origin WM_CONTEXTMENU for Menu and Shift+F10.
            if (wparam == VK_APPS || wparam == VK_F10) return ::DefWindowProcW(hwnd, msg, wparam, lparam);
            if (wparam == VK_ESCAPE) {
                inline_node_editor_.checkbox_space_press_.reset();
                if (!maximized_preview_ && input_hint_ && (input_hint_->key.kind == NodeHintKey::Kind::OutputTag
                    || input_hint_->key.kind == NodeHintKey::Kind::PathField
                    || input_hint_->key.kind == NodeHintKey::Kind::SeedButton
                    || input_hint_->key.kind == NodeHintKey::Kind::LinkToggle
                    || input_hint_->key.kind == NodeHintKey::Kind::NoteMode
                    || input_hint_->key.is_preview_control())) clear_input_hint(true, true);
            }
            on_key_down(wparam, (lparam & (static_cast<LPARAM>(1) << 30)) != 0);
            return 0;
        case WM_KEYUP:
            // React Flow releases its Shift selection chord on keyup while Shift is active.
            if (drag_mode_ == DragMode::MarqueeSelect && marquee_phase_ == MarqueePhase::Selecting) {
                marquee_phase_ = MarqueePhase::ModifierReleased;
            }
            if (frame_seek_key_up(wparam)) return 0;
            if (wparam == VK_SPACE && (on_viewer_button_space(false) || on_graph_checkbox_space(false))) return 0;
            if (wparam == VK_MENU) {
                on_alt_key_transition(false);
                if (suppress_next_alt_menu_ || drag_mode_ == DragMode::DragNode) {
                    suppress_next_alt_menu_ = false;
                    return 0;
                }
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_SYSKEYDOWN:
            if (wparam == VK_MENU) {
                if ((lparam & (static_cast<LPARAM>(1) << 30)) == 0) {
                    suppress_next_alt_menu_ = (drag_mode_ == DragMode::DragNode);
                }
                on_alt_key_transition(true);
                if (drag_mode_ == DragMode::DragNode) {
                    return 0;
                }
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_SYSKEYUP:
            if (frame_seek_key_up(wparam)) return 0;
            if (wparam == VK_SPACE) cancel_viewer_button_space();
            if (wparam == VK_MENU) {
                on_alt_key_transition(false);
                if (suppress_next_alt_menu_ || drag_mode_ == DragMode::DragNode) {
                    suppress_next_alt_menu_ = false;
                    return 0;
                }
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_SYSCOMMAND:
            if ((wparam & static_cast<WPARAM>(0xFFF0u)) == static_cast<WPARAM>(SC_KEYMENU)) {
                if (lparam == 0 && (suppress_next_alt_menu_ || drag_mode_ == DragMode::DragNode)) {
                    suppress_next_alt_menu_ = false;
                    return 0;
                }
                if (detached_editor_menu_ && shell_.activate_menu_mnemonic(static_cast<wchar_t>(LOWORD(lparam)))) return 0;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_COMMAND:
            if (inline_node_editor_.on_command(*this, wparam, reinterpret_cast<HWND>(lparam))) return 0;
            if (lparam == 0
                || ((LOWORD(wparam) == kStockCmdSettings || LOWORD(wparam) == kEditorShellDependenciesCommand
                        || LOWORD(wparam) == kEditorShellFilterLibraryCommand)
                    && HIWORD(wparam) == BN_CLICKED)) {
                node_footer_input_.close_menu(*this);
                on_menu_command(LOWORD(wparam), lparam != 0);
                return 0;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_TIMER:
            if (static_cast<UINT_PTR>(wparam) == kTimerFeatureRefresh) {
                refresh_feature_states(true);
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerUpdateCheck) {
                ::KillTimer(hwnd_, kTimerUpdateCheck);
                start_update_job(UpdateJob::AutomaticCheck);
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerVsview) {
                poll_vsview();
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerControlMotion) {
                if (!control_motion_tick_.consume()) return 0;
                if (render_lifecycle_ != RenderLifecycle::Ready || !client_w_ || !client_h_) {
                    stop_control_motion();
                    return 0;
                }
                force_present_ = true;
                if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(false);
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerNodeSelection) {
                if (!node_selection_timer_active_) return 0;
                if (render_lifecycle_ != RenderLifecycle::Ready || !client_w_ || !client_h_) {
                    stop_node_selection_motion();
                    return 0;
                }
                force_present_ = true;
                if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(false);
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerMaximizedViewerMotion) {
                advance_maximized_viewer_motion();
                force_present_ |= maximized_viewer_motion_.has_value();
                if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(false);
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerViewportZoomDeadline) {
                advance_viewport_zoom_motion(ViewportMotionClock::now());
                return 0;
            }
            if (frame_seek_step_timer(static_cast<UINT_PTR>(wparam))) return 0;
            if (on_note_wheel_timer(static_cast<UINT_PTR>(wparam))) return 0;
            if (on_editor_toast_timer(static_cast<UINT_PTR>(wparam))) {
                if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(false);
                return 0;
            }
            if (on_canvas_drag_auto_pan_timer(static_cast<UINT_PTR>(wparam))) return 0;
            if (on_socket_tooltip_timer(static_cast<UINT_PTR>(wparam))) return 0;
            if (on_input_hint_timer(static_cast<UINT_PTR>(wparam))) return 0;
            if (inline_node_editor_.on_timer(*this, static_cast<UINT_PTR>(wparam))) return 0;
            if (node_footer_input_.on_timer(*this, static_cast<UINT_PTR>(wparam))) return 0;
            if (on_automatic_source_timer(static_cast<UINT_PTR>(wparam))) return 0;
            if (static_cast<UINT_PTR>(wparam) == kTimerSettingsSave) {
                flush_pending_settings_save();
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerSplashAnim) {
                if (startup_splash_active_
                    && client_w_ > 0u && client_h_ > 0u
                    && cached_exec_snap_.startup.stage != BackendStartupStage::Failed
                    && !startup_failure_exit_pending_
                    && !is_any_modal_open()
                    && !closing_for_render_release_
                    && !destroy_window_called_
                    && !fatal_exit_pending_) {
                    const uint64_t elapsed_ms = ::GetTickCount64() - splash_anim_origin_ms_;
                    const float next_phase = static_cast<float>(elapsed_ms % 500u) / 500.0f;
                    if (next_phase != splash_dash_phase_) {
                        splash_dash_phase_ = next_phase;
                        force_present_ = true;
                    }
                    if (modal_loop_depth_ > 0u) {
                        submit_frame_if_changed(false);
                    }
                } else {
                    update_splash_animation_timer();
                }
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerNodeProgress) {
                const auto deadline = progress_deadline_;
                if (deadline == std::chrono::steady_clock::time_point::max()) return 0;
                schedule_node_progress_change(std::chrono::steady_clock::time_point::max());
                if (std::chrono::steady_clock::now() < deadline) {
                    schedule_node_progress_change(deadline);
                } else {
                    force_present_ = true;
                    if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(false);
                }
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerChainAnim) {
                const bool active_exec = cached_exec_snap_.exec_status == ExecutionStatus::Running
                    && cached_exec_snap_.document_revision == preview_host_.document_revision()
                    && client_w_ > 0 && client_h_ > 0
                    && !maximized_preview_.has_value();
                bool has_active_node = false;
                bool has_running_source = false;
                if (active_exec) {
                    for (const auto& [id, prog] : cached_exec_snap_.node_progress) {
                        (void)id;
                        if (prog.status == NodeExecStatus::Running) {
                            has_active_node = true;
                            has_running_source = true;
                            break;
                        }
                        if (prog.status == NodeExecStatus::YetToRun) {
                            has_active_node = true;
                        }
                    }
                }
                const bool want_stop_spinner = cached_exec_snap_.exec_status == ExecutionStatus::Killing
                    && shell_.active()
                    && client_w_ > 0 && client_h_ > 0
                    && !maximized_preview_.has_value();
                const bool animate_outputs = !has_active_node && has_output_animation();
                if (has_active_node || animate_outputs) {
                    const uint64_t anim_tick = ::GetTickCount64() / static_cast<uint64_t>(kChainAnimIntervalMs);
                    const float next_phase = (settings_.animate_chain && !cached_exec_snap_.frame_preview && has_running_source)
                        ? (static_cast<float>(anim_tick % 5u) * 0.2f)
                        : 0.0f;
                    if (chrome_.animation_phase != next_phase) {
                        chrome_.animation_phase = next_phase;
                        force_present_ = true;
                    }
                    const auto step = static_cast<unsigned>(anim_tick % 12u);
                    if (chrome_.node_spinner_step != step) {
                        chrome_.node_spinner_step = step;
                        force_present_ = true;
                    }
                    if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                        submit_frame_if_changed(false);
                    }
                }
                if (want_stop_spinner) {
                    const auto step = static_cast<unsigned>(
                        (::GetTickCount64() / static_cast<uint64_t>(kChainAnimIntervalMs)) % 12u);
                    sync_shell_header(step);
                } else if (!has_active_node && !animate_outputs) {
                    update_chain_animation_timer();
                }
                return 0;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_THEMECHANGED:
        case WM_SYSCOLORCHANGE:
        case WM_SETTINGCHANGE: {
            if (msg == WM_SETTINGCHANGE && wparam == SPI_SETCLIENTAREAANIMATION
                && (node_selection_timer_active_ || control_motion_tick_.active()) && !editor_modal_motion::enabled()) {
                if (node_selection_timer_active_) stop_node_selection_motion();
                if (control_motion_tick_.active()) {
                    control_motion_tick_.stop();
                    clear_socket_hover_motion();
                    clear_edge_collision_motion();
                    finish_socket_validity_motion();
                    sample_note_mode_button_motion(editor_modal_motion::Clock::now(), true);
                    sample_grouped_choice_motion(editor_modal_motion::Clock::now(), true);
                    for (auto& entry : inline_preview_button_motions_) entry.motion.duration_ms = 0.0f;
                    for (auto& motion : viewer_button_motions_) {
                        motion.background.duration_ms = 0.0f;
                        motion.halo.duration_ms = 0.0f;
                    }
                    for (auto& motion : comparison_select_motions_) {
                        motion.border.duration_ms = 0.0f;
                        motion.shadow.duration_ms = 0.0f;
                    }
                }
                force_present_ = true;
                if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(false);
            }
            if (msg == WM_SETTINGCHANGE && wparam == 0 && vsview_bridge_.refresh_display_color(hwnd)) {
                render_worker_.notify_resize(client_w_, client_h_, true);
                force_present_ = true;
            }
            const bool colors_changed = msg != WM_SETTINGCHANGE || wparam == SPI_SETHIGHCONTRAST
                || (lparam != 0 && ::_wcsicmp(reinterpret_cast<LPCWSTR>(lparam), L"ImmersiveColorSet") == 0);
            // Application broadcasts may omit the SPI action even when text tuning changes.
            if (colors_changed || wparam == 0 || wparam == SPI_SETFONTSMOOTHING
                || wparam == SPI_SETFONTSMOOTHINGTYPE || wparam == SPI_SETFONTSMOOTHINGCONTRAST
                || wparam == SPI_SETFONTSMOOTHINGORIENTATION) {
                refresh_text_display_settings(hwnd);
            }
            if (colors_changed || (msg == WM_SETTINGCHANGE && wparam == SPI_SETNONCLIENTMETRICS)) {
                update_native_chrome();
                if (colors_changed && settings_.theme == "default-system") {
                    sync_theme_from_settings(/*notify_observers=*/true);
                    if (settings_dialog_.is_open()) settings_dialog_.notify_theme_updated(resolved_theme_);
                    if (dependency_dialog_.is_open()) dependency_dialog_.notify_theme_updated(resolved_theme_);
                    if (filter_library_dialog_.is_open()) filter_library_dialog_.notify_theme_updated(resolved_theme_);
                    if (modal_loop_depth_ > 0 || is_any_modal_open()) submit_frame_if_changed(true);
                }
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_CTLCOLOREDIT:
            if (const HBRUSH brush = inline_node_editor_.edit_brush(
                    reinterpret_cast<HWND>(lparam), reinterpret_cast<HDC>(wparam))) {
                return reinterpret_cast<LRESULT>(brush);
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_DROPFILES:
            if (startup_splash_active_ || startup_failure_exit_pending_) {
                ::DragFinish(reinterpret_cast<HDROP>(wparam));
                return 0;
            }
            on_drop_files(reinterpret_cast<HDROP>(wparam));
            return 0;
        case kWmAppBackendEvent:
            refresh_backend_state();
            check_pending_run();
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case kWmAppFileEvent:
            if (editor_alert_hwnd_ && pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow) {
                drain_file_work_results(/*only_save_results=*/true);
                submit_frame_if_changed(false);
            } else if (is_any_modal_open() || close_after_editor_alert_) {
                if (settings_dialog_.is_open() || dependency_dialog_.is_open()) {
                    drain_live_settings_and_cache_results();
                } else {
                    pending_file_drain_ = true;
                }
            } else {
                drain_file_work_results();
                if (modal_loop_depth_ > 0) {
                    submit_frame_if_changed(false);
                }
            }
            return 0;
        case kWmAppRenderEvent:
            drain_render_events();
            advance_maximized_viewer_motion();
            if (viewport_zoom_motion_ && viewport_zoom_motion_->awaited_frame_seq != 0u
                && render_worker_.last_presented_frame_seq() >= viewport_zoom_motion_->awaited_frame_seq) {
                viewport_zoom_motion_->awaited_frame_seq = 0;
                advance_viewport_zoom_motion(ViewportMotionClock::now());
            }
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case kWmAppAuthoringEvent:
            if (editor_alert_hwnd_) return 0;
            drain_authoring_actions();
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case kWmAppVsviewFrame:
            poll_vsview(true);
            return 0;
        case kWmAppPreviewEvent:
            preview_notify_pending_.store(false, std::memory_order_seq_cst);
            poll_preview_updates_for_render();
            service_viewport_export();
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case kSourceFileChangedMessage:
            on_automatic_source_files_changed();
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case kWmAppFormatChainReady:
            // The main loop applies the layout after modal message pumps unwind.
            return 0;
        case kWmAppDroppedOpenPath:
            if (startup_splash_active_ || startup_failure_exit_pending_) {
                pending_dropped_open_path_.reset();
                return 0;
            }
            process_pending_dropped_open_path();
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case kWmAppUpdateEvent:
            drain_update_results();
            return 0;
        case kWmAppSecondInstance:
            process_pending_second_instance();
            if (modal_loop_depth_ > 0 || is_any_modal_open()) {
                submit_frame_if_changed(false);
            }
            return 0;
        case WM_CLOSE: {
            if (editor_alert_hwnd_) {
                request_close_during_editor_alert();
                return 0;
            }
            auto confirmed_close = std::exchange(close_after_editor_alert_, std::nullopt);
            if (settings_dialog_.is_open() || dependency_dialog_.is_open() || filter_library_dialog_.is_open()) {
                settings_dialog_.restore_focus();
                dependency_dialog_.restore_focus();
                filter_library_dialog_.restore_focus();
                return 0;
            }
            remember_main_window_size();
            flush_pending_settings_save();
            pane_search_.dismiss();
            shell_.dismiss_popups();
            if (closing_after_saves_
                || startup_failure_exit_pending_
                || closing_for_render_release_
                || destroy_window_called_
                || fatal_exit_pending_
                || is_any_modal_open()
                || pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow) {
                return 0;
            }
            if (node_docs_.is_open()) node_docs_.close();
            begin_document_transition(PendingAfterSave::Kind::CloseWindow, {}, confirmed_close);
            return 0;
        }
        case WM_QUERYENDSESSION: {
            // A close that already passed its prompt and saves only waits for the renderer. Saves still being
            // written do not refuse: WM_ENDSESSION finishes them (file_worker_.shutdown), and a close posted
            // for them would quit the app even when the user then cancels the sign-out.
            const bool unsaved_work = !closing_for_render_release_ && !destroy_window_called_
                && controller_.store().is_dirty();
            if (!unsaved_work) {
                if (session_end_blocked_) {
                    ::ShutdownBlockReasonDestroy(hwnd);
                    session_end_blocked_ = false;
                }
                return TRUE;
            }
            // Refuse, name the reason on the Windows sign-out screen, and ask through the close prompt.
            if (!session_end_blocked_) session_end_blocked_ = ::ShutdownBlockReasonCreate(hwnd, kUnsavedMessageW) != FALSE;
            if (::IsIconic(hwnd)) ::ShowWindow(hwnd, SW_RESTORE);
            ::PostMessageW(hwnd, WM_CLOSE, 0, 0);
            return FALSE;
        }
        case WM_ENDSESSION:
            if (wparam) {
                // The session ends once this returns: write settings now and stop the backend at once.
                remember_main_window_size();
                flush_pending_settings_save();
                file_worker_.shutdown();
                backend_.shutdown_now();
            }
            return 0;
        case WM_DESTROY:
            if (session_end_blocked_) {
                ::ShutdownBlockReasonDestroy(hwnd);
                session_end_blocked_ = false;
            }
            if (vsview_timer_interval_) ::KillTimer(hwnd, kTimerVsview);
            vsview_bridge_.detach();
            if (single_instance_) {
                single_instance_->set_accepting_handoffs(false);
            }
            taskbar_progress_.Reset();
            cancel_format_chain();
            revoke_explorer_drop_target();
            pending_dropped_open_path_.reset();
            flush_pending_settings_save();
            stop_settings_and_anim_timers();
            settings_dialog_.request_close();
            dependency_dialog_.request_close();
            filter_library_dialog_.request_close();
            destroy_window_called_ = true;
            cleanup_fullscreen_detached_menu(fullscreen_state_);
            pane_search_.destroy();
            inline_node_editor_.discard(*this);
            cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/false);
            node_docs_.destroy();
            authoring_panel_.destroy();
            shell_.destroy();
            if (render_lifecycle_ != RenderLifecycle::NotStarted
                && render_lifecycle_ != RenderLifecycle::Releasing
                && render_lifecycle_ != RenderLifecycle::SurfaceGone) {
                closing_for_render_release_ = true;
                render_lifecycle_ = RenderLifecycle::Releasing;
                render_worker_.request_shutdown();
            }
            if (!exiting_message_loop_) {
                ::PostQuitMessage(exit_code_);
            }
            return 0;
        case WM_NCDESTROY:
            graph_accessibility_.close();
            hwnd_ = nullptr;
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            return 0;
        default:
            break;
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

int Win32App::run(HINSTANCE hinstance, int show_cmd, AppStartupOptions opts, SingleInstanceGuard* single_instance) {
    hinstance_ = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    startup_opts_ = std::move(opts);
    vsview_bridge_.set_storage_dir(discover_backend_resources(startup_opts_.backend).runtime_dir);
    isolated_settings_file_path_ = isolated_settings_path(
        startup_opts_.backend.exe_dir, startup_opts_.backend.explicit_storage_dir
    );
    show_cmd_ = show_cmd;
    single_instance_ = single_instance;
    ::SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    if (!startup_opts_.startup_settings) {
        startup_opts_.startup_settings = load_isolated_settings_setting_aside_damaged(isolated_settings_file_path_);
    }
    try {
        update_context_ = running_install_context(startup_opts_.backend.exe_dir);
        update_host_ = update::system_update_host([](std::string_view warning) { write_app_log(warning); });
    } catch (const std::exception& error) {
        write_app_log(std::string("The in-app update is not available: ") + error.what());
    }
    const std::string launch_theme = startup_opts_.startup_settings->ok
        ? normalize_theme_id(startup_opts_.startup_settings->settings.theme)
        : std::string("default-dark");
    const bool launch_system_light = (launch_theme == "default-system") ? detect_windows_light_theme() : false;
    resolved_theme_ = resolve_theme_palette(launch_theme, launch_system_light);
    chrome_.theme = resolved_theme_;

    const std::string launch_language = startup_opts_.startup_settings->ok
        ? normalize_language_code(startup_opts_.startup_settings->settings.language)
        : std::string("en");
    backend_autostart_enabled_ = !startup_opts_.no_autostart_backend && show_cmd_ != SW_HIDE;
    initial_locale_ready_ = (launch_language == "en") || startup_opts_.backend.exe_dir.empty();
    if (!initial_locale_ready_) {
        english_locale_requested_ = true;
        pending_locale_language_ = launch_language;
        latest_locale_request_id_ = file_worker_.enqueue_load_locale(
            startup_opts_.backend.exe_dir, launch_language, true
        );
        if (latest_locale_request_id_ == 0u) {
            pending_locale_language_.clear();
            initial_locale_ready_ = true;
        }
    }
    if (const auto manifest_path = offline_catalog_path(startup_opts_.backend.exe_dir); !manifest_path.empty()) {
        offline_catalog_path_ = manifest_path;
        if (file_worker_.enqueue_load_offline_catalog(manifest_path) != 0) {
            offline_catalog_load_pending_ = true;
        }
    }

    const WindowSizeSetting launch_size = startup_opts_.startup_settings->ok
        ? startup_opts_.startup_settings->settings.last_window_size : WindowSizeSetting{};
    const int launch_width = std::max(kMainWindowMinWidth, launch_size.width);
    const int launch_height = std::max(kMainWindowMinHeight, launch_size.height);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS;
    wc.lpfnWndProc = &Win32App::wnd_proc_static;
    wc.hInstance = hinstance_;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = ::LoadIconW(hinstance_, MAKEINTRESOURCEW(IDI_CHAINNER));
    wc.hIconSm = wc.hIcon;
    wc.lpszClassName = L"ChaiNNerCWindow";
    if (!::RegisterClassExW(&wc)) {
        if (show_cmd_ != SW_HIDE) {
            ::MessageBoxW(nullptr, L"RegisterClassExW failed.", L"chaiNNer", MB_ICONERROR);
        }
        return 1;
    }

    HMENU menu = build_menu_bar();
    const UINT system_dpi = ::GetDpiForSystem();
    const int launch_dpi = static_cast<int>(system_dpi ? system_dpi : USER_DEFAULT_SCREEN_DPI);
    hwnd_ = ::CreateWindowExW(
        0,
        wc.lpszClassName,
        L"chaiNNer",
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
        ::MulDiv(launch_width, launch_dpi, USER_DEFAULT_SCREEN_DPI),
        ::MulDiv(launch_height, launch_dpi, USER_DEFAULT_SCREEN_DPI),
        nullptr,
        menu,
        hinstance_,
        this
    );
    if (!hwnd_) {
        if (menu) ::DestroyMenu(menu);
        if (show_cmd_ != SW_HIDE) {
            ::MessageBoxW(nullptr, L"CreateWindowExW failed.", L"chaiNNer", MB_ICONERROR);
        }
        return 1;
    }

    vsview_bridge_.refresh_display_color(hwnd_);
    const auto window_dpi = static_cast<int>(::GetDpiForWindow(hwnd_));
    if (window_dpi > 0 && window_dpi != launch_dpi) {
        ::SetWindowPos(hwnd_, nullptr, 0, 0,
            ::MulDiv(launch_width, window_dpi, USER_DEFAULT_SCREEN_DPI),
            ::MulDiv(launch_height, window_dpi, USER_DEFAULT_SCREEN_DPI),
            SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    }
    install_explorer_drop_target();

    RECT rc{};
    ::GetClientRect(hwnd_, &rc);
    client_w_ = static_cast<uint32_t>(std::max<LONG>(0, rc.right - rc.left));
    client_h_ = static_cast<uint32_t>(std::max<LONG>(0, rc.bottom - rc.top));
    const UINT dpi = ::GetDpiForWindow(hwnd_);
    monitor_scale_ = static_cast<float>(dpi == 0 ? USER_DEFAULT_SCREEN_DPI : dpi) / 96.0f;

    bind_graph_accessibility();
    if (!shell_.create(hwnd_, hinstance_,
                      {kStockCmdChainRun, kStockCmdChainPause, kStockCmdChainStop,
                       kStockCmdFileSave, kStockCmdFileSaveAs, kStockCmdSettings,
                       kEditorShellDocumentationCommand, kEditorShellDependenciesCommand,
                       kEditorShellSupportCommand},
                      [this](std::string_view schema, std::optional<EditorShell::Drop> drop) {
                          add_sidebar_node(schema, drop);
                      },
                      [this](const std::vector<std::string>& favorites) {
                          on_shell_favorites_changed(favorites);
                      },
                      [this] { return controller_.store().envelope().can_edit_and_save(); },
                      [this](std::string_view schema) {
                          request_node_documentation(schema);
                      },
                      [this](bool collapsed, bool remember) {
                          if (remember) {
                              if (isolated_settings_load_pending_ || !isolated_settings_error_.empty()) {
                                  ::cn::app::set_settings_storage_value(settings_, kSelectorCollapsedStorageKey, JsonValue(collapsed));
                              } else {
                                  set_settings_storage_value(kSelectorCollapsedStorageKey, JsonValue(collapsed));
                              }
                              if (::GetCapture() == hwnd_) cancel_active_interaction(true, true);
                          }
                          update_shell_layout();
                          force_present_ = true;
                          if (remember) graph_accessibility_.structure_changed();
                      },
                      [this] { return canvas_bounds(); })) {
        set_notice("Could not initialize the Nodes sidebar.", true);
    }
    if (shell_.create_menu_bar(menu)) {
        if (::SetMenu(hwnd_, nullptr)) {
            detached_editor_menu_ = true;
            ::SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
                SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
            ::GetClientRect(hwnd_, &rc);
            client_w_ = static_cast<uint32_t>(std::max<LONG>(0, rc.right - rc.left));
            client_h_ = static_cast<uint32_t>(std::max<LONG>(0, rc.bottom - rc.top));
        } else {
            shell_.destroy_menu_bar();
        }
    }
    shell_.set_catalog(editor_catalog_);
    shell_.set_favorites(settings_.favorite_nodes);
    shell_.set_translator(translator_);
    pane_search_.set_translator(translator_);
    node_docs_.set_theme(shell_.theme());
    node_docs_.set_catalog(editor_catalog_);
    node_docs_.set_notice_callback([this](std::string msg, bool is_error) {
        set_notice(std::move(msg), is_error);
    });
    node_docs_.set_path_picker_callback([this](HWND owner, std::string_view schema_id, const InputSchema& input,
                                              std::string_view current) -> std::optional<std::string> {
        if (in_modal_dialog_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
            return std::nullopt;
        }
        const std::string key = std::string(schema_id) + "-" + std::to_string(input.id);
        OpenDialogResult result;
        {
            ModalDialogGuard guard(in_modal_dialog_, pending_file_drain_, pending_fatal_finalize_, hwnd_);
            result = browse_node_input_path(owner, input, current, last_input_directory(key), &open_dialog_session_);
        }
        if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return std::nullopt;
        if (!result.error.empty()) {
            set_notice(std::move(result.error), true);
            return std::nullopt;
        }
        if (result.path.empty()) return std::nullopt;
        std::string path = path_to_utf8(result.path);
        remember_input_directory(key, input.kind == "directory" ? path : std::string(parent_directory_path(path, 1)));
        return path;
    });
    update_native_chrome();
    update_shell_layout();

    // Build font atlas once on CPU using private bundled Open Sans (<exe_dir>/resources/fonts)
    // plus stock icon masks; keep only glyph/icon metrics on UI thread and transfer pixel
    // ownership to RenderWorker for GPU upload (zero duplicate CPU pixel retention).
    const std::filesystem::path bundled_fonts_dir = startup_opts_.backend.exe_dir.empty()
        ? std::filesystem::path{}
        : (startup_opts_.backend.exe_dir / "resources" / "fonts");
    font_atlas_ = build_system_font_atlas(24.0f, bundled_fonts_dir);
    append_stock_icon_masks(font_atlas_, load_stock_icon_masks(hinstance_));
    FontAtlas upload_atlas{};
    upload_atlas.width = font_atlas_.width;
    upload_atlas.height = font_atlas_.height;
    upload_atlas.base_px = font_atlas_.base_px;
    upload_atlas.line_height = font_atlas_.line_height;
    upload_atlas.ascent = font_atlas_.ascent;
    upload_atlas.stock_icon_top = font_atlas_.stock_icon_top;
    upload_atlas.glyphs = font_atlas_.glyphs;
    upload_atlas.pixels = std::move(font_atlas_.pixels);
    font_atlas_.pixels.shrink_to_fit();

    // Configure docked preview host (starts collapsed with user_hidden == false so handle-v1
    // broadcasts auto-open immediately unless user deliberately hides the pane).
    preview_host_.set_draw_style(preview::PreviewLayer::AboveChrome, 4.0f, 1.0f, true, true);
    preview_host_.set_user_hidden(false);
    preview_host_.set_visible(false);
    preview_host_.set_release_callback([this](std::string tok) {
        backend_.release_preview_run(tok);
    });
    preview_host_.set_notify_callback([this, hwnd = hwnd_]() {
        if (hwnd && !preview_notify_pending_.exchange(true, std::memory_order_seq_cst)) {
            ::PostMessageW(hwnd, kWmAppPreviewEvent, 0, 0);
        }
    });
    backend_.set_broadcast_listener(preview_host_.broadcast_listener());

    render_worker_.set_notify_callback([hwnd = hwnd_]() {
        if (hwnd) {
            ::PostMessageW(hwnd, kWmAppRenderEvent, 0, 0);
        }
    });
    file_worker_.set_notify_callback([hwnd = hwnd_]() {
        if (hwnd) {
            ::PostMessageW(hwnd, kWmAppFileEvent, 0, 0);
        }
    });
    backend_.set_notify_callback([this, hwnd = hwnd_]() {
        if (hwnd && !backend_notify_pending_.exchange(true, std::memory_order_seq_cst)) {
            ::PostMessageW(hwnd, kWmAppBackendEvent, 0, 0);
        }
    });

    // Bind Win32App::synced_scene_geometry() as the single authoritative geometry provider for
    // CanvasAuthoringController so render, fit, hit-testing, wire snap, and marquee selection
    // share one synchronized geometry owner (with full image inventory, activity, and shell scale).
    canvas_authoring_.bind_scene_geometry_provider([this]() -> const GraphSceneGeometry& {
        return synced_scene_geometry();
    });

    // Capture initial backend state once (subsequent updates arrive strictly via kWmAppBackendEvent).
    refresh_backend_state();
    if (::SetTimer(hwnd_, kTimerFeatureRefresh, 60'000, nullptr) == 0) {
        write_app_log("Feature states are read only on focus: no timer (Windows error "
            + std::to_string(::GetLastError()) + ").");
    }

    // Always initialize with a valid empty current-format graph (zero UI-thread disk I/O and
    // zero lazily-created authoring HWNDs on cold startup).
    apply_empty_document(false);
    initial_empty_doc_id_ = controller_.store().document_id();
    initial_empty_open_req_id_ = latest_open_request_id_;

    // Apply initial startup settings (offline catalog & non-English locale were already enqueued
    // on FileWorker prior to window/font-atlas initialization to keep ordinary cached launches instant).
    {
        auto startup_settings = FileWorkResult::from_isolated_settings(std::move(*startup_opts_.startup_settings));
        startup_opts_.startup_settings.reset();
        startup_advanced_flags_ = {
            startup_settings.ok && startup_settings.settings.hardware_acceleration,
            startup_settings.ok && startup_settings.settings.allow_multiple_instances,
        };
        startup_advanced_flags_captured_ = true;
        if (!startup_settings.ok) {
            sync_theme_from_settings(/*notify_observers=*/false);
            sync_preview_backdrop_from_settings();
            notify_advanced_flags_hook_if_changed();
        }
        handle_isolated_settings_result(startup_settings);
    }
    refresh_io_status();

    for (const auto& extra_file : startup_opts_.additional_open_files) {
        if (!extra_file.empty()) {
            pending_second_instance_opens_.push_back({extra_file});
        }
    }
    if (startup_opts_.initial_file) {
        // Explicit --open runs asynchronously; on failure keeps the blank graph and discloses error.
        (void)enqueue_open_path(*startup_opts_.initial_file, true);
    } else if (startup_opts_.open_example) {
        apply_example_document();
    }

    // Drain any already-completed FileWorker results (offline catalog / locale) before deciding
    // splash vs editor so ordinary cached launches open straight to the usable editor with zero flash.
    drain_file_work_results();
    sync_startup_splash_state();
    update_window_title();
    update_shell_layout();

    // Apply show_cmd before starting the render worker so SW_SHOWMINIMIZED / SW_SHOWMAXIMIZED /
    // SW_HIDE establish the true initial client extent prior to swapchain creation.
    show_main_window();
    ::UpdateWindow(hwnd_);
    sync_shell_usage_source();

    // Start dedicated Vulkan render owner thread off the Win32 pump.
    std::optional<std::filesystem::path> software_icd_manifest;
    if (!startup_advanced_flags_.hardware_acceleration) {
        software_icd_manifest = startup_opts_.backend.exe_dir / "resources" / "graphics" / "swiftshader"
            / "vk_swiftshader_icd.json";
    }
    render_lifecycle_ = RenderLifecycle::Initializing;
    has_submitted_first_frame_ = false;
    if (!render_worker_.start(
            hwnd_, client_w_, client_h_, std::move(upload_atlas), std::move(software_icd_manifest),
            bundled_fonts_dir)) {
        render_lifecycle_ = RenderLifecycle::SurfaceGone;
        fatal_exit_pending_ = true;
        exit_code_ = 1;
        fatal_error_message_ = "Failed to start Vulkan render worker thread.";
        handle_fatal_render_after_surface_gone();
        goto done;
    }
    if (single_instance_ && single_instance_->holds_lock()) {
        std::wstring ipc_err;
        if (!single_instance_->attach_ipc_window(hwnd_, hinstance_, kWmAppSecondInstance, &ipc_err)) {
            single_instance_->release();
            single_instance_ = nullptr;
            const std::wstring msg = ipc_err.empty()
                ? L"Failed to initialize single-instance IPC receiver window."
                : ipc_err;
            ::OutputDebugStringW((msg + L"\n").c_str());
            const std::string utf8_msg = path_to_utf8(std::filesystem::path(msg));
            std::fprintf(stderr, "%s\n", utf8_msg.c_str());
            if (show_cmd_ != SW_HIDE) {
                ::MessageBoxW(hwnd_, msg.c_str(), L"chaiNNer", MB_ICONERROR | MB_OK);
            }
            fatal_exit_pending_ = true;
            exit_code_ = 1;
            render_lifecycle_ = RenderLifecycle::Releasing;
            render_worker_.request_shutdown();
            goto done;
        }
    }
    if (backend_autostart_enabled_) {
        BackendLaunchOptions launch = startup_opts_.backend;
        launch.is_initial_startup = true;
        start_backend(std::move(launch));
    }

    // Event-driven message loop: sleeps in GetMessageW when idle (0% CPU, 0 redundant submits).
    // Routes modeless AuthoringPanel messages through translate_message BEFORE ordinary dispatch
    // in BOTH message retrieval loops, and keeps HWND pumping through Vulkan WSI lifecycle.
    {
        auto dispatch_message = [&](MSG& m) {
            if (m.message >= WM_KEYFIRST && m.message <= WM_KEYLAST && m.hwnd != hwnd_
                && is_inline_color_fade_window(hwnd_, ::GetAncestor(m.hwnd, GA_ROOT))) return;
            if (m.hwnd == hwnd_ && m.message >= WM_KEYFIRST && m.message <= WM_UNICHAR && vsview_has_keyboard_focus()) {
                // the app's global shortcuts (run, stop, save, open, ...) stay with the app; every other key,
                // a shortcut that matches no command (Ctrl+5 without five recent files) too, goes to the viewer
                if (m.message == WM_KEYDOWN && modal_loop_depth_ == 0u && !closing_for_render_release_
                    && !destroy_window_called_ && !fatal_exit_pending_) {
                    const KeyModifiers mods = query_key_modifiers();
                    if (is_app_shortcut_over_viewer(static_cast<unsigned>(m.wParam), mods.ctrl, mods.shift,
                                                    mods.alt || mods.altgr)
                        && handle_stock_accelerator_keydown(m)) {
                        return;
                    }
                }
                ::TranslateMessage(&m);
                ::DispatchMessageW(&m);
                return;
            }
            // 1. AltGr (Right Alt / Ctrl+Alt) must never trigger Ctrl+... command shortcuts in
            //    canvas, shell, inline editor, or authoring panels; translate directly to text input.
            if (m.message == WM_KEYDOWN && is_altgr_active()) {
                ::TranslateMessage(&m);
                ::DispatchMessageW(&m);
                return;
            }
            if (shell_.translate_menu_key(m, suppress_next_alt_menu_ || drag_mode_ == DragMode::DragNode)) {
                if (m.wParam == VK_MENU && m.message == WM_SYSKEYUP) on_alt_key_transition(false);
                return;
            }
            // 2. Modal Node Documentation overlay owns its keyboard navigation and blocks background shortcuts.
            if (node_docs_.is_open()) {
                if (modal_loop_depth_ == 0u && handle_stock_accelerator_keydown(m)) return;
                if (node_docs_.translate_message(m)) return;
                ::TranslateMessage(&m);
                ::DispatchMessageW(&m);
                return;
            }
            if (on_focused_simple_select_message(m)) return;
            // 3. Scoped full-window preview viewer takes priority BEFORE background command shortcuts.
            if (maximized_preview_ && m.message == WM_KEYDOWN
                && !(m.hwnd == hwnd_ && (m.wParam == VK_APPS || m.wParam == VK_F10))) {
                if (modal_loop_depth_ == 0u && !is_any_modal_open() && handle_stock_accelerator_keydown(m)) return;
                if (inline_node_editor_.owns_edit(m.hwnd)) {
                    if (!inline_node_editor_.translate_message(*this, m)) {
                        ::TranslateMessage(&m);
                        ::DispatchMessageW(&m);
                    }
                    return;
                }
                const HWND root = ::GetAncestor(m.hwnd, GA_ROOT);
                if (root == hwnd_ || (root != nullptr && ::GetWindow(root, GW_OWNER) == hwnd_)) {
                    const KeyModifiers mods = query_key_modifiers();
                    if (!mods.ctrl && !mods.alt) {
                        const bool repeated = (m.lParam & (static_cast<LPARAM>(1) << 30)) != 0;
                        on_key_down(m.wParam, repeated);
                    }
                    return;
                }
            }
            // 4. Editor shell (Nodes sidebar search/list keyboard handling) and inline node editor
            //    take priority for their owned controls before global background accelerators.
            if (pane_search_.translate_message(m)) return;
            if (shell_.translate_message(m)) return;
            if (inline_node_editor_.translate_message(*this, m)) return;
            // 4. Stock menu accelerators and focus-aware Edit shortcuts.
            if (m.message == WM_KEYDOWN
                && modal_loop_depth_ == 0u
                && !is_any_modal_open()
                && !startup_failure_exit_pending_
                && !closing_for_render_release_
                && !destroy_window_called_
                && !fatal_exit_pending_
                && handle_stock_accelerator_keydown(m)) {
                return;
            }
            // 5. Modeless authoring tool windows (Palette / Inspector).
            if (authoring_panel_.is_created() && authoring_panel_.translate_message(&m)) {
                return;
            }
            ::TranslateMessage(&m);
            ::DispatchMessageW(&m);
        };

        const auto dispatch_pending_select_input = [&] {
            while (auto input = std::exchange(pending_inline_select_input_, std::nullopt)) {
                if (!::IsWindow(input->message.hwnd)) continue;
                const UINT kind = input->message.message;
                // Replay the actual click against current geometry. Only reopening the exact
                // Select just closed by this press is suppressed.
                if (kind == WM_LBUTTONDOWN || kind == WM_LBUTTONDBLCLK) {
                    inline_select_reopen_suppressed_ = std::move(input->closed_select);
                }
                dispatch_message(input->message);
                inline_select_reopen_suppressed_.reset();
            }
        };
        MSG msg{};
        for (;;) {
            const BOOL gm = ::GetMessageW(&msg, nullptr, 0, 0);
            if (gm <= 0) {
                if (gm == 0 && !fatal_exit_pending_ && !startup_failure_exit_pending_) {
                    exit_code_ = static_cast<int>(msg.wParam);
                } else if (gm < 0 && !fatal_exit_pending_ && !startup_failure_exit_pending_) {
                    exit_code_ = 1;
                }
                break;
            }
            dispatch_pending_select_input();
            dispatch_message(msg);

            // Drain any immediately queued messages before publishing at most one FrameScene
            // into RenderWorker's bounded latest-wins mailbox.
            bool saw_quit = false;
            for (;;) {
                // Finish the old popup's edit before dispatching the original outside event.
                dispatch_pending_select_input();
                if (!::PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                    if (pending_inline_select_input_) continue;
                    break;
                }
                if (msg.message == WM_QUIT) {
                    if (!fatal_exit_pending_ && !startup_failure_exit_pending_) {
                        exit_code_ = static_cast<int>(msg.wParam);
                    }
                    saw_quit = true;
                    break;
                }
                // PeekMessage can service a synchronous Win32 request. Preserve the message it
                // already returned if that request dismissed a Select.
                dispatch_pending_select_input();
                dispatch_message(msg);
            }
            if (saw_quit) {
                break;
            }

            // Apply deferred worker results once any modal dialog has closed.
            if (!is_any_modal_open() && !close_after_editor_alert_) {
                if (pending_file_drain_) {
                    drain_file_work_results();
                }
                const bool catalog_revalidated = check_live_catalog_revalidation();
                check_deferred_open();
                if (catalog_revalidated) check_pending_run();
                if (pending_fatal_finalize_) {
                    drain_render_events();
                }
                present_startup_failure_if_needed();
                surface_startup_install_warning_if_needed();
                present_editor_alerts();
                discard_update_without_restart();
                present_update_notices();
                finish_format_chain();
                if (!pending_second_instance_opens_.empty()) {
                    process_pending_second_instance();
                }
            }

            submit_frame_if_changed(false);
        }
    }

done:
    // If the loop exited unexpectedly (e.g. external WM_QUIT) while Vulkan WSI is still active,
    // keep pumping HWND messages until the render owner thread confirms the surface is gone.
    exiting_message_loop_ = true;
    if (single_instance_) {
        single_instance_->set_accepting_handoffs(false);
    }
    node_docs_.destroy();
    flush_pending_settings_save();
    stop_settings_and_anim_timers();
    settings_dialog_.request_close();
    dependency_dialog_.request_close();
    filter_library_dialog_.request_close();
    authoring_panel_.destroy();
    const bool surface_released = pump_until_surface_released();
    if (surface_released) {
        destroy_window_once();
    } else {
        // the stuck render thread may still present to the window: it is hidden, not destroyed, so that nothing
        // that thread does with a destroyed window can end the process before the saves and the backend below
        // are done; the window goes with the process (TerminateProcess at the end)
        write_app_log("Close: the renderer did not release its window surface within 5 s; shutting down without it.");
        ::ShowWindow(hwnd_, SW_HIDE);
    }
    if (single_instance_) {
        // Destroy the IPC HWND now that message pumping has ended, while holding the kernel mutex
        // until settings/document saves and backend shutdown finish cleanly.
        single_instance_->detach_ipc_window();
    }
    drain_second_instance_handoffs(/*allow_focus=*/false);

    backend_.set_broadcast_listener({});
    preview_host_.set_release_callback({});
    preview_host_.set_notify_callback({});
    render_worker_.set_notify_callback({});
    file_worker_.set_notify_callback({});
    backend_.set_notify_callback({});
    canvas_authoring_.unbind_scene_geometry();

    // Join render owner ONLY after surface is already released and window message pumping is over.
    // A render thread that never released the surface is not joined (that would hang the exit).
    if (surface_released) render_worker_.join();
    preview_host_.shutdown();
    file_worker_.shutdown();
    // Surface any durable save failure that finished during forced shutdown (e.g. external WM_QUIT).
    auto shutdown_results = std::move(deferred_file_results_);
    deferred_file_results_.clear();
    {
        auto tail = file_worker_.take_completed();
        shutdown_results.insert(
            shutdown_results.end(),
            std::make_move_iterator(tail.begin()),
            std::make_move_iterator(tail.end())
        );
    }
    for (const FileWorkResult& leftover : shutdown_results) {
        if (!leftover.ok && (leftover.kind == FileWorkResult::Kind::Save
            || leftover.kind == FileWorkResult::Kind::SaveIsolatedSettings)) {
            const std::string err = leftover.error.empty()
                ? ("Failed saving " + path_to_utf8(leftover.path.filename()) + " during shutdown.")
                : leftover.error;
            write_app_log("Save failed during shutdown: " + err);
        }
    }
    backend_.shutdown();
    drain_second_instance_handoffs(/*allow_focus=*/false);
    if (single_instance_) {
        single_instance_->release();
        single_instance_ = nullptr;
    }
    // the update's installer starts the app again in place of a relaunch
    if (!finish_update_at_exit()) launch_restarted_instance_if_requested();
    if (!surface_released) {
        // Saves, settings and the backend are done. Destructors would join the stuck render thread,
        // and a normal exit would unload the graphics driver under it, so end the process here.
        ::TerminateProcess(::GetCurrentProcess(), static_cast<UINT>(exit_code_));
    }
    return exit_code_;
}

} // namespace cn::app
