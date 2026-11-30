#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/editor_shell.hpp"
#include "platform/editor_menu_bar.hpp"

#include "authoring/catalog_query.hpp"
#include "core/app_version.hpp"
#include "core/i18n.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/editor_shell_assets.h"
#include "platform/pane_scroll_tick.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/selector_discovery.hpp"
#include "platform/shell_system_usage.hpp"
#include "platform/stock_icon_painter.hpp"
#include "render/frame_builder.hpp"
#include "render/stock_icons.hpp"
#include "render/text_shaper.hpp"

#include <commctrl.h>
#include <oleacc.h>
#include <windowsx.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

namespace cn::app {
namespace {

constexpr COLORREF kGold = RGB(214, 158, 46);
constexpr COLORREF kRun = RGB(154, 230, 180);
constexpr COLORREF kPause = RGB(250, 240, 137);
constexpr COLORREF kStop = RGB(254, 178, 178);

constexpr wchar_t kHeaderClass[] = L"ChaiNNerCEditorHeader";
constexpr wchar_t kSelectorClass[] = L"ChaiNNerCNodeSelector";
constexpr wchar_t kSelectorDragImageClass[] = L"ChaiNNerCSelectorDragImage";
constexpr wchar_t kUpdatesPopoverClass[] = L"ChaiNNerCUpdatesPopover";
constexpr UINT kSearchId = 7201;
constexpr UINT kUsageReady = WM_APP + 1;
constexpr UINT_PTR kNodeHoverTipTimer = 12;
constexpr UINT_PTR kNodeClickHintTimer = 13;
constexpr UINT_PTR kSelectorWidthTimer = 14;
constexpr UINT_PTR kNodesWheelTimer = 15;
constexpr UINT_PTR kHeaderFocusTimer = 16;
constexpr UINT_PTR kSidebarFocusTimer = 17;
constexpr UINT_PTR kSidebarDisclosureTimer = 18;
constexpr UINT_PTR kUpdatesPopoverDelayTimer = 19;
constexpr UINT_PTR kUpdatesPopoverCloseTimer = 20;
constexpr UINT kUpdatesPopoverDelayMs = 1000;
constexpr UINT kUpdatesPopoverOpenMs = 10000;
constexpr UINT kNodeHoverTipDelayMs = 500;
constexpr UINT kNodeClickHintDelayMs = 500;
constexpr ULONGLONG kSelectorWidthDurationMs = 250;
constexpr float kNodesCompactWidth = 76.0f;
constexpr float kBodyFontSize = 16.0f;
constexpr float kSmallFontSize = 14.0f;
constexpr float kSmallLineHeight = 1.5f * kSmallFontSize;
constexpr float kSelectorTabHeight = 42.0f;
constexpr float kSearchHeight = 40.0f;
constexpr float kNodeStripeWidth = 5.0f;
constexpr float kNodeCardRadius = 8.0f;
constexpr float kNodeTileMargin = 4.0f;
// The stock Windows selector begins a drag after four physical pixels at any DPI.
constexpr int kSelectorDragThresholdPx = 4;
constexpr COLORREF kGroupInk = RGB(113, 128, 150);
constexpr std::wstring_view kBrandTitle = L"chaiNNer";

using FocusClock = editor_modal_motion::Clock;

struct FocusTiming {
    float duration_ms;
    float x1, y1, x2, y2;
};

constexpr FocusTiming kFocusHalo{200.0f, 0.25f, 0.1f, 0.25f, 1.0f};
constexpr FocusTiming kNodeTileBorder{150.0f, 0.42f, 0.0f, 0.58f, 1.0f};

struct FocusTransition {
    FocusClock::time_point started{};
    float from = 0.0f;
    float duration_ms = 0.0f;
    bool target = false;

    float elapsed_ms(FocusClock::time_point now) const noexcept {
        return std::chrono::duration<float, std::milli>(now - started).count();
    }

    bool running(FocusClock::time_point now) const noexcept {
        return duration_ms > 0.0f && elapsed_ms(now) < duration_ms;
    }

    float eased_progress(FocusClock::time_point now, FocusTiming timing) const noexcept {
        if (!running(now)) return 1.0f;
        const float fraction = std::clamp(elapsed_ms(now) / duration_ms, 0.0f, 1.0f);
        return editor_modal_motion::bezier_ease(fraction, timing.x1, timing.y1, timing.x2, timing.y2);
    }

    void retarget(bool next, FocusClock::time_point now, FocusTiming timing, bool animate) noexcept {
        const float progress = eased_progress(now, timing);
        from = std::lerp(from, target ? 1.0f : 0.0f, progress);
        // CSS shortens a reversal by the unplayed part of the old transition's easing.
        duration_ms = animate ? timing.duration_ms - (1.0f - progress) * duration_ms : 0.0f;
        started = now;
        target = next;
    }

    float value(FocusClock::time_point now, FocusTiming timing) const noexcept {
        return std::lerp(from, target ? 1.0f : 0.0f, eased_progress(now, timing));
    }
};

int px(float value, float scale) noexcept {
    return static_cast<int>(std::lround(value * scale));
}

float selector_width_easing(float elapsed) noexcept {
    // CSS ease-in-out is cubic-bezier(0.42, 0, 0.58, 1).
    float low = 0.0f, high = 1.0f;
    for (int i = 0; i < 12; ++i) {
        const float t = (low + high) * 0.5f;
        const float u = 1.0f - t;
        const float x = 3 * u * t * (u * 0.42f + t * 0.58f) + t * t * t;
        if (x < elapsed) low = t;
        else high = t;
    }
    const float t = (low + high) * 0.5f;
    return t * t * (3.0f - 2.0f * t);
}

RECT rectangle(int x, int y, int w, int h) noexcept {
    return {x, y, x + w, y + h};
}

void fill(HDC dc, const RECT& bounds, COLORREF color) {
    ::SetDCBrushColor(dc, color);
    ::FillRect(dc, &bounds, static_cast<HBRUSH>(::GetStockObject(DC_BRUSH)));
}

void rounded(HDC dc, const RECT& r, int radius, COLORREF color,
             COLORREF border = CLR_INVALID) {
    const HGDIOBJ brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const HGDIOBJ pen = ::SelectObject(dc, ::GetStockObject(border == CLR_INVALID ? NULL_PEN : DC_PEN));
    ::SetDCBrushColor(dc, color);
    if (border != CLR_INVALID) ::SetDCPenColor(dc, border);
    ::RoundRect(dc, r.left, r.top, r.right, r.bottom, radius * 2, radius * 2);
    ::SelectObject(dc, pen);
    ::SelectObject(dc, brush);
}

void fill_sidebar_rounded(HDC dc, const RECT& bounds, int radius, COLORREF color) {
    rounded(dc, bounds, radius, color);
    // Fill the straight spans up to the same half-open edges at both raster scales.
    if (bounds.left + radius < bounds.right - radius) {
        fill(dc, {bounds.left + radius, bounds.top, bounds.right - radius, bounds.bottom}, color);
    }
    if (bounds.top + radius < bounds.bottom - radius) {
        fill(dc, {bounds.left, bounds.top + radius, bounds.right, bounds.bottom - radius}, color);
    }
}

void caret(HDC dc, const RECT& r, bool horizontal, bool positive, COLORREF color) {
    const LONG x = (r.left + r.right) / 2;
    const LONG y = (r.top + r.bottom) / 2;
    const LONG lead = positive ? (horizontal ? r.left : r.top) : (horizontal ? r.right : r.bottom);
    const LONG tip = positive ? (horizontal ? r.right : r.bottom) : (horizontal ? r.left : r.top);
    const std::array<POINT, 3> points = horizontal
        ? std::array<POINT, 3>{{{lead, r.top}, {tip, y}, {lead, r.bottom}}}
        : std::array<POINT, 3>{{{r.left, lead}, {x, tip}, {r.right, lead}}};
    const HGDIOBJ brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const HGDIOBJ pen = ::SelectObject(dc, ::GetStockObject(NULL_PEN));
    ::SetDCBrushColor(dc, color);
    ::Polygon(dc, points.data(), static_cast<int>(points.size()));
    ::SelectObject(dc, pen);
    ::SelectObject(dc, brush);
}

void label(HDC dc, const RECT& bounds, std::wstring_view text, HFONT font,
           COLORREF color, UINT alignment = DT_LEFT) {
    if (text.empty() || bounds.right <= bounds.left || bounds.bottom <= bounds.top) return;
    RECT r = bounds;
    const HGDIOBJ old_font = ::SelectObject(dc, font);
    ::SetTextColor(dc, color);
    ::SetBkMode(dc, TRANSPARENT);
    ::DrawTextW(dc, const_cast<wchar_t*>(text.data()), static_cast<int>(text.size()), &r,
                alignment | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS);
    ::SelectObject(dc, old_font);
}

int text_advance(HDC dc, std::wstring_view text, HFONT font) {
    const HGDIOBJ previous = ::SelectObject(dc, font);
    SIZE size{};
    ::GetTextExtentPoint32W(dc, text.data(), static_cast<int>(text.size()), &size);
    ::SelectObject(dc, previous);
    return static_cast<int>(size.cx);
}

COLORREF paint_over(COLORREF foreground, COLORREF surface, float opacity) noexcept {
    const auto mix = [&](BYTE ink, BYTE background) {
        return static_cast<BYTE>(background + (ink - background) * opacity);
    };
    return RGB(mix(GetRValue(foreground), GetRValue(surface)),
               mix(GetGValue(foreground), GetGValue(surface)),
               mix(GetBValue(foreground), GetBValue(surface)));
}

std::wstring wide(std::string_view text) {
    if (text.empty()) return {};
    const int count = static_cast<int>(text.size());
    const int size = ::MultiByteToWideChar(CP_UTF8, 0, text.data(), count, nullptr, 0);
    if (size <= 0) return {};
    std::wstring result(static_cast<size_t>(size), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, text.data(), count, result.data(), size);
    return result;
}

std::string read_query(HWND edit) {
    const int length = ::GetWindowTextLengthW(edit);
    if (length <= 0) return {};
    std::wstring text(static_cast<size_t>(length) + 1, L'\0');
    const int count = ::GetWindowTextW(edit, text.data(), length + 1);
    const int size = ::WideCharToMultiByte(CP_UTF8, 0, text.data(), count, nullptr, 0, nullptr, nullptr);
    if (size <= 0) return {};
    std::string result(static_cast<size_t>(size), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, text.data(), count, result.data(), size, nullptr, nullptr);
    return result;
}

std::wstring uppercase(std::string_view text) {
    std::wstring result = wide(text);
    if (!result.empty()) {
        ::CharUpperBuffW(result.data(), static_cast<DWORD>(result.size()));
    }
    return result;
}

const wchar_t* choose_body_font_face(bool has_open_sans) noexcept {
    return has_open_sans ? L"Open Sans" : L"Segoe UI";
}

HFONT make_font(int height, int weight, bool open_sans, DWORD quality = ANTIALIASED_QUALITY) {
    return ::CreateFontW(-std::max(1, height), 0, 0, 0, weight, FALSE, FALSE, FALSE,
                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                         quality, DEFAULT_PITCH, choose_body_font_face(open_sans));
}

bool register_open_sans(std::vector<std::wstring>& registered_paths) {
    registered_paths.clear();
    const std::filesystem::path fonts_dir = resolve_default_fonts_dir();
    if (fonts_dir.empty()) return false;
    const std::array<std::filesystem::path, 2> files = {
        fonts_dir / L"Open Sans" / L"OpenSans-VariableFont_wdth,wght.ttf",
        fonts_dir / L"Open Sans" / L"OpenSans-Italic-VariableFont_wdth,wght.ttf",
    };
    bool has_regular = false;
    for (size_t i = 0; i < files.size(); ++i) {
        std::wstring path = files[i].wstring();
        if (::AddFontResourceExW(path.c_str(), FR_PRIVATE, nullptr) > 0) {
            if (i == 0u) has_regular = true;
            registered_paths.push_back(std::move(path));
        }
    }
    return has_regular;
}

COLORREF accent(float r, float g, float b) noexcept {
    auto component = [](float value) {
        return static_cast<BYTE>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
    };
    return RGB(component(r), component(g), component(b));
}

COLORREF composite_icon_color(COLORREF color, COLORREF background, int opacity) noexcept {
    const auto mix = [opacity](BYTE foreground, BYTE base) {
        return (opacity * foreground + (100 - opacity) * base + 50) / 100;
    };
    return RGB(mix(GetRValue(color), GetRValue(background)), mix(GetGValue(color), GetGValue(background)),
               mix(GetBValue(color), GetBValue(background)));
}

COLORREF selector_hover_color(COLORREF color, COLORREF background, bool hot) noexcept {
    if (hot) return color;
    const auto mix = [](BYTE foreground, BYTE base) { return (3 * foreground + base) / 4; };
    return RGB(mix(GetRValue(color), GetRValue(background)), mix(GetGValue(color), GetGValue(background)),
               mix(GetBValue(color), GetBValue(background)));
}

std::string tooltip_heading(std::string_view title) {
    std::string markdown = "**";
    for (const char c : title) {
        if (c == '\\' || c == '*' || c == '_' || c == '[' || c == ']' || c == '\x60') markdown.push_back('\\');
        markdown.push_back(c);
    }
    markdown.append("**");
    return markdown;
}

// Converts stock i18next <Trans> markup (<em>...</em>, <star/>) to Markdown for SelectorDiscovery tooltips.
std::string trans_tooltip_to_markdown(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 8u);
    size_t i = 0;
    while (i < raw.size()) {
        if (raw.compare(i, 4u, "<em>") == 0) {
            out.push_back('*');
            i += 4u;
        } else if (raw.compare(i, 5u, "</em>") == 0) {
            out.push_back('*');
            i += 5u;
        } else if (raw.compare(i, 7u, "<star/>") == 0) {
            out.append("\xE2\x98\x85");
            i += 7u;
        } else if (raw.compare(i, 8u, "<star />") == 0) {
            out.append("\xE2\x98\x85");
            i += 8u;
        } else {
            out.push_back(raw[i++]);
        }
    }
    return out;
}

enum class RowKind { Favorites, Category, Group, Node, Empty, DependencyHint };
enum ShellElement : uint32_t {
    HeaderButton = 1u, SidebarRow, SidebarStar, SearchClear,
    SidebarTabs, SidebarTab, SidebarPanel, CategoryToggle, SelectorToggle,
};

RECT client_rect(HWND hwnd) noexcept {
    RECT result{};
    ::GetClientRect(hwnd, &result);
    return result;
}
struct PaintBuffer {
    HDC dc = nullptr;
    HBITMAP bitmap = nullptr;
    HGDIOBJ previous = nullptr;
    int width = 0;
    int height = 0;

    ~PaintBuffer() { reset(); }

    void reset() noexcept {
        if (previous) ::SelectObject(dc, previous);
        if (bitmap) ::DeleteObject(bitmap);
        if (dc) ::DeleteDC(dc);
        previous = nullptr;
        bitmap = nullptr;
        dc = nullptr;
    }

    HDC update(HDC target, int w, int h) {
        if (dc && width == w && height == h) return dc;
        reset();
        dc = ::CreateCompatibleDC(target);
        if (dc) bitmap = ::CreateCompatibleBitmap(target, w, h);
        if (!bitmap) {
            reset();
            return target;
        }
        previous = ::SelectObject(dc, bitmap);
        width = w;
        height = h;
        return dc;
    }
};

bool register_surface(HINSTANCE instance, const wchar_t* name, WNDPROC proc) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_DBLCLKS;
    wc.lpfnWndProc = proc;
    wc.hInstance = instance;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = name;
    return ::RegisterClassExW(&wc) != 0 || ::GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

} // namespace

EditorShellLayout layout_editor_shell(
    unsigned width, unsigned height, float scale, float selector_width, unsigned menu_height
) noexcept {
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const float margin = static_cast<float>(px(8, scale));
    const float top = static_cast<float>(menu_height) + margin;
    const float right = std::max(margin, w - margin);
    const float bottom = std::max(top, h - margin);
    const float header_bottom = std::min(bottom, top + static_cast<float>(px(56, scale)));
    const float content_top = std::min(bottom, header_bottom + margin);
    const float sidebar_right = std::clamp(margin + static_cast<float>(px(selector_width, scale)),
        margin, std::max(margin, right - static_cast<float>(px(184, scale))));
    return {
        {margin, top, right, header_bottom},
        {margin, content_top, sidebar_right, bottom},
        {std::min(right, sidebar_right + margin), content_top, right, bottom},
    };
}

struct EditorShell::Impl {
    EditorMenuBar menu_bar;

    struct MenuText {
        MSAAMENUINFO accessibility{};
        std::wstring title;
        std::wstring shortcut;
        bool top_level = false;
        bool submenu = false;
    };

    struct Row {
        RowKind kind;
        int top;
        int height;
        std::wstring text;
        std::string id;
        COLORREF color = CLR_INVALID;
        std::optional<size_t> icon = std::nullopt;
        bool stripe = false;
        bool in_favorites = false;
        int section = -1;
    };

    struct SidebarSection {
        int heading = 0;
        int end = 0;
        int body_top = 0;
        int full_height = 0;
        int visible_height = 0;
        int hidden_before = 0;
        FocusClock::time_point started{};
        float height_from = 1.0f;
        float opacity_from = 1.0f;
        float height_fraction = 1.0f;
        float opacity = 1.0f;
        bool expanded = true;
        bool moving = false;
        FocusTransition chevron;

        void advance(FocusClock::time_point now) noexcept {
            if (!moving) return;
            const float elapsed = std::chrono::duration<float, std::milli>(now - started).count();
            const float height_ms = expanded ? 300.0f : 200.0f;
            const float opacity_ms = expanded ? 400.0f : 300.0f;
            const float target = expanded ? 1.0f : 0.0f;
            const auto progress = [elapsed](float duration) {
                return editor_modal_motion::bezier_ease(std::clamp(elapsed / duration, 0.0f, 1.0f),
                    0.25f, 0.1f, 0.25f, 1.0f);
            };
            height_fraction = std::lerp(height_from, target, progress(height_ms));
            opacity = std::lerp(opacity_from, target, progress(opacity_ms));
            moving = elapsed < opacity_ms;
        }

        void finish() noexcept {
            height_fraction = opacity = expanded ? 1.0f : 0.0f;
            moving = false;
            chevron.target = expanded;
            chevron.duration_ms = 0.0f;
        }

        void retarget(bool next, FocusClock::time_point now, bool animate) noexcept {
            if (next == expanded) return;
            // Reverse from the applied height and opacity. Once clipped to zero, no
            // more paint ticks are needed, but a reversal still samples the fading tail.
            if (!expanded && height_fraction == 0.0f) advance(now);
            height_from = height_fraction;
            opacity_from = opacity;
            started = now;
            expanded = next;
            const float target = expanded ? 1.0f : 0.0f;
            moving = animate && (height_from != target || opacity_from != target);
            chevron.retarget(next, now, kFocusHalo, animate);
            if (!animate) finish();
        }
    };

    struct RowTarget {
        std::string schema_id;
        bool in_favorites = false;
        int row_index = -1;
        RowKind kind = RowKind::Node;

        bool matches(const Row& row) const noexcept {
            return row.kind == kind && row.id == schema_id && row.in_favorites == in_favorites;
        }
    };

    struct Drag {
        RowTarget source;
        POINT press{};
        POINT image_hotspot{};
        double grab_x = 0;
        double grab_y = 0;
        bool started = false;
        POINT last_image_position{};
    };

    struct SidebarRowTransition {
        RowTarget row;
        FocusTransition transition;

        FocusTiming timing() const noexcept {
            return row.kind == RowKind::Node ? kNodeTileBorder : kFocusHalo;
        }
    };

    struct Header {
        std::array<bool, 3> enabled{};
        bool paused = false;
        bool stopping = false;
        unsigned stop_spinner_step = 0u;
        std::wstring status;
    };

    // Cached localized UI strings for the always-visible header & Nodes browser
    // (populated only on initial install and actual locale changes — zero per-paint lookup).
    struct ShellStrings {
        std::wstring nodes = L"Nodes";
        std::wstring search_placeholder = L"Search...";
        std::wstring collapse_expand_categories = L"Collapse/Expand Categories";
        std::wstring favorites_title = L"Favorites";
        std::string favorites_title_utf8 = "Favorites";
        std::wstring no_favorites = L"No Favorites.";
        std::string add_favorites_tooltip_compact_md =
            "Add Favorites by right-clicking nodes and selecting *Add to Favorites*.";
        std::string add_favorites_tooltip_expanded_md =
            "Add Favorites by hovering over nodes and clicking the \xE2\x98\x85 icon, or by right-clicking and selecting *Add to Favorites*.";
        std::wstring add_to_favorites = L"Add to Favorites";
        std::wstring remove_from_favorites = L"Remove from Favorites";
        std::wstring open_documentation = L"Open Documentation";
        std::wstring missing_nodes = L"Missing nodes? Click to open the dependency manager!";
        std::string missing_nodes_utf8 = "Missing nodes? Click to open the dependency manager!";

        std::wstring run = L"Run";
        std::wstring resume = L"Resume";
        std::wstring pause = L"Pause";
        std::wstring stop = L"Stop";
        std::wstring run_tip = L"Run (F5)";
        std::wstring resume_tip = L"Resume (F5)";
        std::wstring pause_tip = L"Pause (F6)";
        std::wstring stop_tip = L"Stop (F7)";
        std::wstring node_documentation = L"Node Documentation";
        std::wstring manage_dependencies = L"Manage Dependencies";
        std::wstring filter_library = L"Filter Library";
        std::string updates_available_one_fmt =
            "There are {{count}} packages with available dependency updates.";
        std::string updates_available_other_fmt =
            "There are {{count}} packages with available dependency updates.";
        std::wstring support_kofi_tooltip = L"Support chaiNNer on Ko-fi";
        std::wstring support_kofi_aria = L"Support chaiNNer";
        std::wstring settings = L"Settings";
        std::string update_available_fmt = "Update available ({{version}})";
        std::wstring update_available_aria = L"Update available";
        std::wstring updates_available_title = L"Updates Available";
        std::wstring cancel = L"Cancel";
        std::wstring close = L"Close";
        std::wstring open_dependency_manager = L"Open Dependency Manager";

        bool operator==(const ShellStrings&) const = default;
    };

    ~Impl() { destroy(); }

    enum class HeaderTipSource : uint8_t { None, Hover, Focus };
    enum class HeaderFocusSource : uint8_t { Keyboard, Pointer, Automation, Layout };
    static constexpr int kHeaderButtonCount = 9;
    // The update button follows the version tag; it is first in the tab order.
    static constexpr int kHeaderUpdateButton = 8;
    static constexpr std::array<int, kHeaderButtonCount> kHeaderTabOrder{8, 0, 1, 2, 3, 4, 5, 6, 7};

    HWND owner = nullptr;
    HWND header_window = nullptr;
    HWND nodes_window = nullptr;
    HWND search = nullptr;
    int header_hover_tip_key = -1;
    int header_active_tip_key = -1;
    HeaderTipSource header_tip_source = HeaderTipSource::None;
    int header_usage_press = -1;
    bool suppress_header_focus_tip = false;
    std::span<const uint8_t> logo;
    std::vector<std::wstring> private_font_paths;
    bool has_open_sans = false;
    HFONT font = nullptr;
    HFONT strong_font = nullptr;
    HFONT category_font = nullptr;
    HFONT small_font = nullptr;
    HFONT usage_font = nullptr;
    HFONT badge_font = nullptr;
    HFONT brand_font = nullptr;
    HFONT version_font = nullptr;
    HFONT popover_title_font = nullptr;
    HFONT popover_button_font = nullptr;
    int brand_title_advance = 0;
    int brand_version_advance = 0;
    HFONT menu_font = nullptr;
    HBRUSH menu_brush = nullptr;
    UINT menu_dpi = USER_DEFAULT_SCREEN_DPI;
    bool menu_light = false;
    bool menu_high_contrast = false;
    std::deque<MenuText> menu_text;
    // The item data of every owner-drawn popup separator.
    MSAAMENUINFO menu_separator{};
    PaintBuffer header_buffer;
    PaintBuffer nodes_buffer;
    PaintBuffer popover_buffer;
    PaintBuffer sidebar_panel_buffer;
    PaintBuffer sidebar_plate_buffer;
    StockIconPainter icon_painter;
    StockIconPainter logo_painter;
    std::span<const uint8_t> icon_masks;
    ShellSystemUsage usage_sampler;
    uint16_t usage_port = 0;
    bool usage_enabled = false;
    bool usage_active = false;
    uint16_t sampler_port = 0;
    std::vector<SystemUsageReading> readings;
    size_t dependency_updates = 0;
    std::string update_release_title;
    HWND updates_popover = nullptr;
    bool updates_popover_shown = false;
    EditorShellCommands commands{};
    AddNode add_node;
    FavoritesChanged favorites_changed;
    CanAddNode can_add_node;
    OpenDocumentation open_documentation;
    SelectorLayoutChanged selector_layout_changed;
    NodeDropBounds node_drop_bounds;
    SelectorDiscovery discovery;
    std::optional<RowTarget> hover_tip_target;
    std::optional<RowTarget> suppressed_hover_row;
    std::optional<RowTarget> click_hint_target;
    std::optional<RowTarget> menu_origin_target;
    accessibility::Window header_accessibility;
    accessibility::Window nodes_accessibility;
    EditorShellLayout bounds;
    EditorShellTheme theme;
    Header header;
    ShellStrings strings;
    std::wstring updates_available_help;
    float scale = 1.0f;
    bool overlay_active = false;
    bool overlay_waiting_for_present = false;
    int header_hover = -1;
    int header_press = -1;
    int header_focus = -1;
    int header_tab_anchor = -1;
    bool header_focus_visible = false;
    int header_focus_animation_target = -1;
    std::array<FocusTransition, kHeaderButtonCount> header_focus_transitions{};
    PaneScrollTick header_focus_tick;
    int row_hover = -1;
    int row_selected = -1;
    int row_focus = -1;
    int row_tab_anchor = -1;
    bool star_focus = false;
    bool clear_focus = false;
    uint32_t selector_focus = 0;
    bool sidebar_focus_visible = false;
    FocusTransition sidebar_tab_transition{};
    std::vector<SidebarRowTransition> sidebar_row_transitions;
    PaneScrollTick sidebar_focus_tick;
    uint32_t selector_pressed = 0;
    uint32_t selector_hot = 0;
    bool selector_compact = false;
    bool selector_hover = false;
    bool search_hot = false;
    bool custom_search_cue = false;
    bool selector_region_extended = false;
    bool clearing_search = false;
    float selector_width = kNodesExpandedWidth;
    float selector_width_start = kNodesExpandedWidth;
    ULONGLONG selector_width_start_ms = 0;
    bool favorite_hover = false;
    int scroll = 0;
    PaneWheelScroll wheel_scroll;
    PaneScrollTick sidebar_disclosure_tick;
    int intrinsic_content_height = 0;
    int content_height = 0;
    int thumb_grab = -1;
    bool favorites_collapsed = false;
    std::shared_ptr<const SchemaCatalog> catalog;
    std::vector<CatalogCategorySummary> categories;
    std::vector<std::string> favorite_order;
    std::unordered_set<std::string> favorite_ids;
    std::unordered_set<std::string> collapsed_categories;
    std::string query;
    std::vector<Row> rows;
    std::vector<SidebarSection> sections;
    std::optional<Drag> drag;
    HWND drag_image = nullptr;
    std::optional<std::string> favorite_press;
    std::optional<RowTarget> accordion_press;

    int dip(float value) const noexcept { return px(value, scale); }
    int css_border(float width = 1.0f) const noexcept { return std::max(1, static_cast<int>(width * scale)); }
    int list_top() const noexcept { return dip(kSelectorTabHeight + kSearchHeight); }
    int width() const noexcept { return static_cast<int>(bounds.nodes.width()); }
    int height() const noexcept { return static_cast<int>(bounds.nodes.height()); }
    int list_right() const noexcept { return std::max(0, width() - dip(9)); }
    int list_bottom() const noexcept { return std::max(list_top(), height() - dip(3)); }
    int max_scroll() const noexcept { return std::max(0, content_height - (list_bottom() - list_top())); }

    // Rows keep their uncollapsed positions. Only an accordion's clip and the offset of
    // following sections change as it opens or closes.
    const SidebarSection* sidebar_body(const Row& row) const noexcept {
        return row.section >= 0 && !can_expand_row(row) ? &sections[static_cast<size_t>(row.section)] : nullptr;
    }

    int sidebar_row_top(const Row& row) const noexcept {
        const int hidden = row.section < 0 ? intrinsic_content_height - content_height
            : sections[static_cast<size_t>(row.section)].hidden_before;
        return row.top - hidden;
    }

    int sidebar_row_bottom(const Row& row) const noexcept {
        const int bottom = sidebar_row_top(row) + row.height;
        if (const auto* body = sidebar_body(row))
            return std::min(bottom, body->body_top - body->hidden_before + body->visible_height);
        return bottom;
    }

    bool sidebar_row_revealed(const Row& row) const noexcept {
        return sidebar_row_top(row) < sidebar_row_bottom(row);
    }

    int first_sidebar_row(int position) const {
        const auto first = std::lower_bound(rows.begin(), rows.end(), position,
            [this](const Row& row, int pos) { return sidebar_row_bottom(row) <= pos; });
        return static_cast<int>(first - rows.begin());
    }

    RECT sidebar_row_clip(const Row& row) const noexcept {
        const int bottom = list_top() + sidebar_row_bottom(row) - scroll;
        return {0, list_top(), list_right(), std::min(list_bottom(), bottom)};
    }

    bool update_sidebar_sections() noexcept {
        int hidden = 0;
        bool changed = false;
        for (auto& section : sections) {
            const int visible = static_cast<int>(std::lround(
                section.height_fraction * static_cast<float>(section.full_height)));
            changed |= visible != section.visible_height;
            section.hidden_before = hidden;
            section.visible_height = visible;
            hidden += section.full_height - section.visible_height;
        }
        content_height = intrinsic_content_height - hidden;
        scroll = std::clamp(scroll, 0, max_scroll());
        return changed;
    }
    COLORREF body_text(COLORREF surface, float opacity = 1.0f) const noexcept {
        return paint_over(theme.body_ink, surface, opacity * (theme.is_light ? 1.0f : 0.92f));
    }
    COLORREF accordion_divider() const noexcept {
        return theme.is_light ? theme.neutral_200
            : paint_over(RGB(255, 255, 255), theme.node_selector_bg, 0.16f);
    }
    COLORREF search_background() const noexcept {
        if (::GetFocus() == search) return theme.node_selector_bg;
        if (theme.is_light) return search_hot ? theme.neutral_200 : theme.neutral_100;
        // Stock rasterizes the 4% and 6% white overlays with byte alpha.
        const float opacity = (search_hot ? 15.0f : 10.0f) / 255.0f;
        return paint_over(RGB(255, 255, 255), theme.node_selector_bg, opacity);
    }
    RECT search_field_bounds() const noexcept { return {0, dip(kSelectorTabHeight), width(), list_top()}; }
    RECT search_clear_bounds() const noexcept {
        RECT field = search_field_bounds();
        field.left = std::max(field.left, field.right - dip(kSearchHeight));
        return field;
    }
    void refresh_search() const {
        if (search) ::InvalidateRect(search, nullptr, TRUE);
        redraw_nodes();
    }
    void update_search_cue() const {
        if (!custom_search_cue) {
            ::SendMessageW(search, EM_SETCUEBANNER, TRUE,
                           reinterpret_cast<LPARAM>(selector_compact ? L"" : strings.search_placeholder.c_str()));
        }
        refresh_search();
    }
    int menu_px(int dip_size) const noexcept {
        return ::MulDiv(dip_size, static_cast<int>(menu_dpi), USER_DEFAULT_SCREEN_DPI);
    }
    COLORREF menu_background() const noexcept {
        if (menu_high_contrast) return ::GetSysColor(COLOR_MENU);
        return menu_light ? RGB(240, 240, 240) : RGB(31, 31, 31);
    }
    COLORREF menu_selection() const noexcept {
        if (menu_high_contrast) return ::GetSysColor(COLOR_HIGHLIGHT);
        return menu_light ? RGB(221, 221, 221) : RGB(60, 60, 60);
    }
    COLORREF menu_foreground(bool disabled, bool selected) const noexcept {
        if (menu_high_contrast) {
            return ::GetSysColor(disabled ? COLOR_GRAYTEXT : selected ? COLOR_HIGHLIGHTTEXT : COLOR_MENUTEXT);
        }
        if (disabled) return menu_light ? RGB(100, 100, 100) : RGB(156, 156, 156);
        return menu_light ? RGB(17, 24, 39) : RGB(248, 249, 250);
    }

    void redraw_nodes() const { if (nodes_window) ::InvalidateRect(nodes_window, nullptr, FALSE); }
    void redraw_header() const { if (header_window) ::InvalidateRect(header_window, nullptr, FALSE); }

    bool paint_icon(HDC dc, std::string_view name, const RECT& bounds, COLORREF color) {
        const auto mask = resolve_ui_icon_mask(icon_masks, name);
        return !mask.empty() && icon_painter.paint(dc, mask, bounds, color);
    }

    void paint_schema_icon(HDC dc, const Row& row, const RECT& bounds, COLORREF color, BYTE opacity = 255) {
        if (row.icon && icon_painter.paint(dc, stock_icon_pixels(icon_masks, *row.icon), bounds, color, opacity)) {
            return;
        }
        if (!paint_icon(dc, "BsQuestionDiamond", bounds, theme.muted_icon)) {
            label(dc, bounds, L"?", strong_font, theme.muted_icon, DT_CENTER);
        }
    }

    RECT centered_icon(const RECT& r, int size) const noexcept {
        return rectangle((r.left + r.right - size) / 2, (r.top + r.bottom - size) / 2, size, size);
    }

    RECT node_card(const Row& row) const noexcept {
        const int top = list_top() + sidebar_row_top(row) - scroll;
        const int inset = dip(15);
        return {inset, top, list_right() - inset, top + row.height};
    }

    RECT favorite_button(const RECT& card) const noexcept {
        return {card.right - dip(29), card.top, card.right - dip(3), card.bottom};
    }

    bool favorite_at(const Row& row, POINT pt) const noexcept {
        if (selector_compact || row.kind != RowKind::Node) return false;
        const RECT button = favorite_button(node_card(row));
        return ::PtInRect(&button, pt) != FALSE;
    }

    RECT selector_toggle_bounds() const noexcept {
        const int length = std::min(height(), dip(100));
        return rectangle(width(), (height() - length) / 2, dip(12), length);
    }

    RECT category_toggle_bounds() const noexcept {
        const int control_width = std::min(list_right(), dip(selector_compact ? 52 : 100));
        return rectangle((list_right() - control_width) / 2, list_top(), control_width, dip(8));
    }

    bool selector_toggle_focus_visible() const noexcept {
        return sidebar_focus_visible && selector_focus == SelectorToggle && ::GetFocus() == nodes_window;
    }

    bool show_selector_toggle() const noexcept {
        return !overlay_active && (selector_hover || selector_toggle_focus_visible());
    }

    void update_selector_region(bool force = false) {
        const bool extended = show_selector_toggle();
        if (!nodes_window || (!force && extended == selector_region_extended)) return;
        HRGN region = ::CreateRectRgn(0, 0, width(), height());
        if (!region) return;
        if (extended) {
            const RECT toggle = selector_toggle_bounds();
            if (const HRGN edge = ::CreateRectRgnIndirect(&toggle)) {
                ::CombineRgn(region, region, edge, RGN_OR);
                ::DeleteObject(edge);
            }
        }
        if (::SetWindowRgn(nodes_window, region, TRUE)) selector_region_extended = extended;
        else ::DeleteObject(region);
    }

    uint32_t selector_control_at(POINT point) const noexcept {
        const RECT toggle = selector_toggle_bounds();
        if (show_selector_toggle() && ::PtInRect(&toggle, point)) return SelectorToggle;
        const RECT categories_button = category_toggle_bounds();
        return ::PtInRect(&categories_button, point) ? static_cast<uint32_t>(CategoryToggle) : 0u;
    }

    void update_selector_hover(POINT point) {
        // Chromium keeps the source and both sidebar disclosure buttons hovered during its native drag.
        if (drag) return;
        const RECT panel{0, 0, width(), height()};
        const RECT toggle = selector_toggle_bounds();
        const bool inside = ::PtInRect(&panel, point) || ::PtInRect(&toggle, point);
        const bool changed = selector_hover != inside;
        selector_hover = inside;
        const RECT search_bounds = search_field_bounds();
        const bool new_search_hot = ::PtInRect(&search_bounds, point) != FALSE;
        if (search_hot != new_search_hot) {
            search_hot = new_search_hot;
            refresh_search();
        }
        const uint32_t hot = inside ? selector_control_at(point) : 0u;
        if (changed) update_selector_region();
        if (changed || hot != selector_hot) {
            selector_hot = hot;
            redraw_nodes();
        }
    }

    void update_selector_cursor() {
        POINT point{};
        if (::GetCursorPos(&point) && ::ScreenToClient(nodes_window, &point)) update_selector_hover(point);
    }

    bool set_selector_collapsed(bool collapsed, bool from_user = false) {
        if (selector_compact == collapsed) return false;
        selector_compact = collapsed;
        if (selector_compact && selector_focus == SidebarTab) selector_focus = SidebarPanel;
        if (selector_compact) star_focus = false;
        update_search_cue();
        const float target = selector_compact ? kNodesCompactWidth : kNodesExpandedWidth;
        if (from_user && nodes_window && selector_width != target
            && ::SetTimer(nodes_window, kSelectorWidthTimer, 16, nullptr)) {
            selector_width_start = selector_width;
            selector_width_start_ms = ::GetTickCount64();
        } else {
            if (nodes_window) ::KillTimer(nodes_window, kSelectorWidthTimer);
            selector_width_start_ms = 0;
            selector_width = target;
        }
        rebuild_rows();
        if (from_user && selector_layout_changed) selector_layout_changed(collapsed, true);
        return true;
    }

    void advance_selector_width() {
        if (selector_width_start_ms == 0) return;
        const auto elapsed = ::GetTickCount64() - selector_width_start_ms;
        const float target = selector_compact ? kNodesCompactWidth : kNodesExpandedWidth;
        const int previous = dip(selector_width);
        if (elapsed >= kSelectorWidthDurationMs) {
            selector_width = target;
            selector_width_start_ms = 0;
            ::KillTimer(nodes_window, kSelectorWidthTimer);
        } else {
            const float fraction = static_cast<float>(elapsed) / static_cast<float>(kSelectorWidthDurationMs);
            selector_width = std::lerp(selector_width_start, target, selector_width_easing(fraction));
        }
        if (dip(selector_width) != previous && selector_layout_changed) selector_layout_changed(selector_compact, false);
    }

    void clear_search() {
        clearing_search = true;
        ::SetWindowTextW(search, L"");
        clearing_search = false;
        focus_search();
    }

    void focus_selector_control(uint32_t kind, bool keyboard = true) {
        if (kind == SidebarTab && selector_compact) kind = SidebarPanel;
        if (keyboard || ::GetFocus() != nodes_window || selector_focus != kind) sidebar_focus_visible = keyboard;
        clear_focus = kind == SearchClear;
        selector_focus = clear_focus ? 0u : kind;
        row_focus = -1;
        row_tab_anchor = -1;
        star_focus = false;
        ::SetFocus(nodes_window);
        update_selector_region();
        redraw_nodes();
        nodes_accessibility.focus_changed({kind});
    }

    void focus_search() {
        clear_focus = false;
        selector_focus = 0;
        row_focus = -1;
        row_tab_anchor = -1;
        star_focus = false;
        ::SetFocus(search);
        update_selector_region();
        redraw_nodes();
    }

    void invoke_selector_control(uint32_t kind) {
        if (kind == SearchClear) clear_search();
        else if (kind == CategoryToggle) toggle_categories();
        else if (kind == SelectorToggle) set_selector_collapsed(!selector_compact, true);
    }

    void recreate_fonts() {
        const HFONT old_font = font;
        if (strong_font) ::DeleteObject(strong_font);
        if (category_font) ::DeleteObject(category_font);
        if (small_font) ::DeleteObject(small_font);
        if (usage_font) ::DeleteObject(usage_font);
        if (badge_font) ::DeleteObject(badge_font);
        if (brand_font) ::DeleteObject(brand_font);
        if (version_font) ::DeleteObject(version_font);
        if (popover_title_font) ::DeleteObject(popover_title_font);
        if (popover_button_font) ::DeleteObject(popover_button_font);
        const auto shell_font = [&](float size, int weight, DWORD quality = CLEARTYPE_QUALITY) {
            return make_font(dip(size), weight, has_open_sans, quality);
        };
        constexpr DWORD list_quality = ANTIALIASED_QUALITY;
        font = shell_font(kBodyFontSize, FW_NORMAL);
        strong_font = shell_font(kSmallFontSize, FW_BOLD, list_quality);
        category_font = shell_font(kBodyFontSize, FW_BOLD, list_quality);
        small_font = shell_font(kSmallFontSize, FW_NORMAL, list_quality);
        usage_font = shell_font(42.0f / 4.0f, FW_NORMAL);
        badge_font = shell_font(10, FW_BOLD);
        brand_font = shell_font(20, FW_BOLD);
        version_font = shell_font(kSmallFontSize, FW_MEDIUM);
        popover_title_font = shell_font(kBodyFontSize, FW_SEMIBOLD);
        popover_button_font = shell_font(kSmallFontSize, FW_SEMIBOLD);
        if (const HDC dc = ::GetDC(header_window)) {
            brand_title_advance = text_advance(dc, kBrandTitle, brand_font);
            brand_version_advance = text_advance(dc, kAppVersionLabel, version_font);
            ::ReleaseDC(header_window, dc);
        }
        if (search) ::SendMessageW(search, WM_SETFONT, reinterpret_cast<WPARAM>(font), FALSE);
        if (old_font) ::DeleteObject(old_font);
    }

    void recreate_menu_font() {
        const UINT dpi = ::GetDpiForWindow(owner);
        menu_dpi = dpi ? dpi : USER_DEFAULT_SCREEN_DPI;
        NONCLIENTMETRICSW metrics{};
        metrics.cbSize = sizeof(metrics);
        HFONT next = nullptr;
        if (::SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, metrics.cbSize, &metrics, 0, menu_dpi)) {
            next = ::CreateFontIndirectW(&metrics.lfMenuFont);
        }
        if (!next) next = make_font(menu_px(13), FW_NORMAL, false);
        if (next) {
            if (const HFONT old = std::exchange(menu_font, next)) ::DeleteObject(old);
        }
    }

    static LRESULT CALLBACK header_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (auto* self = instance_for(hwnd, msg, lp)) {
            if (self->overlay_waiting_for_present && msg == WM_NCHITTEST) return HTTRANSPARENT;
            return self->handle_header(hwnd, msg, wp, lp);
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    static LRESULT CALLBACK nodes_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (auto* self = instance_for(hwnd, msg, lp)) {
            if (self->overlay_waiting_for_present && msg == WM_NCHITTEST) return HTTRANSPARENT;
            return self->handle_nodes(hwnd, msg, wp, lp);
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    static LRESULT CALLBACK search_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR context) {
        const auto& self = *reinterpret_cast<const Impl*>(context);
        if (self.overlay_waiting_for_present) {
            if (msg == WM_NCHITTEST) return HTTRANSPARENT;
            if (msg == WM_GETOBJECT) return 0;
        }
        if (msg == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, search_proc, id);
        const LRESULT result = ::DefSubclassProc(hwnd, msg, wp, lp);
        if (msg != WM_PAINT && msg != WM_PRINTCLIENT) return result;
        if (self.selector_compact || ::GetWindowTextLengthW(hwnd) != 0
                || accessibility::native_text_composing(hwnd)) {
            return result;
        }
        const HDC dc = msg == WM_PAINT ? ::GetDC(hwnd) : reinterpret_cast<HDC>(wp);
        if (dc) {
            const auto ink = self.theme.is_light ? self.theme.neutral_500
                : paint_over(RGB(255, 255, 255), self.search_background(), 0.24f);
            label(dc, client_rect(hwnd), self.strings.search_placeholder, self.font, ink);
            if (msg == WM_PAINT) ::ReleaseDC(hwnd, dc);
        }
        return result;
    }

    static Impl* instance_for(HWND hwnd, UINT msg, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lp);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        }
        return reinterpret_cast<Impl*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }

    bool create(HWND host, HINSTANCE instance) {
        if (!register_surface(instance, kHeaderClass, header_proc)
            || !register_surface(instance, kSelectorClass, nodes_proc)
            || !register_surface(instance, kUpdatesPopoverClass, updates_popover_proc)) return false;
        owner = host;
        constexpr DWORD style = WS_CHILD | WS_CLIPSIBLINGS | WS_CLIPCHILDREN;
        header_window = ::CreateWindowExW(0, kHeaderClass, L"Execution", style | WS_TABSTOP,
            0, 0, 0, 0, host, nullptr, instance, this);
        nodes_window = ::CreateWindowExW(0, kSelectorClass, strings.nodes.c_str(), style | WS_TABSTOP,
            0, 0, 0, 0, host, nullptr, instance, this);
        if (nodes_window) {
            search = ::CreateWindowExW(0, L"EDIT", L"",
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL,
                0, 0, 0, 0, nodes_window,
                reinterpret_cast<HMENU>(static_cast<UINT_PTR>(kSearchId)), instance, nullptr);
        }
        updates_popover = ::CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, kUpdatesPopoverClass, L"",
            WS_POPUP | WS_CLIPSIBLINGS, 0, 0, 0, 0, host, nullptr, instance, this);
        if (!header_window || !nodes_window || !search || !updates_popover) {
            destroy();
            return false;
        }
        logo = load_stock_header_logo(instance);
        icon_masks = load_stock_icon_masks(instance);
        has_open_sans = register_open_sans(private_font_paths);
        recreate_fonts();
        ::SendMessageW(search, EM_SETLIMITTEXT, 256, 0);
        custom_search_cue = ::SetWindowSubclass(search, search_proc, 1u,
                                              reinterpret_cast<DWORD_PTR>(this)) != FALSE;
        update_search_cue();
        ::SendMessageW(search, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
        SelectorDiscovery::Callbacks discovery_callbacks{};
        discovery_callbacks.on_menu_action = [this](std::string_view schema_id, SelectorDiscovery::MenuAction action) {
            on_discovery_menu_action(schema_id, action);
        };
        discovery_callbacks.on_menu_dismissed = [this](bool restore_focus) {
            on_discovery_menu_dismissed(restore_focus);
        };
        discovery.create(owner, nodes_window, instance, icon_masks, has_open_sans, std::move(discovery_callbacks));
        discovery.set_theme(theme);
        discovery.set_scale(scale);
        accessibility::set_native_name(search, strings.search_placeholder.c_str());
        bind_accessibility();
        bind_popover_accessibility();
        rebuild_rows();
        return true;
    }

    bool header_tooltip_visible() const noexcept {
        return header_active_tip_key >= 0
            && discovery.active_tooltip_kind() == SelectorDiscovery::TooltipKind::HeaderTooltip;
    }

    void hide_header_tooltip() noexcept {
        header_active_tip_key = -1;
        header_tip_source = HeaderTipSource::None;
        if (discovery.active_tooltip_kind() == SelectorDiscovery::TooltipKind::HeaderTooltip) {
            discovery.hide_tooltip();
        }
    }

    void cancel_hover_tip_timer() noexcept {
        if (nodes_window) ::KillTimer(nodes_window, kNodeHoverTipTimer);
        hover_tip_target.reset();
    }

    void cancel_click_hint_timer() noexcept {
        if (nodes_window) ::KillTimer(nodes_window, kNodeClickHintTimer);
        click_hint_target.reset();
    }

    void hide_selector_tooltips() noexcept {
        cancel_hover_tip_timer();
        cancel_click_hint_timer();
        const auto kind = discovery.active_tooltip_kind();
        if (kind == SelectorDiscovery::TooltipKind::HoverDescription
            || kind == SelectorDiscovery::TooltipKind::AddNodeHint) {
            discovery.hide_tooltip();
        }
    }

    void dismiss_discovery(bool restore_focus) {
        hide_selector_tooltips();
        discovery.dismiss_context_menu(restore_focus);
    }

    int resolve_row_target(const RowTarget& target) const noexcept {
        for (size_t i = 0; i < rows.size(); ++i) {
            if (target.matches(rows[i])) return static_cast<int>(i);
        }
        return -1;
    }

    std::optional<RECT> visible_selector_row_screen(int index) const noexcept {
        if (!nodes_window || !::IsWindowVisible(nodes_window)
            || index < 0 || static_cast<size_t>(index) >= rows.size()) {
            return std::nullopt;
        }
        const Row& row = rows[static_cast<size_t>(index)];
        const RECT card = accessible_row_bounds(row);
        const RECT clip = sidebar_row_clip(row);
        RECT visible{};
        if (!::IntersectRect(&visible, &card, &clip)) return std::nullopt;
        ::MapWindowPoints(nodes_window, nullptr, reinterpret_cast<LPPOINT>(&visible), 2);
        return visible;
    }

    bool row_has_hover_tip(const Row& row) const noexcept {
        if (row.kind == RowKind::Node || row.id == "favorites-empty") return true;
        return selector_compact && (row.kind == RowKind::Category || row.kind == RowKind::Favorites
            || row.kind == RowKind::DependencyHint);
    }

    void update_node_hover_tip(int hovered_index) {
        if (discovery.menu_visible() || drag || thumb_grab >= 0 || overlay_active) {
            cancel_hover_tip_timer();
            if (discovery.active_tooltip_kind() == SelectorDiscovery::TooltipKind::HoverDescription) {
                discovery.hide_tooltip();
            }
            return;
        }
        if (hovered_index < 0 || static_cast<size_t>(hovered_index) >= rows.size()
            || !row_has_hover_tip(rows[static_cast<size_t>(hovered_index)])) {
            suppressed_hover_row.reset();
            cancel_hover_tip_timer();
            if (discovery.active_tooltip_kind() == SelectorDiscovery::TooltipKind::HoverDescription) {
                discovery.hide_tooltip();
            }
            return;
        }
        const Row& row = rows[static_cast<size_t>(hovered_index)];
        if (suppressed_hover_row) {
            if (suppressed_hover_row->matches(row)) {
                cancel_hover_tip_timer();
                return;
            }
            suppressed_hover_row.reset();
        }
        if (hover_tip_target && hover_tip_target->matches(row)) {
            return;
        }
        cancel_hover_tip_timer();
        if (discovery.active_tooltip_kind() == SelectorDiscovery::TooltipKind::HoverDescription) {
            discovery.hide_tooltip();
        }
        hover_tip_target = RowTarget{row.id, row.in_favorites, hovered_index, row.kind};
        if (nodes_window) {
            ::SetTimer(nodes_window, kNodeHoverTipTimer, kNodeHoverTipDelayMs, nullptr);
        }
    }

    void show_pending_hover_tip() {
        if (nodes_window) ::KillTimer(nodes_window, kNodeHoverTipTimer);
        if (!hover_tip_target || !catalog || discovery.menu_visible()
            || drag || thumb_grab >= 0 || overlay_active) {
            return;
        }
        if (row_hover < 0 || static_cast<size_t>(row_hover) >= rows.size()
            || !hover_tip_target->matches(rows[static_cast<size_t>(row_hover)])) {
            hover_tip_target.reset();
            return;
        }
        const auto anchor = visible_selector_row_screen(row_hover);
        if (!anchor) return;
        const auto& row = rows[static_cast<size_t>(row_hover)];
        std::string description;
        if (row.kind == RowKind::Node) {
            const auto* schema = catalog->find(row.id);
            if (!schema) return;
            if (selector_compact) description = tooltip_heading(schema->name) + "\n\n";
            description += schema->description;
            const auto availability = catalog->availability(row.id);
            if (availability == NodeAvailability::StagedEditOnlyPreStart
                || availability == NodeAvailability::EditOnlyUnavailableInLive) {
                description += "\n\nAvailable for editing. Execution requires a backend that registers this node.";
            }
        } else if (row.kind == RowKind::Category) {
            if (const auto* category = catalog->find_category(row.id)) description = tooltip_heading(category->name);
        } else if (row.kind == RowKind::Favorites) {
            description = tooltip_heading(strings.favorites_title_utf8);
        } else if (row.id == "favorites-empty") {
            description = selector_compact
                ? strings.add_favorites_tooltip_compact_md
                : strings.add_favorites_tooltip_expanded_md;
        } else if (row.kind == RowKind::DependencyHint) {
            description = strings.missing_nodes_utf8;
        }
        if (description.empty()) return;
        cancel_click_hint_timer();
        discovery.show_hover_tooltip(*anchor, description, *catalog);
    }

    void arm_click_hint(int index) {
        if (!nodes_window || overlay_active || index < 0 || static_cast<size_t>(index) >= rows.size()) return;
        const Row& row = rows[static_cast<size_t>(index)];
        if (row.kind != RowKind::Node) return;
        cancel_click_hint_timer();
        cancel_hover_tip_timer();
        RowTarget target{row.id, row.in_favorites, index};
        suppressed_hover_row = target;
        click_hint_target = std::move(target);
        ::SetTimer(nodes_window, kNodeClickHintTimer, kNodeClickHintDelayMs, nullptr);
    }

    void show_pending_click_hint() {
        if (nodes_window) ::KillTimer(nodes_window, kNodeClickHintTimer);
        const auto target = std::exchange(click_hint_target, std::nullopt);
        if (!target || discovery.menu_visible() || drag || thumb_grab >= 0 || overlay_active) return;
        const int idx = resolve_row_target(*target);
        if (idx < 0) return;
        const auto anchor = visible_selector_row_screen(idx);
        if (!anchor) return;
        cancel_hover_tip_timer();
        discovery.show_click_hint(*anchor);
    }

    void destroy() noexcept {
        cancel_selector_drag();
        menu_bar.destroy();
        usage_sampler.shutdown();
        usage_active = false;
        usage_enabled = false;
        usage_port = 0;
        sampler_port = 0;
        header_hover_tip_key = -1;
        header_usage_press = -1;
        hide_header_tooltip();
        hide_selector_tooltips();
        menu_origin_target.reset();
        suppressed_hover_row.reset();
        discovery.destroy();
        header_accessibility.close();
        nodes_accessibility.close();
        if (search && ::IsWindow(search)) accessibility::set_native_name(search, nullptr);
        close_updates_popover();
        popover_accessibility.close();
        if (updates_popover && ::IsWindow(updates_popover)) ::DestroyWindow(updates_popover);
        if (header_window && ::IsWindow(header_window)) ::DestroyWindow(header_window);
        if (nodes_window && ::IsWindow(nodes_window)) ::DestroyWindow(nodes_window);
        header_window = nullptr;
        nodes_window = nullptr;
        search = nullptr;
        logo = {};
        logo_painter.reset();
        for (HFONT* item : {&font, &strong_font, &category_font, &small_font, &usage_font, &badge_font,
                           &brand_font, &version_font, &popover_title_font, &popover_button_font, &menu_font}) {
            if (*item) ::DeleteObject(std::exchange(*item, nullptr));
        }
        for (const auto& path : private_font_paths) {
            ::RemoveFontResourceExW(path.c_str(), FR_PRIVATE, nullptr);
        }
        private_font_paths.clear();
        has_open_sans = false;
        if (menu_brush) ::DeleteObject(std::exchange(menu_brush, nullptr));
        menu_text.clear();
        header_buffer.reset();
        nodes_buffer.reset();
        sidebar_panel_buffer.reset();
        sidebar_plate_buffer.reset();
        icon_painter.reset();
        icon_masks = {};
    }

    void set_favorites(std::span<const std::string> schema_ids) {
        std::vector<std::string> order;
        std::unordered_set<std::string> ids;
        order.reserve(schema_ids.size());
        for (const auto& id : schema_ids) {
            if (!id.empty() && ids.insert(id).second) order.push_back(id);
        }
        if (order == favorite_order) return;
        favorite_order = std::move(order);
        favorite_ids = std::move(ids);
        rebuild_rows();
    }

    void toggle_favorite(const std::string& id) {
        if (favorite_ids.erase(id)) {
            std::erase(favorite_order, id);
        } else {
            favorite_ids.insert(id);
            favorite_order.push_back(id);
        }
        rebuild_rows();
        if (favorites_changed) favorites_changed(favorite_order);
    }

    std::wstring format_updates_available(size_t count) const {
        if (count == 0u) return {};
        std::string text = (count == 1u)
            ? strings.updates_available_one_fmt
            : strings.updates_available_other_fmt;
        const std::string num = std::to_string(count);
        constexpr std::string_view kCountNeedle = "{{count}}";
        size_t pos = 0;
        while ((pos = text.find(kCountNeedle, pos)) != std::string::npos) {
            text.replace(pos, kCountNeedle.size(), num);
            pos += num.size();
        }
        return wide(text);
    }

    int dependency_hint_height() const {
        if (selector_compact) return dip(16.0f + kSmallLineHeight);
        int height_px = dip(16.0f + 2.0f * kSmallLineHeight);
        if (nodes_window && strong_font) {
            const int usable_list_right = width() > dip(kNodesCompactWidth)
                ? list_right()
                : std::max(0, dip(kNodesExpandedWidth) - dip(9));
            const int text_w = std::max(dip(80), usable_list_right - dip(48));
            if (const HDC dc = ::GetDC(nodes_window)) {
                const HGDIOBJ old = ::SelectObject(dc, strong_font);
                RECT measured{0, 0, text_w, 0};
                ::DrawTextW(
                    dc,
                    strings.missing_nodes.c_str(),
                    static_cast<int>(strings.missing_nodes.size()),
                    &measured,
                    DT_CALCRECT | DT_CENTER | DT_WORDBREAK | DT_NOPREFIX
                );
                ::SelectObject(dc, old);
                ::ReleaseDC(nodes_window, dc);
                height_px = std::max(height_px, static_cast<int>(measured.bottom - measured.top) + dip(16));
            }
        }
        return height_px;
    }

    static ShellStrings build_shell_strings(const I18nTranslator& translator) {
        ShellStrings out{};
        auto tr_w = [&](std::string_view key, std::string_view fallback) {
            return wide(translator.translate(key, fallback));
        };

        out.nodes = tr_w("nodeSelector.nodes", "Nodes");
        out.search_placeholder = tr_w("search.placeholder", "Search...");
        out.collapse_expand_categories = tr_w(
            "tooltips.collapseExpandCategories",
            "Collapse/Expand Categories"
        );
        out.favorites_title_utf8 = translator.translate("favorites.title", "Favorites");
        out.favorites_title = wide(out.favorites_title_utf8);
        out.no_favorites = tr_w("favorites.noFavorites", "No Favorites.");
        out.add_favorites_tooltip_compact_md = trans_tooltip_to_markdown(
            translator.translate(
                "favorites.addFavoritesTooltip",
                "Add Favorites by right-clicking nodes and selecting <em>Add to Favorites</em>."
            )
        );
        out.add_favorites_tooltip_expanded_md = trans_tooltip_to_markdown(
            translator.translate(
                "favorites.addFavoritesTooltipExpanded",
                "Add Favorites by hovering over nodes and clicking the <star/> icon, or by right-clicking and selecting <em>Add to Favorites</em>."
            )
        );
        out.add_to_favorites = tr_w("favorites.addToFavorites", "Add to Favorites");
        out.remove_from_favorites = tr_w("favorites.removeFromFavorites", "Remove from Favorites");
        out.open_documentation = tr_w("documentation.openDocumentation", "Open Documentation");
        out.missing_nodes_utf8 = translator.translate(
            "search.missingNodes",
            "Missing nodes? Click to open the dependency manager!"
        );
        out.missing_nodes = wide(out.missing_nodes_utf8);

        out.run = tr_w("header.run", "Run");
        out.resume = tr_w("header.resume", "Resume");
        out.pause = tr_w("header.pause", "Pause");
        out.stop = tr_w("header.stop", "Stop");
        out.run_tip = out.run + L" (F5)";
        out.resume_tip = out.resume + L" (F5)";
        out.pause_tip = out.pause + L" (F6)";
        out.stop_tip = out.stop + L" (F7)";
        out.node_documentation = tr_w("documentation.title", "Node Documentation");
        out.manage_dependencies = tr_w("dependencyManager.manageDependencies", "Manage Dependencies");
        out.filter_library = tr_w("filterLibrary.title", "Filter Library");
        constexpr std::string_view kUpdatesFallback =
            "There are {{count}} packages with available dependency updates.";
        out.updates_available_one_fmt = translator.translate(
            "dependencyManager.updatesAvailableDescription_one",
            kUpdatesFallback
        );
        out.updates_available_other_fmt = translator.translate(
            "dependencyManager.updatesAvailableDescription_other",
            kUpdatesFallback
        );
        out.support_kofi_tooltip = tr_w("support.koFiTooltip", "Support chaiNNer on Ko-fi");
        out.support_kofi_aria = tr_w("support.koFiAria", "Support chaiNNer");
        out.settings = tr_w("common.settings", "Settings");
        out.update_available_fmt = translator.translate("header.updateAvailable", "Update available ({{version}})");
        out.update_available_aria = tr_w("header.updateAvailableAria", "Update available");
        out.updates_available_title = tr_w("dependencyManager.updatesAvailable", "Updates Available");
        out.cancel = tr_w("common.cancel", "Cancel");
        out.close = tr_w("common.close", "Close");
        out.open_dependency_manager = tr_w("dependencyManager.openDependencyManager", "Open Dependency Manager");
        return out;
    }

    // Updates localized row labels/heights in place on locale switches without re-searching the
    // catalog or disturbing the user's current query, focused row, selection, or tree scroll.
    void refresh_localized_rows() {
        wheel_scroll.cancel();
        dismiss_discovery(false);
        suppressed_hover_row.reset();
        int height_delta = 0;
        for (auto& entry : rows) {
            if (height_delta != 0) entry.top += height_delta;
            if (entry.kind == RowKind::Favorites) {
                entry.text = strings.favorites_title;
            } else if (entry.kind == RowKind::Empty && entry.id == "favorites-empty") {
                entry.text = strings.no_favorites;
            } else if (entry.kind == RowKind::DependencyHint) {
                entry.text = strings.missing_nodes;
                const int next_h = dependency_hint_height();
                if (next_h != entry.height) {
                    height_delta += (next_h - entry.height);
                    entry.height = next_h;
                }
            }
        }
        content_height += height_delta;
        scroll = std::clamp(scroll, 0, max_scroll());
        redraw_nodes();
        nodes_accessibility.structure_changed();
    }

    void set_translator(const I18nTranslator& translator) {
        ShellStrings next = build_shell_strings(translator);
        if (next == strings) return;

        const bool nodes_title_changed = (next.nodes != strings.nodes);
        const bool search_cue_changed = (next.search_placeholder != strings.search_placeholder);
        const bool rows_text_changed = (next.favorites_title != strings.favorites_title
            || next.no_favorites != strings.no_favorites
            || next.missing_nodes != strings.missing_nodes);
        const bool sidebar_other_changed = (nodes_title_changed
            || next.collapse_expand_categories != strings.collapse_expand_categories
            || next.add_to_favorites != strings.add_to_favorites
            || next.remove_from_favorites != strings.remove_from_favorites
            || next.open_documentation != strings.open_documentation
            || next.favorites_title_utf8 != strings.favorites_title_utf8
            || next.add_favorites_tooltip_compact_md != strings.add_favorites_tooltip_compact_md
            || next.add_favorites_tooltip_expanded_md != strings.add_favorites_tooltip_expanded_md
            || next.missing_nodes_utf8 != strings.missing_nodes_utf8);
        const bool header_changed = (next.run != strings.run
            || next.resume != strings.resume
            || next.pause != strings.pause
            || next.stop != strings.stop
            || next.run_tip != strings.run_tip
            || next.resume_tip != strings.resume_tip
            || next.pause_tip != strings.pause_tip
            || next.stop_tip != strings.stop_tip
            || next.node_documentation != strings.node_documentation
            || next.manage_dependencies != strings.manage_dependencies
            || next.filter_library != strings.filter_library
            || next.updates_available_one_fmt != strings.updates_available_one_fmt
            || next.updates_available_other_fmt != strings.updates_available_other_fmt
            || next.support_kofi_tooltip != strings.support_kofi_tooltip
            || next.support_kofi_aria != strings.support_kofi_aria
            || next.settings != strings.settings
            || next.update_available_fmt != strings.update_available_fmt
            || next.update_available_aria != strings.update_available_aria);

        strings = std::move(next);
        updates_available_help = format_updates_available(dependency_updates);
        if (updates_popover_visible()) {
            place_updates_popover();
            popover_accessibility.structure_changed();
        }

        if (!header_window || !nodes_window) return;

        if (nodes_title_changed) {
            ::SetWindowTextW(nodes_window, strings.nodes.c_str());
        }
        if (search_cue_changed && search) {
            update_search_cue();
            accessibility::set_native_name(search, strings.search_placeholder.c_str());
        }
        if (rows_text_changed) {
            refresh_localized_rows();
        } else if (sidebar_other_changed) {
            dismiss_discovery(false);
            redraw_nodes();
            nodes_accessibility.structure_changed();
        }
        if (header_changed) {
            if (header_tooltip_visible() && header_active_tip_key < kHeaderButtonCount) {
                refresh_header_tooltip();
            }
            redraw_header();
            header_accessibility.structure_changed();
        }
    }

    void rebuild_rows() {
        wheel_scroll.cancel();
        dismiss_discovery(false);
        suppressed_hover_row.reset();
        const auto focused = focused_sidebar_key(false);
        const auto tab_anchor = row_tab_anchor >= 0
            ? std::optional{row_key(rows[static_cast<size_t>(row_tab_anchor)])} : std::nullopt;
        const auto selected = row_selected >= 0
            ? std::optional{row_key(rows[static_cast<size_t>(row_selected)])} : std::nullopt;
        const auto now = FocusClock::now();
        std::vector<std::pair<std::string, SidebarSection>> moving_sections;
        for (auto& section : sections) {
            section.advance(now);
            if (section.moving) {
                moving_sections.emplace_back(std::move(rows[static_cast<size_t>(section.heading)].id),
                    std::move(section));
            }
        }
        sections.clear();
        rows.clear();
        const float border = static_cast<float>(css_border());
        float total_height = border;
        int section_index = -1;
        const auto add_space = [&](float css) { total_height += css * scale; };
        row_hover = row_selected = -1;
        favorite_hover = false;
        const StockNodeSearchQuery search_query(query);
        const bool filtering = !search_query.empty();
        std::unordered_set<std::string_view> matches;
        if (catalog && filtering) {
            for (const auto& category : categories) {
                for (const auto& group : category.groups) {
                    for (const auto& node : group.nodes) {
                        if (const NodeSchema* schema = catalog->find(node.schema_id);
                            schema && search_query.matches(*catalog, *schema)) {
                            matches.insert(node.schema_id);
                        }
                    }
                }
            }
        }
        auto visible = [&](const CatalogNodeSummary& node) {
            return !filtering || matches.contains(node.schema_id);
        };
        auto row = [&](RowKind kind, float h, std::wstring text, std::string id, COLORREF color) -> Row& {
            const int top = static_cast<int>(std::lround(total_height));
            add_space(h);
            if (kind == RowKind::Node) total_height += 2.0f * border;
            rows.push_back({kind, top, static_cast<int>(std::lround(total_height)) - top,
                            std::move(text), std::move(id), color});
            rows.back().section = section_index;
            return rows.back();
        };
        auto begin_section = [&](Row& heading) {
            SidebarSection section;
            const auto previous = std::ranges::find(moving_sections, heading.id,
                &std::pair<std::string, SidebarSection>::first);
            if (previous != moving_sections.end()) section = std::move(previous->second);
            else {
                section.expanded = row_expanded(heading);
                section.finish();
            }
            section.heading = static_cast<int>(rows.size()) - 1;
            section.body_top = heading.top + heading.height;
            section_index = static_cast<int>(sections.size());
            heading.section = section_index;
            sections.push_back(section);
        };
        auto end_section = [&] {
            add_space(10);
            auto& section = sections.back();
            section.full_height = static_cast<int>(std::lround(total_height)) - section.body_top;
            section.end = static_cast<int>(rows.size());
            section_index = -1;
        };
        auto for_each_node = [&](auto visit) {
            for (const auto& category : categories) {
                for (const auto& group : category.groups) {
                    for (const auto& node : group.nodes) {
                        if (visible(node)) visit(node);
                    }
                }
            }
        };
        auto append_node = [&](const CatalogNodeSummary& node, bool favorites) {
            Row& entry = row(RowKind::Node, 28, uppercase(node.name), node.schema_id,
                             accent(node.accent_r, node.accent_g, node.accent_b));
            if (const NodeSchema* schema = catalog->find(node.schema_id)) entry.icon = find_stock_icon(schema->icon);
            entry.stripe = node.kind == "generator" || node.kind == "collector";
            entry.in_favorites = favorites;
            add_space(kNodeTileMargin);
        };
        const auto reserve_node_list = [&](float top, size_t first) {
            // The stock NodeRepresentativeList reserves 30 CSS px per tile plus margins.
            // Its tiles still flow at their actual height with device-snapped borders.
            const auto count = static_cast<float>(rows.size() - first);
            const float height = (30.0f + kNodeTileMargin) * count + kNodeTileMargin;
            total_height = std::max(total_height, top + height * scale);
        };

        begin_section(row(RowKind::Favorites, 40, strings.favorites_title, {}, kGold));
        if (favorite_ids.empty()) {
            row(RowKind::Empty, 40, strings.no_favorites, "favorites-empty", theme.fg_300);
        } else {
            const float top = total_height;
            const size_t first = rows.size();
            add_space(kNodeTileMargin);
            for_each_node([&](const CatalogNodeSummary& node) {
                if (favorite_ids.contains(node.schema_id)) append_node(node, true);
            });
            reserve_node_list(top, first);
        }
        end_section();
        for (const auto& category : categories) {
            const bool contains_visible = std::any_of(category.groups.begin(), category.groups.end(),
                [&](const CatalogGroupSummary& group) { return std::any_of(group.nodes.begin(), group.nodes.end(), visible); });
            if (!contains_visible) continue;
            total_height += border;
            Row& entry = row(RowKind::Category, 40, wide(category.name), category.category_id,
                             accent(category.accent_r, category.accent_g, category.accent_b));
            if (const CategoryInfo* info = catalog->find_category(category.category_id)) entry.icon = find_stock_icon(info->icon);
            begin_section(entry);
            for (const auto& group : category.groups) {
                if (!std::any_of(group.nodes.begin(), group.nodes.end(), visible)) continue;
                row(RowKind::Group, 24, uppercase(group.name), group.group_id, theme.subheading);
                const float top = total_height;
                const size_t first = rows.size();
                add_space(kNodeTileMargin);
                for (const auto& node : group.nodes) if (visible(node)) append_node(node, false);
                reserve_node_list(top, first);
            }
            end_section();
        }
        if (categories.empty()) {
            row(RowKind::Empty, 50, L"Waiting for the node catalog...", "waiting", theme.fg_300);
        }
        total_height += border;
        add_space(16);
        const int hint_height = dependency_hint_height();
        rows.push_back({RowKind::DependencyHint, static_cast<int>(std::lround(total_height)), hint_height,
            strings.missing_nodes, "missing-nodes", theme.fg_000});
        total_height += static_cast<float>(hint_height);
        add_space(16);
        intrinsic_content_height = static_cast<int>(std::lround(total_height));
        update_sidebar_sections();
        if (!sidebar_disclosure_animating(now)) sidebar_disclosure_tick.stop();
        row_focus = focused ? find_accessible_row(*focused) : -1;
        row_tab_anchor = tab_anchor ? find_accessible_row(*tab_anchor) : -1;
        if (row_focus < 0) star_focus = false;
        for (auto& visual : sidebar_row_transitions) visual.row.row_index = resolve_row_target(visual.row);
        std::erase_if(sidebar_row_transitions, [](const SidebarRowTransition& visual) {
            return visual.row.row_index < 0;
        });
        if (query.empty()) clear_focus = false;
        row_selected = selected ? find_accessible_row(*selected) : -1;
        redraw_nodes();
        nodes_accessibility.structure_changed();
    }

    void arrange(const EditorShellLayout& next, float next_scale) {
        if (!header_window || !nodes_window) return;
        const bool scale_changed = scale != next_scale;
        const bool header_changed = scale_changed || !(bounds.header == next.header);
        const bool layout_changed = header_changed || !(bounds.nodes == next.nodes);
        if (scale_changed || bounds.nodes.height() != next.nodes.height()
            || !next.nodes.valid() || overlay_active) wheel_scroll.cancel();
        bounds = next;
        if (layout_changed || overlay_active) {
            dismiss_discovery(false);
        }
        if (header_changed) reset_header_pointer();
        if (scale_changed) {
            if (::GetCapture() == nodes_window) ::ReleaseCapture();
            scroll = static_cast<int>(std::lround(static_cast<float>(scroll) * next_scale / scale));
            scale = next_scale;
            discovery.set_scale(next_scale);
            recreate_fonts();
            rebuild_rows();
        }
        auto move = [this](HWND hwnd, const preview::PaneRect& r) {
            const UINT flags = SWP_NOZORDER | SWP_NOACTIVATE
                | (r.valid() && (!overlay_active || overlay_waiting_for_present) ? SWP_SHOWWINDOW : SWP_HIDEWINDOW);
            ::SetWindowPos(hwnd, nullptr, static_cast<int>(r.x0), static_cast<int>(r.y0),
                           std::max(0, static_cast<int>(r.width())), std::max(0, static_cast<int>(r.height())), flags);
        };
        move(header_window, bounds.header);
        auto selector_window = bounds.nodes;
        if (selector_window.valid()) selector_window.x1 += static_cast<float>(dip(12));
        move(nodes_window, selector_window);
        const int input_padding = dip(kSearchHeight) + css_border(2.0f);
        const int input_height = dip(kBodyFontSize * 1.5f);
        const RECT field = search_field_bounds();
        ::MoveWindow(search, input_padding, (field.top + field.bottom - input_height) / 2,
                     std::max(1, width() - 2 * input_padding), input_height, TRUE);
        update_selector_cursor();
        update_selector_region(true);
        scroll = std::clamp(scroll, 0, max_scroll());
        if (::GetFocus() == header_window && header_focus >= 0 && !header_enabled(header_focus)) {
            header_focus = -1;
            if (!move_header_focus(1, HeaderFocusSource::Layout, false)) header_accessibility.focus_changed({});
        }
        redraw_header();
        redraw_nodes();
        if (header_changed) header_accessibility.structure_changed();
        if (layout_changed) nodes_accessibility.structure_changed();
        if (updates_popover_visible()) place_updates_popover();
    }

    struct HeaderLayout {
        RECT logo{};
        RECT brand_title{};
        RECT version{};
        std::array<RECT, kHeaderButtonCount> buttons{};
        std::array<std::pair<RECT, size_t>, 16> usage_rings{};
        size_t usage_ring_count = 0;
    };

    HeaderLayout compute_header_layout() const noexcept {
        HeaderLayout out{};
        const int w = static_cast<int>(bounds.header.width());
        const int h = static_cast<int>(bounds.header.height());
        if (w <= 0 || h <= 0) return out;

        const int side = dip(40);
        const int pad = std::min(dip(8), std::max(0, (w - side) / 2));
        const int gap = dip(8);
        const int step = side + gap;
        const int top = (h - side) / 2;
        const int flex_gap = dip(16);
        const int content_w = w - 2 * pad;
        const int exec_count = std::min(3, (content_w + gap) / step);
        if (exec_count == 0) return out;
        const int exec_w = exec_count * step - gap;
        const int ring_size = dip(42);
        const int ring_step = ring_size + gap;

        // The stats stack is the first item of the right group, including while
        // it is empty. Every action therefore has one leading stack gap.
        const int action_count = std::min(5, std::max(0, content_w - exec_w - flex_gap) / step);
        const int first_action = kHeaderUpdateButton - action_count;
        const int right_edge = w - pad - action_count * step;
        for (int i = first_action; i < kHeaderUpdateButton; ++i) {
            const int left = right_edge + gap + (i - first_action) * step;
            out.buttons[static_cast<size_t>(i)] = rectangle(left, top, side, side);
        }

        int left_bound = pad;
        const int action_gap = action_count > 0 ? flex_gap : 0;
        const int available_for_brand = right_edge - pad - exec_w - flex_gap - action_gap;
        const int logo_size = dip(36);
        if (available_for_brand >= logo_size) {
            out.logo = rectangle(pad, (h - logo_size) / 2, logo_size, logo_size);
            left_bound = static_cast<int>(out.logo.right);
            // Chakra's lg breakpoint refers to the viewport, including the
            // outer margin on both sides of the header.
            if (w + 2 * dip(8) >= dip(992) && brand_title_advance > 0
                    && gap + brand_title_advance <= pad + available_for_brand - left_bound) {
                out.brand_title = rectangle(left_bound + gap, 0, brand_title_advance, h);
                left_bound = static_cast<int>(out.brand_title.right);
            }
            const int tag_w = brand_version_advance + 2 * pad;
            if (brand_version_advance > 0 && gap + tag_w <= pad + available_for_brand - left_bound) {
                const int tag_h = dip(24);
                out.version = rectangle(left_bound + gap, (h - tag_h) / 2, tag_w, tag_h);
                left_bound = static_cast<int>(out.version.right);
            }
            if (!update_release_title.empty() && gap + side <= pad + available_for_brand - left_bound) {
                out.buttons[kHeaderUpdateButton] = rectangle(left_bound + gap, top, side, side);
                left_bound = static_cast<int>(out.buttons[kHeaderUpdateButton].right);
            }
            left_bound += flex_gap;
        }

        const int ring_space = right_edge - left_bound - exec_w - flex_gap;
        const size_t fitting_rings = static_cast<size_t>(std::max(0, ring_space + gap) / ring_step);
        out.usage_ring_count = std::min({fitting_rings, readings.size(), out.usage_rings.size()});
        const int rings_w = out.usage_ring_count > 0
            ? static_cast<int>(out.usage_ring_count) * ring_step - gap : 0;
        const int right_group_left = right_edge - rings_w;
        for (size_t i = 0; i < out.usage_ring_count; ++i) {
            out.usage_rings[i] = {
                rectangle(right_group_left + static_cast<int>(i) * ring_step,
                          (h - ring_size) / 2, ring_size, ring_size),
                i,
            };
        }
        const int right_bound = right_group_left - (action_count > 0 || rings_w > 0 ? flex_gap : 0);
        const int exec_x = left_bound + (right_bound - left_bound - exec_w) / 2;
        for (int i = 0; i < exec_count; ++i) {
            out.buttons[static_cast<size_t>(i)] = rectangle(exec_x + i * step, top, side, side);
        }
        return out;
    }

    unsigned header_command(int button) const noexcept {
        switch (button) {
            case 0: return commands.run;
            case 1: return commands.pause_resume;
            case 2: return commands.stop;
            case 3: return commands.documentation;
            case 4: return commands.dependencies;
            case 5: return commands.filter_library;
            case 6: return commands.support;
            case 7: return commands.settings;
            case kHeaderUpdateButton: return commands.update;
            default: return 0u;
        }
    }

    int header_hit(POINT pt) const {
        const auto layout = compute_header_layout();
        for (int i = 0; i < kHeaderButtonCount; ++i) {
            const RECT& r = layout.buttons[static_cast<size_t>(i)];
            if (!::IsRectEmpty(&r) && header_enabled(i) && ::PtInRect(&r, pt)) return i;
        }
        return -1;
    }

    // Run, Pause and Stop keep their tooltips while greyed out, as stock Chakra Tooltips do around a disabled
    // IconButton.
    bool header_has_tooltip(int button) const noexcept {
        return button < 3 ? header_exists(button) : header_enabled(button);
    }

    int header_tip_target(POINT pt) const {
        const auto layout = compute_header_layout();
        for (int i = 0; i < kHeaderButtonCount; ++i) {
            const RECT& r = layout.buttons[static_cast<size_t>(i)];
            if (!::IsRectEmpty(&r) && header_has_tooltip(i) && ::PtInRect(&r, pt)) return i;
        }
        for (size_t i = 0; i < layout.usage_ring_count; ++i) {
            if (::PtInRect(&layout.usage_rings[i].first, pt)) {
                return 100 + static_cast<int>(layout.usage_rings[i].second);
            }
        }
        return -1;
    }

    static std::wstring format_usage_percent(double percent) {
        const double clamped = std::isfinite(percent) ? std::clamp(percent, 0.0, 100.0) : 0.0;
        const int tenths = static_cast<int>(std::lround(clamped * 10.0));
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "%d.%d%%", tenths / 10, tenths % 10);
        return wide(buf);
    }

    bool resolve_header_tooltip(int key, RECT& out_anchor_screen, std::wstring& out_text) const {
        out_anchor_screen = {};
        out_text.clear();
        if (key < 0 || !header_window || !owner || overlay_active || discovery.menu_visible()
            || !::IsWindowVisible(owner) || ::IsIconic(owner)
            || !::IsWindowVisible(header_window) || !::IsWindowEnabled(header_window)) {
            return false;
        }
        const auto layout = compute_header_layout();
        RECT anchor{};
        if (key < kHeaderButtonCount) {
            if (!header_has_tooltip(key)) return false;
            anchor = layout.buttons[static_cast<size_t>(key)];
            switch (key) {
                case 0: out_text = header.paused ? strings.resume_tip : strings.run_tip; break;
                case 1: out_text = strings.pause_tip; break;
                case 2: out_text = strings.stop_tip; break;
                case 3: out_text = strings.node_documentation; break;
                case 4: out_text = strings.manage_dependencies; break;
                case 5: out_text = strings.filter_library; break;
                case 6: out_text = strings.support_kofi_tooltip; break;
                case 7: out_text = strings.settings; break;
                case kHeaderUpdateButton: out_text = update_available_tip(); break;
                default: break;
            }
        } else if (key >= 100) {
            const size_t idx = static_cast<size_t>(key - 100);
            for (size_t i = 0; i < layout.usage_ring_count; ++i) {
                const auto& [r, r_idx] = layout.usage_rings[i];
                if (r_idx == idx && idx < readings.size()) {
                    anchor = r;
                    out_text = format_usage_percent(readings[idx].percent);
                    break;
                }
            }
        }
        if (out_text.empty() || ::IsRectEmpty(&anchor)) return false;
        ::MapWindowPoints(header_window, nullptr, reinterpret_cast<LPPOINT>(&anchor), 2);
        out_anchor_screen = anchor;
        return true;
    }

    void show_header_tooltip(int key, HeaderTipSource source) {
        RECT anchor{};
        std::wstring text;
        if (!resolve_header_tooltip(key, anchor, text)) {
            hide_header_tooltip();
            return;
        }
        cancel_hover_tip_timer();
        cancel_click_hint_timer();
        header_active_tip_key = key;
        header_tip_source = source;
        discovery.show_header_tooltip(anchor, text);
    }

    void refresh_header_tooltip() {
        if (!header_tooltip_visible()) return;
        show_header_tooltip(header_active_tip_key, header_tip_source);
    }

    void update_header_tip_hover(POINT pt, bool pointer_down) {
        const int key = header_tip_target(pt);
        if (key == header_hover_tip_key) return;
        const int prev = std::exchange(header_hover_tip_key, key);
        if (header_usage_press >= 0 && key != header_usage_press) {
            header_usage_press = -1;
        }
        if (header_tip_source == HeaderTipSource::Hover && header_active_tip_key == prev) {
            hide_header_tooltip();
        }
        if (key >= 0 && header_press < 0 && !pointer_down) {
            show_header_tooltip(key, HeaderTipSource::Hover);
        }
    }

    void reset_header_pointer() {
        header_hover = -1;
        header_press = -1;
        header_usage_press = -1;
        header_hover_tip_key = -1;
        hide_header_tooltip();
        if (::GetCapture() == header_window) ::ReleaseCapture();
    }

    using AxKey = accessibility::Key;
    using AxAction = accessibility::Action;
    using AxCommand = accessibility::Command;
    using AxElement = accessibility::Element;

    bool header_exists(int button) const noexcept {
        if (button < 0 || button >= kHeaderButtonCount) return false;
        const auto layout = compute_header_layout();
        return !::IsRectEmpty(&layout.buttons[static_cast<size_t>(button)]);
    }

    bool header_enabled(int button) const noexcept {
        if (!header_exists(button)) return false;
        if (button < 3) return header.enabled[static_cast<size_t>(button)];
        return header_command(button) != 0u;
    }

    void invoke_header(int button, bool pointer_click = false) {
        if (!header_enabled(button)) return;
        hide_header_tooltip();
        const unsigned command = header_command(button);
        const bool pointer_modal = pointer_click && (command == commands.settings || command == commands.dependencies
            || command == commands.filter_library);
        post_command(command, pointer_modal ? header_window : nullptr);
    }

    bool focus_header(int button, HeaderFocusSource source, bool show_tooltip = true) {
        if (!header_enabled(button) || !::IsWindowVisible(header_window)) return false;
        const bool already_focused = ::GetFocus() == header_window;
        if (source == HeaderFocusSource::Keyboard || source == HeaderFocusSource::Automation) {
            header_focus_visible = true;
        } else if (source == HeaderFocusSource::Pointer && (!already_focused || header_focus != button)) {
            header_focus_visible = false;
        }
        header_focus = button;
        header_tab_anchor = -1;
        if (!already_focused) {
            const bool prev_suppress = suppress_header_focus_tip;
            suppress_header_focus_tip = !show_tooltip;
            ::SetFocus(header_window);
            suppress_header_focus_tip = prev_suppress;
            return ::GetFocus() == header_window;
        }
        redraw_header();
        header_accessibility.focus_changed({HeaderButton, {}, button});
        if (show_tooltip) {
            show_header_tooltip(button, HeaderTipSource::Focus);
        } else if (header_tip_source == HeaderTipSource::Focus) {
            hide_header_tooltip();
        }
        return true;
    }

    bool move_header_focus(int step, HeaderFocusSource source = HeaderFocusSource::Keyboard,
                           bool show_tooltip = true) {
        const int from = header_focus >= 0 ? header_focus : header_tab_anchor;
        const int position = from < 0 ? (step < 0 ? kHeaderButtonCount : -1)
            : static_cast<int>(std::ranges::find(kHeaderTabOrder, from) - kHeaderTabOrder.begin());
        for (int i = position + step; i >= 0 && i < kHeaderButtonCount; i += step) {
            if (focus_header(kHeaderTabOrder[static_cast<size_t>(i)], source, show_tooltip)) return true;
        }
        return false;
    }

    void clear_disabled_header_focus() {
        if (::GetFocus() != header_window || header_focus < 0 || header_enabled(header_focus)) return;
        // Disabling a focused button blurs it, but Tab still starts from its position.
        header_tab_anchor = std::exchange(header_focus, -1);
        header_focus_visible = false;
        header_accessibility.focus_changed({});
    }

    std::optional<AxElement> describe_header(const AxKey& key) const {
        if (overlay_waiting_for_present) return std::nullopt;
        AxElement item{};
        item.offscreen = !::IsWindowVisible(header_window);
        if (key.kind == 0u) {
            item.type = UIA_ToolBarControlTypeId;
            item.name = L"Execution";
            item.automation_id = L"ExecutionToolbar";
            item.status = header.status;
            item.bounds = client_rect(header_window);
            item.focusable = !item.offscreen;
            item.focused = ::GetFocus() == header_window && header_focus < 0;
        } else if (key.kind == HeaderButton && header_exists(key.part)) {
            constexpr std::array<const wchar_t*, kHeaderButtonCount> ids{
                L"Run", L"PauseResume", L"Stop",
                L"NodeDocumentation", L"ManageDependencies", L"FilterLibrary",
                L"SupportChainner", L"Settings", L"UpdateAvailable",
            };
            constexpr std::array<const wchar_t*, kHeaderButtonCount> keys{
                L"F5", L"F6", L"F7", L"", L"", L"", L"", L"", L"",
            };
            const size_t idx = static_cast<size_t>(key.part);
            item.type = UIA_ButtonControlTypeId;
            switch (key.part) {
                case 0: item.name = header.paused ? strings.resume : strings.run; break;
                case 1: item.name = strings.pause; break;
                case 2: item.name = strings.stop; break;
                case 3: item.name = strings.node_documentation; break;
                case 4: item.name = strings.manage_dependencies; break;
                case 5: item.name = strings.filter_library; break;
                case 6: item.name = strings.support_kofi_aria; break;
                case 7: item.name = strings.settings; break;
                case kHeaderUpdateButton: item.name = strings.update_available_aria; break;
                default: break;
            }
            item.automation_id = ids[idx];
            item.accelerator = keys[idx];
            if (key.part == 0 && !header.enabled[0]) {
                item.status = header.status;
            } else if (key.part == 2 && header.stopping) {
                item.help = L"Stopping...";
            } else if (key.part == 4 && dependency_updates > 0u) {
                item.help = updates_available_help;
            } else if (key.part == 6) {
                item.help = strings.support_kofi_tooltip;
            } else if (key.part == kHeaderUpdateButton) {
                item.help = update_available_tip();
            }
            item.bounds = compute_header_layout().buttons[idx];
            item.patterns = accessibility::Invoke;
            item.enabled = header_enabled(key.part);
            item.focusable = item.enabled && !item.offscreen;
            item.focused = ::GetFocus() == header_window && header_focus == key.part;
        } else {
            return std::nullopt;
        }
        return item;
    }

    AxKey row_key(const Row& row, bool star = false) const {
        return {star ? SidebarStar : SidebarRow, row.id,
            static_cast<int>(row.kind) + (row.in_favorites ? 8 : 0)};
    }

    int find_accessible_row(const AxKey& key) const {
        if (key.kind != SidebarRow && key.kind != SidebarStar) return -1;
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            if (row.id == key.id && static_cast<int>(row.kind) + (row.in_favorites ? 8 : 0) == key.part)
                return static_cast<int>(i);
        }
        return -1;
    }

    std::optional<AxKey> focused_sidebar_key(bool require_focus = true) const {
        if (require_focus && ::GetFocus() != nodes_window) return std::nullopt;
        if (clear_focus && !query.empty()) return AxKey{SearchClear};
        if (selector_focus != 0) return AxKey{selector_focus};
        if (row_focus >= 0 && static_cast<size_t>(row_focus) < rows.size()) {
            const auto& row = rows[static_cast<size_t>(row_focus)];
            if (!require_focus || sidebar_row_revealed(row)) return row_key(row, star_focus);
        }
        return AxKey{};
    }

    RECT sidebar_tab_bounds() const noexcept { return {0, 0, width(), dip(kSelectorTabHeight)}; }
    RECT sidebar_panel_bounds() const noexcept { return {0, dip(kSelectorTabHeight), width(), list_bottom()}; }

    RECT accessible_row_bounds(const Row& row) const noexcept {
        const int y = list_top() + sidebar_row_top(row) - scroll;
        return row.kind == RowKind::Node ? node_card(row) : RECT{dip(16), y, list_right() - dip(16), y + row.height};
    }

    bool can_expand_row(const Row& row) const noexcept {
        return row.kind == RowKind::Favorites || row.kind == RowKind::Category;
    }

    bool row_expanded(const Row& row) const {
        return row.kind == RowKind::Favorites ? !favorites_collapsed
            : !collapsed_categories.contains(row.id);
    }

    void retarget_section(const Row& row, bool expanded, FocusClock::time_point now, bool animate) {
        auto& section = sections[static_cast<size_t>(row.section)];
        if (section.expanded == expanded) return;
        section.retarget(expanded, now, animate);
        nodes_accessibility.expand_collapse_changed(row_key(row), expanded);
    }

    bool sidebar_disclosure_animating(FocusClock::time_point now) const noexcept {
        return std::ranges::any_of(sections, [now](const SidebarSection& section) {
            return (section.moving && (section.expanded || section.height_fraction > 0.0f))
                || section.chevron.running(now);
        });
    }

    void finish_sidebar_disclosure() noexcept {
        sidebar_disclosure_tick.stop();
        for (auto& section : sections) section.finish();
    }

    void refresh_sidebar_disclosure() {
        const bool had_row_focus = ::GetFocus() == nodes_window && is_focusable_row(row_focus);
        const bool had_selection = is_focusable_row(row_selected);
        if (update_sidebar_sections()) {
            if (!drag && thumb_grab < 0) {
                POINT cursor{};
                const int hover = selector_hover && ::GetCursorPos(&cursor) && ::ScreenToClient(nodes_window, &cursor)
                    && selector_control_at(cursor) == 0 ? row_hit(cursor) : -1;
                if (row_hover != hover) update_node_hover_tip(hover);
                row_hover = hover;
                favorite_hover = row_hover >= 0 && favorite_at(rows[static_cast<size_t>(row_hover)], cursor);
            }
            nodes_accessibility.structure_changed();
            if (had_row_focus && !is_focusable_row(row_focus)) {
                // Keep the Tab position after blur without refocusing the row on a UIA Expand.
                row_tab_anchor = std::exchange(row_focus, -1);
                star_focus = false;
                nodes_accessibility.focus_changed({});
            }
            if (had_selection && !is_focusable_row(row_selected)) nodes_accessibility.selection_changed({});
        }
        const RECT list{0, list_top(), width(), list_bottom()};
        if (nodes_window) ::InvalidateRect(nodes_window, &list, FALSE);
    }

    void apply_sidebar_disclosure(FocusClock::time_point now) {
        wheel_scroll.cancel();
        dismiss_discovery(false);
        suppressed_hover_row.reset();
        if (sidebar_disclosure_animating(now) && !sidebar_disclosure_tick.active()
            && !sidebar_disclosure_tick.start(nodes_window, kSidebarDisclosureTimer)) {
            finish_sidebar_disclosure();
        }
        refresh_sidebar_disclosure();
        nodes_accessibility.structure_changed();
    }

    void on_sidebar_disclosure_tick() {
        if (!sidebar_disclosure_tick.consume()) return;
        if (!sidebar_focus_visuals_enabled() || !editor_modal_motion::enabled()) {
            finish_sidebar_disclosure();
        } else {
            const auto now = FocusClock::now();
            for (auto& section : sections) section.advance(now);
            if (!sidebar_disclosure_animating(now)) sidebar_disclosure_tick.stop();
            else if (!sidebar_disclosure_tick.request()) finish_sidebar_disclosure();
        }
        refresh_sidebar_disclosure();
    }

    void set_row_expanded(const Row& row, bool expanded) {
        if (!can_expand_row(row) || row_expanded(row) == expanded) return;
        if (row.kind == RowKind::Favorites) favorites_collapsed = !expanded;
        else if (expanded) collapsed_categories.erase(row.id);
        else collapsed_categories.insert(row.id);
        const auto now = FocusClock::now();
        retarget_section(row, expanded, now, sidebar_focus_visuals_enabled() && editor_modal_motion::enabled());
        apply_sidebar_disclosure(now);
    }

    bool categories_collapsed() const {
        return favorites_collapsed
            && std::all_of(categories.begin(), categories.end(), [&](const CatalogCategorySummary& category) {
                return collapsed_categories.contains(category.category_id);
            });
    }

    void toggle_categories() {
        const bool expand = categories_collapsed();
        favorites_collapsed = !expand;
        collapsed_categories.clear();
        if (!expand) {
            for (const auto& category : categories) collapsed_categories.insert(category.category_id);
        }
        const auto now = FocusClock::now();
        const bool animate = sidebar_focus_visuals_enabled() && editor_modal_motion::enabled();
        for (const auto& section : sections)
            retarget_section(rows[static_cast<size_t>(section.heading)], expand, now, animate);
        apply_sidebar_disclosure(now);
    }

    void scroll_to_row(const Row& row) {
        wheel_scroll.cancel();
        const int top = sidebar_row_top(row);
        const int bottom = sidebar_row_bottom(row);
        if (top >= bottom) return;
        if (top < scroll) apply_scroll(top);
        else if (bottom > scroll + list_bottom() - list_top())
            apply_scroll(bottom - list_bottom() + list_top());
    }

    void select_row(int index) {
        if (row_selected == index) return;
        row_selected = index;
        redraw_nodes();
        if (index >= 0) nodes_accessibility.selection_changed(row_key(rows[static_cast<size_t>(index)]));
        else nodes_accessibility.structure_changed();
    }

    bool is_focusable_row(int index) const noexcept {
        if (index < 0 || static_cast<size_t>(index) >= rows.size()) return false;
        const auto& row = rows[static_cast<size_t>(index)];
        return sidebar_row_revealed(row)
            && (row.kind == RowKind::Node || can_expand_row(row) || row.kind == RowKind::DependencyHint);
    }

    int find_focusable_row(int start, int direction) const noexcept {
        const int count = static_cast<int>(rows.size());
        if (count == 0 || direction == 0) return -1;
        for (int i = start; i >= 0 && i < count;) {
            if (is_focusable_row(i)) return i;
            const auto& row = rows[static_cast<size_t>(i)];
            const auto* body = sidebar_body(row);
            if (body && body->visible_height == 0) i = direction < 0 ? body->heading : body->end;
            else i += direction;
        }
        return -1;
    }

    bool focus_row(int index, bool star = false, bool keyboard = true) {
        if (!is_focusable_row(index) || !::IsWindowVisible(nodes_window)) return false;
        const auto& row = rows[static_cast<size_t>(index)];
        const bool next_star = !selector_compact && star && row.kind == RowKind::Node;
        if (keyboard || ::GetFocus() != nodes_window || row_focus != index || star_focus != next_star) {
            sidebar_focus_visible = keyboard;
        }
        hide_selector_tooltips();
        clear_focus = false;
        selector_focus = 0;
        star_focus = next_star;
        row_focus = index;
        row_tab_anchor = -1;
        scroll_to_row(row);
        ::SetFocus(nodes_window);
        update_selector_region();
        if (row.kind == RowKind::Node && !star_focus) select_row(index);
        redraw_nodes();
        nodes_accessibility.focus_changed(row_key(row, star_focus));
        return true;
    }

    void restore_focus_to_origin(const std::optional<RowTarget>& origin) {
        if (!nodes_window || !::IsWindowVisible(nodes_window) || overlay_active) return;
        if (origin) {
            const int exact = resolve_row_target(*origin);
            if (exact >= 0 && focus_row(exact)) return;
            if (!rows.empty()) {
                const int clamped = std::clamp(origin->row_index, 0, static_cast<int>(rows.size()) - 1);
                int fallback = find_focusable_row(clamped, 1);
                if (fallback < 0) fallback = find_focusable_row(clamped, -1);
                if (fallback >= 0 && focus_row(fallback)) return;
            }
        }
        ::SetFocus(nodes_window);
    }

    void on_discovery_menu_action(std::string_view schema_id, SelectorDiscovery::MenuAction action) {
        const auto origin = std::exchange(menu_origin_target, std::nullopt);
        const std::string id(schema_id);
        if (action == SelectorDiscovery::MenuAction::ToggleFavorite) {
            toggle_favorite(id);
            restore_focus_to_origin(origin);
        } else {
            if (open_documentation) open_documentation(id);
            else post_command(commands.documentation);
        }
    }

    void on_discovery_menu_dismissed(bool restore_focus) {
        const auto origin = std::exchange(menu_origin_target, std::nullopt);
        if (restore_focus) restore_focus_to_origin(origin);
    }

    void invoke_focused_row(bool from_space = false) {
        if (clear_focus || selector_focus != 0) {
            invoke_selector_control(clear_focus ? static_cast<uint32_t>(SearchClear) : selector_focus);
            return;
        }
        if (!is_focusable_row(row_focus)) return;
        const auto& row = rows[static_cast<size_t>(row_focus)];
        if (can_expand_row(row)) set_row_expanded(row, !row_expanded(row));
        else if (row.kind == RowKind::DependencyHint) post_command(commands.dependencies);
        else if (row.kind == RowKind::Node && star_focus) {
            const auto id = row.id;
            toggle_favorite(id);
        } else if (!from_space && row.kind == RowKind::Node && add_node) {
            hide_selector_tooltips();
            const auto id = row.id;
            add_node(id, std::nullopt);
        }
    }

    std::optional<AxElement> describe_sidebar(const AxKey& key) const {
        if (overlay_waiting_for_present) return std::nullopt;
        AxElement item{};
        item.offscreen = !::IsWindowVisible(nodes_window);
        item.enabled = ::IsWindowEnabled(nodes_window) != FALSE;
        item.focused = focused_sidebar_key() == key;
        if (key.kind == 0u) {
            item.type = UIA_ListControlTypeId;
            item.name = strings.nodes;
            item.automation_id = L"NodesSidebar";
            item.bounds = client_rect(nodes_window);
            item.focusable = !item.offscreen;
            item.patterns = accessibility::Selection;
            if (max_scroll() > 0) {
                item.patterns |= accessibility::Scroll;
                item.scroll_percent = 100.0 * scroll / max_scroll();
                item.scroll_view_size = 100.0 * (list_bottom() - list_top()) / content_height;
            }
            return item;
        }
        if (key.kind == SidebarTabs || key.kind == SidebarTab) {
            if (selector_compact) return std::nullopt;
            item.type = key.kind == SidebarTab ? UIA_TabItemControlTypeId : UIA_TabControlTypeId;
            item.name = strings.nodes;
            item.bounds = sidebar_tab_bounds();
            item.automation_id = key.kind == SidebarTab ? L"NodesTab" : L"NodeSelectorTabs";
            if (key.kind == SidebarTab) {
                item.parent = {SidebarTabs};
                item.selected = true;
                item.focusable = true;
                item.patterns = accessibility::SelectionItem;
            } else {
                item.patterns = accessibility::Selection;
            }
            return item;
        }
        if (key.kind == SidebarPanel) {
            item.type = UIA_PaneControlTypeId;
            item.name = strings.nodes;
            item.bounds = sidebar_panel_bounds();
            item.automation_id = L"NodeSelectorPanel";
            item.focusable = true;
            item.patterns = accessibility::Selection;
            return item;
        }
        if (key.kind == CategoryToggle || key.kind == SelectorToggle) {
            item.type = UIA_ButtonControlTypeId;
            const bool category_control = key.kind == CategoryToggle;
            item.name = category_control ? strings.collapse_expand_categories
                : selector_compact ? L"Expand Nodes" : L"Collapse Nodes";
            item.bounds = category_control ? category_toggle_bounds() : selector_toggle_bounds();
            item.automation_id = category_control ? L"ToggleNodeCategories" : L"ToggleNodesSidebar";
            if (category_control) item.parent = {SidebarPanel};
            item.expanded = category_control ? !categories_collapsed() : !selector_compact;
            item.patterns = accessibility::Invoke | accessibility::ExpandCollapse;
            item.focusable = !item.offscreen;
            return item;
        }
        if (key.kind == SearchClear && !query.empty()) {
            item.type = UIA_ButtonControlTypeId;
            item.name = L"Clear node search";
            item.automation_id = L"ClearNodeSearch";
            item.bounds = search_clear_bounds();
            item.parent = {SidebarPanel};
            item.patterns = accessibility::Invoke;
            item.focusable = !item.offscreen;
            return item;
        }
        const int index = find_accessible_row(key);
        if (index < 0) return std::nullopt;
        const auto& row = rows[static_cast<size_t>(index)];
        if (!sidebar_row_revealed(row)) return std::nullopt;
        RECT rect = accessible_row_bounds(row);
        if (key.kind == SidebarStar) {
            if (selector_compact || row.kind != RowKind::Node) return std::nullopt;
            rect = favorite_button(rect);
        }
        const RECT clip = sidebar_row_clip(row);
        item.offscreen = !::IntersectRect(&item.bounds, &rect, &clip) || item.offscreen;
        item.parent = {SidebarPanel};
        item.name = row.text;
        item.automation_id = wide(row.id);
        if (row.in_favorites) item.automation_id = L"Favorite." + item.automation_id;
        if (row.kind == RowKind::Node) {
            if (const auto* schema = catalog ? catalog->find(row.id) : nullptr) {
                item.name = wide(schema->name);
                item.help = wide(schema->description);
            }
            item.focusable = true;
            item.type = key.kind == SidebarStar ? UIA_ButtonControlTypeId : UIA_ListItemControlTypeId;
            if (key.kind == SidebarStar) {
                item.parent = row_key(row);
                item.toggled = favorite_ids.contains(row.id);
                const std::wstring& action = item.toggled ? strings.remove_from_favorites : strings.add_to_favorites;
                item.name = item.name.empty() ? action : (action + L": " + item.name);
                item.automation_id += L".Favorite";
                item.patterns = accessibility::Toggle;
            } else {
                item.selected = index == row_selected;
                item.patterns = accessibility::SelectionItem;
                if (!can_add_node || can_add_node()) item.patterns |= accessibility::Invoke;
            }
        } else if (can_expand_row(row)) {
            item.type = UIA_ButtonControlTypeId;
            item.patterns = accessibility::Invoke | accessibility::ExpandCollapse;
            item.focusable = true;
            item.expanded = row_expanded(row);
        } else if (row.kind == RowKind::DependencyHint) {
            item.type = UIA_ButtonControlTypeId;
            item.patterns = accessibility::Invoke;
            item.focusable = true;
        } else {
            item.type = UIA_TextControlTypeId;
        }
        return item;
    }

    std::vector<AxKey> sidebar_children(const AxKey& key) const {
        std::vector<AxKey> items;
        if (overlay_waiting_for_present || !::IsWindowVisible(nodes_window)) return items;
        if (key.kind == SidebarRow) {
            const int index = find_accessible_row(key);
            if (!selector_compact && is_focusable_row(index) && rows[static_cast<size_t>(index)].kind == RowKind::Node)
                items.push_back(row_key(rows[static_cast<size_t>(index)], true));
            return items;
        }
        if (key.kind == 0u) {
            if (!selector_compact) items.push_back({SidebarTabs});
            items.push_back({SidebarPanel});
            items.push_back({SelectorToggle});
            return items;
        }
        if (key.kind == SidebarTabs) {
            if (!selector_compact) items.push_back({SidebarTab});
            return items;
        }
        if (key.kind != SidebarPanel) return items;
        if (!query.empty()) items.push_back({SearchClear});
        items.push_back({CategoryToggle});
        for (int i = first_sidebar_row(scroll); i < static_cast<int>(rows.size());) {
            const auto& row = rows[static_cast<size_t>(i)];
            if (const auto* body = sidebar_body(row); body && !sidebar_row_revealed(row)) {
                i = body->end;
                continue;
            }
            if (list_top() + sidebar_row_top(row) - scroll >= list_bottom()) break;
            items.push_back(row_key(row));
            ++i;
        }
        return items;
    }

    void act_sidebar(const AxKey& key, const AxAction& action) {
        if (key.kind == 0u) {
            if (action.command == AxCommand::Focus) ::SetFocus(nodes_window);
            else if (action.command == AxCommand::ScrollTo)
                set_scroll(static_cast<int>(std::lround(action.amount * max_scroll() / 100.0)));
            else if (action.command == AxCommand::ScrollBy)
                set_scroll(scroll + static_cast<int>(action.amount) * (std::abs(action.amount) > 1
                    ? std::max(1, (list_bottom() - list_top()) / 3) : dip(33)));
            return;
        }
        if (key.kind == SidebarTab || key.kind == SidebarPanel || key.kind == SearchClear
            || key.kind == CategoryToggle || key.kind == SelectorToggle) {
            if (action.command == AxCommand::Focus) {
                focus_selector_control(key.kind);
            } else if (action.command == AxCommand::Invoke) {
                invoke_selector_control(key.kind);
            } else if (key.kind == SelectorToggle && action.command == AxCommand::Expand) {
                set_selector_collapsed(false, true);
            } else if (key.kind == SelectorToggle && action.command == AxCommand::Collapse) {
                set_selector_collapsed(true, true);
            } else if (key.kind == CategoryToggle && (action.command == AxCommand::Expand || action.command == AxCommand::Collapse)) {
                if ((action.command == AxCommand::Expand) == categories_collapsed()) toggle_categories();
            }
            return;
        }
        const int index = find_accessible_row(key);
        if (!is_focusable_row(index)) return;
        const auto& row = rows[static_cast<size_t>(index)];
        switch (action.command) {
            case AxCommand::Focus: focus_row(index, key.kind == SidebarStar); break;
            case AxCommand::Select:
            case AxCommand::AddToSelection: select_row(index); scroll_to_row(row); break;
            case AxCommand::RemoveFromSelection: if (row_selected == index) select_row(-1); break;
            case AxCommand::Expand: set_row_expanded(row, true); break;
            case AxCommand::Collapse: set_row_expanded(row, false); break;
            case AxCommand::Toggle: { const auto id = row.id; toggle_favorite(id); break; }
            case AxCommand::Invoke:
                if (row.kind == RowKind::Node && add_node) {
                    const auto id = row.id;
                    add_node(id, std::nullopt);
                } else if (row.kind == RowKind::DependencyHint) {
                    post_command(commands.dependencies);
                } else set_row_expanded(row, !row_expanded(row));
                break;
            default: break;
        }
    }

    void bind_accessibility() {
        accessibility::Callbacks header_callbacks{};
        header_callbacks.describe = [this](const AxKey& key) { return describe_header(key); };
        header_callbacks.children = [this](const AxKey& key) {
            std::vector<AxKey> items;
            if (key.kind != 0u || overlay_waiting_for_present || !::IsWindowVisible(header_window)) return items;
            const auto layout = compute_header_layout();
            for (const int i : kHeaderTabOrder) {
                if (!::IsRectEmpty(&layout.buttons[static_cast<size_t>(i)])) {
                    items.push_back({HeaderButton, {}, i});
                }
            }
            return items;
        };
        header_callbacks.hit = [this](POINT point) -> std::optional<AxKey> {
            const auto layout = compute_header_layout();
            for (int i = 0; i < kHeaderButtonCount; ++i) {
                const RECT& r = layout.buttons[static_cast<size_t>(i)];
                if (!::IsRectEmpty(&r) && ::PtInRect(&r, point)) return AxKey{HeaderButton, {}, i};
            }
            return AxKey{};
        };
        header_callbacks.focus = [this]() -> std::optional<AxKey> {
            if (::GetFocus() != header_window) return std::nullopt;
            return header_focus >= 0 ? AxKey{HeaderButton, {}, header_focus} : AxKey{};
        };
        header_callbacks.act = [this](const AxKey& key, const AxAction& action) {
            if (overlay_waiting_for_present) return;
            if (action.command == AxCommand::Focus) {
                if (key.kind == 0u) {
                    header_focus_visible = true;
                    ::SetFocus(header_window);
                    redraw_header();
                } else {
                    focus_header(key.part, HeaderFocusSource::Automation);
                }
            } else if (key.kind == HeaderButton) invoke_header(key.part);
        };
        header_accessibility.bind(header_window, std::move(header_callbacks));

        accessibility::Callbacks nodes_callbacks{};
        nodes_callbacks.describe = [this](const AxKey& key) { return describe_sidebar(key); };
        nodes_callbacks.children = [this](const AxKey& key) { return sidebar_children(key); };
        nodes_callbacks.hit = [this](POINT point) -> std::optional<AxKey> {
            if (const uint32_t control = selector_control_at(point)) return AxKey{control};
            const RECT tab = sidebar_tab_bounds();
            if (!selector_compact && ::PtInRect(&tab, point)) return AxKey{SidebarTab};
            const RECT clear = search_clear_bounds();
            if (!query.empty() && ::PtInRect(&clear, point)) return AxKey{SearchClear};
            const int index = row_hit(point);
            if (index < 0) return AxKey{SidebarPanel};
            const auto& row = rows[static_cast<size_t>(index)];
            return row_key(row, favorite_at(row, point));
        };
        nodes_callbacks.focus = [this] { return focused_sidebar_key(); };
        nodes_callbacks.selection = [this](const AxKey& key) {
            std::vector<AxKey> items;
            if (key.kind == SidebarTabs && !selector_compact) items.push_back({SidebarTab});
            if ((key.kind == 0u || key.kind == SidebarPanel) && is_focusable_row(row_selected))
                items.push_back(row_key(rows[static_cast<size_t>(row_selected)]));
            return items;
        };
        nodes_callbacks.act = [this](const AxKey& key, const AxAction& action) {
            if (!overlay_waiting_for_present) act_sidebar(key, action);
        };
        nodes_accessibility.bind(nodes_window, std::move(nodes_callbacks));
    }

    void paint_usage(HDC dc, const RECT& bounds, const SystemUsageReading& usage) {
        constexpr double two_pi = 6.283185307179586;
        const int stroke = std::max(1, dip(4));
        const int inset = stroke / 2 + 1;
        const RECT ring{bounds.left + inset, bounds.top + inset, bounds.right - inset, bounds.bottom - inset};
        const int cx = (ring.left + ring.right) / 2;
        const int cy = (ring.top + ring.bottom) / 2;
        const double radius = static_cast<double>(ring.right - ring.left) * 0.5;
        const COLORREF color = usage.percent < 75 ? RGB(72, 187, 120)
            : (usage.percent < 90 ? RGB(236, 201, 75) : RGB(245, 101, 101));
        const HPEN track = ::CreatePen(PS_SOLID, stroke, theme.bg_700);
        const HPEN progress = ::CreatePen(PS_SOLID, stroke, color);
        if (track && progress) {
            const auto old_pen = ::SelectObject(dc, track);
            const auto old_brush = ::SelectObject(dc, ::GetStockObject(HOLLOW_BRUSH));
            ::Ellipse(dc, ring.left, ring.top, ring.right, ring.bottom);
            ::SelectObject(dc, progress);
            if (usage.percent >= 99.95) {
                ::Ellipse(dc, ring.left, ring.top, ring.right, ring.bottom);
            } else if (usage.percent > 0.05) {
                const double angle = two_pi * usage.percent / 100.0;
                const int end_x = cx + static_cast<int>(std::lround(radius * std::sin(angle)));
                const int end_y = cy - static_cast<int>(std::lround(radius * std::cos(angle)));
                if (end_x != cx || end_y != ring.top) {
                    const int direction = ::SetArcDirection(dc, AD_CLOCKWISE);
                    ::Arc(dc, ring.left, ring.top, ring.right, ring.bottom, cx, ring.top, end_x, end_y);
                    ::SetArcDirection(dc, direction);
                }
            }
            ::SelectObject(dc, old_pen);
            ::SelectObject(dc, old_brush);
        }
        if (progress) ::DeleteObject(progress);
        if (track) ::DeleteObject(track);
        label(dc, bounds, wide(usage.label), usage_font, body_text(theme.header_bg), DT_CENTER);
    }

    void paint_header_action(HDC dc, int index, const RECT& r,
                             std::string_view icon_name, std::wstring_view fallback) {
        const bool active = header_press == index || header_hover == index;
        const COLORREF background = active ? theme.selector_node_bg : theme.header_bg;
        rounded(dc, r, dip(6), background, theme.divider);
        const COLORREF color = theme.is_light ? theme.header_icon : composite_icon_color(theme.header_icon, background, 92);
        if (!paint_icon(dc, icon_name, centered_icon(r, dip(16)), color) && !fallback.empty()) {
            label(dc, r, fallback, font, color, DT_CENTER);
        }
    }

    // The Dependency Manager button's "Updates Available" popover (Chakra Popover, placement bottom): it opens 1 s
    // after dependency updates first become known, once per session, closes by itself after 10 s, and closes on
    // a click elsewhere.
    enum class PopoverPart : int { None = -1, Close, Cancel, Open };
    struct UpdatesPopoverLayout {
        int arrow_x = 0;
        int arrow_h = 0;
        RECT box{};
        RECT title{};
        RECT close{};
        RECT body{};
        RECT cancel{};
        RECT open{};
        int header_bottom = 0;
        int footer_top = 0;
    };
    UpdatesPopoverLayout popover;
    PopoverPart popover_hover = PopoverPart::None;
    PopoverPart popover_press = PopoverPart::None;
    accessibility::Window popover_accessibility;

    COLORREF updates_popover_bg() const noexcept { return theme.is_light ? RGB(255, 255, 255) : theme.bg_700; }
    COLORREF updates_popover_border() const noexcept {
        return theme.is_light ? theme.neutral_200 : paint_over(RGB(255, 255, 255), updates_popover_bg(), 0.3f);
    }

    void place_updates_popover() {
        if (!updates_popover) return;
        const RECT anchor_local = compute_header_layout().buttons[4];
        if (::IsRectEmpty(&anchor_local) || !::IsWindowVisible(header_window) || overlay_active) {
            close_updates_popover();
            return;
        }
        RECT anchor = anchor_local;
        ::MapWindowPoints(header_window, nullptr, reinterpret_cast<LPPOINT>(&anchor), 2);
        RECT client{};
        ::GetClientRect(owner, &client);
        ::MapWindowPoints(owner, nullptr, reinterpret_cast<LPPOINT>(&client), 2);
        const HDC dc = ::GetDC(updates_popover);
        if (!dc) {
            close_updates_popover();
            return;
        }
        const int width = dip(320);
        const int pad = dip(12);
        const int border = css_border();
        const std::wstring body = format_updates_available(dependency_updates);
        RECT measured{0, 0, width - 2 * pad - 2 * border, 0};
        const HGDIOBJ old = ::SelectObject(dc, font);
        ::DrawTextW(dc, body.c_str(), static_cast<int>(body.size()), &measured,
                    DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
        ::SelectObject(dc, old);
        const int open_w = text_advance(dc, strings.open_dependency_manager, popover_button_font) + 2 * pad;
        const int cancel_w = text_advance(dc, strings.cancel, popover_button_font) + 2 * pad;
        ::ReleaseDC(updates_popover, dc);

        UpdatesPopoverLayout& p = popover;
        p.arrow_h = dip(6);
        const int header_h = dip(40);
        const int body_h = std::max(dip(24), static_cast<int>(measured.bottom)) + dip(16);
        const int footer_h = dip(48);
        const int height = border + header_h + border + body_h + border + footer_h + border;
        const int center = static_cast<int>(anchor.left + anchor.right) / 2;
        const int left = std::max(static_cast<int>(client.left) + dip(8),
                                  std::min(center - width / 2, static_cast<int>(client.right) - dip(8) - width));
        const int top = static_cast<int>(anchor.bottom) + dip(8) - p.arrow_h;
        p.arrow_x = center - left;
        p.box = {0, p.arrow_h, width, p.arrow_h + height};
        p.header_bottom = p.box.top + border + header_h;
        p.footer_top = p.box.bottom - border - footer_h;
        p.title = {p.box.left + border + pad, p.box.top + border, p.box.right - border - dip(40), p.header_bottom};
        p.close = rectangle(p.box.right - border - dip(8) - dip(24), p.box.top + border + dip(8), dip(24), dip(24));
        p.body = {p.box.left + border + pad, p.header_bottom + border + dip(8),
                  p.box.right - border - pad, p.footer_top - border - dip(8)};
        const int button_top = p.footer_top + dip(8);
        p.open = rectangle(p.box.right - border - pad - open_w, button_top, open_w, dip(32));
        p.cancel = rectangle(static_cast<int>(p.open.left) - dip(8) - cancel_w, button_top, cancel_w, dip(32));

        const HRGN shape = ::CreateRoundRectRgn(p.box.left, p.box.top, p.box.right + 1, p.box.bottom + 1,
                                                dip(12), dip(12));
        const POINT arrow[] = {{p.arrow_x - p.arrow_h - 1, p.box.top + 1}, {p.arrow_x, 0},
                               {p.arrow_x + p.arrow_h + 1, p.box.top + 1}};
        const HRGN tip = ::CreatePolygonRgn(arrow, 3, WINDING);
        if (shape && tip) ::CombineRgn(shape, shape, tip, RGN_OR);
        if (tip) ::DeleteObject(tip);
        if (!shape || !::SetWindowRgn(updates_popover, shape, FALSE)) {
            if (shape) ::DeleteObject(shape);
            close_updates_popover();
            return;
        }
        ::SetWindowPos(updates_popover, HWND_TOP, left, top, width, p.box.bottom,
                       SWP_NOACTIVATE | SWP_SHOWWINDOW);
        ::InvalidateRect(updates_popover, nullptr, FALSE);
        // The owner's frame draws the popover shadow around its body.
        ::InvalidateRect(owner, nullptr, FALSE);
    }

    preview::PaneRect updates_popover_bounds() const {
        if (!updates_popover_visible()) return {};
        RECT box = popover.box;
        ::MapWindowPoints(updates_popover, owner, reinterpret_cast<LPPOINT>(&box), 2);
        return {static_cast<float>(box.left), static_cast<float>(box.top),
                static_cast<float>(box.right), static_cast<float>(box.bottom)};
    }

    void press_updates_popover(PopoverPart part) {
        close_updates_popover();
        if (part == PopoverPart::Open) post_command(commands.dependencies);
    }

    void bind_popover_accessibility() {
        accessibility::Callbacks callbacks{};
        callbacks.describe = [this](const AxKey& key) -> std::optional<AxElement> {
            if (!updates_popover_visible()) return std::nullopt;
            AxElement item{};
            if (key.kind == 0u) {
                // Chakra's PopoverContent is a dialog named by its header and described by its body.
                item.type = UIA_PaneControlTypeId;
                item.name = strings.updates_available_title;
                item.help = format_updates_available(dependency_updates);
                item.automation_id = L"DependencyUpdatesPopover";
                item.bounds = popover.box;
                item.polite_live = true;
                return item;
            }
            if (key.kind != HeaderButton || key.part < 0 || key.part > static_cast<int>(PopoverPart::Open)) {
                return std::nullopt;
            }
            constexpr std::array<const wchar_t*, 3> ids{L"Close", L"Cancel", L"OpenDependencyManager"};
            const std::array<const std::wstring*, 3> names{&strings.close, &strings.cancel,
                                                           &strings.open_dependency_manager};
            const std::array<const RECT*, 3> rects{&popover.close, &popover.cancel, &popover.open};
            const size_t idx = static_cast<size_t>(key.part);
            item.type = UIA_ButtonControlTypeId;
            item.name = *names[idx];
            item.automation_id = std::wstring(L"DependencyUpdatesPopover.") + ids[idx];
            item.bounds = *rects[idx];
            item.parent = AxKey{};
            item.patterns = accessibility::Invoke;
            return item;
        };
        callbacks.children = [this](const AxKey& key) {
            std::vector<AxKey> items;
            if (key.kind != 0u || !updates_popover_visible()) return items;
            for (const PopoverPart part : {PopoverPart::Close, PopoverPart::Cancel, PopoverPart::Open}) {
                items.push_back({HeaderButton, {}, static_cast<int>(part)});
            }
            return items;
        };
        callbacks.hit = [this](POINT point) -> std::optional<AxKey> {
            const PopoverPart part = updates_popover_hit(point);
            if (part == PopoverPart::None) return AxKey{};
            return AxKey{HeaderButton, {}, static_cast<int>(part)};
        };
        callbacks.act = [this](const AxKey& key, const AxAction& action) {
            if (action.command != AxCommand::Invoke || key.kind != HeaderButton || !updates_popover_visible()) return;
            if (key.part < 0 || key.part > static_cast<int>(PopoverPart::Open)) return;
            press_updates_popover(static_cast<PopoverPart>(key.part));
        };
        popover_accessibility.bind(updates_popover, std::move(callbacks));
    }

    void open_updates_popover() {
        updates_popover_shown = true;
        if (dependency_updates == 0u || overlay_active || !header_window) return;
        place_updates_popover();
        if (updates_popover && ::IsWindowVisible(updates_popover)) {
            ::SetTimer(header_window, kUpdatesPopoverCloseTimer, kUpdatesPopoverOpenMs, nullptr);
            popover_accessibility.structure_changed();
            popover_accessibility.live_region_changed({});
        }
    }

    void close_updates_popover() {
        if (header_window) {
            ::KillTimer(header_window, kUpdatesPopoverDelayTimer);
            ::KillTimer(header_window, kUpdatesPopoverCloseTimer);
        }
        popover_hover = PopoverPart::None;
        popover_press = PopoverPart::None;
        if (!updates_popover || !::IsWindowVisible(updates_popover)) return;
        if (::GetCapture() == updates_popover) ::ReleaseCapture();
        ::ShowWindow(updates_popover, SW_HIDE);
        popover_accessibility.structure_changed();
        if (owner) ::InvalidateRect(owner, nullptr, FALSE);
    }

    bool updates_popover_visible() const noexcept { return updates_popover && ::IsWindowVisible(updates_popover); }

    PopoverPart updates_popover_hit(POINT pt) const noexcept {
        if (::PtInRect(&popover.close, pt)) return PopoverPart::Close;
        if (::PtInRect(&popover.cancel, pt)) return PopoverPart::Cancel;
        if (::PtInRect(&popover.open, pt)) return PopoverPart::Open;
        return PopoverPart::None;
    }

    void paint_updates_popover(HDC dc, RECT area) {
        const UpdatesPopoverLayout& p = popover;
        const COLORREF bg = updates_popover_bg();
        const COLORREF line = updates_popover_border();
        const COLORREF ink = body_text(bg);
        fill(dc, area, bg);
        rounded(dc, p.box, dip(6), bg, line);
        const HGDIOBJ brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
        const HGDIOBJ pen = ::SelectObject(dc, ::GetStockObject(DC_PEN));
        ::SetDCBrushColor(dc, bg);
        ::SetDCPenColor(dc, line);
        const POINT arrow[] = {{p.arrow_x - p.arrow_h, p.box.top}, {p.arrow_x, 0}, {p.arrow_x + p.arrow_h, p.box.top}};
        ::Polygon(dc, arrow, 3);
        ::SelectObject(dc, pen);
        ::SelectObject(dc, brush);
        const int border = css_border();
        fill(dc, {p.arrow_x - p.arrow_h + border, p.box.top, p.arrow_x + p.arrow_h, p.box.top + border}, bg);
        fill(dc, {p.box.left + border, p.header_bottom, p.box.right - border, p.header_bottom + border}, line);
        fill(dc, {p.box.left + border, p.footer_top - border, p.box.right - border, p.footer_top}, line);

        label(dc, p.title, strings.updates_available_title, popover_title_font, ink);
        if (popover_hover == PopoverPart::Close || popover_press == PopoverPart::Close) {
            // blackAlpha / whiteAlpha 100 on hover, 200 while pressed
            const float alpha = popover_press == PopoverPart::Close ? 0.08f : 0.06f;
            rounded(dc, p.close, dip(6),
                paint_over(theme.is_light ? RGB(0, 0, 0) : RGB(255, 255, 255), bg, alpha));
        }
        if (!paint_icon(dc, "CloseIcon", centered_icon(p.close, dip(10)), ink)) {
            label(dc, p.close, L"\u2715", small_font, ink, DT_CENTER);
        }
        const std::wstring body = format_updates_available(dependency_updates);
        RECT body_rect = p.body;
        const HGDIOBJ old_font = ::SelectObject(dc, font);
        ::SetTextColor(dc, ink);
        ::SetBkMode(dc, TRANSPARENT);
        ::DrawTextW(dc, body.c_str(), static_cast<int>(body.size()), &body_rect, DT_WORDBREAK | DT_NOPREFIX);
        ::SelectObject(dc, old_font);

        // Chakra's small outline button, then the small solid button in the blue scheme.
        const bool cancel_active = popover_hover == PopoverPart::Cancel || popover_press == PopoverPart::Cancel;
        const COLORREF cancel_bg = !cancel_active ? bg
            : theme.is_light ? (popover_press == PopoverPart::Cancel ? theme.neutral_200 : theme.neutral_100)
            : paint_over(RGB(255, 255, 255), bg, popover_press == PopoverPart::Cancel ? 0.24f : 0.16f);
        rounded(dc, p.cancel, dip(6), cancel_bg, line);
        label(dc, p.cancel, strings.cancel, popover_button_font, ink, DT_CENTER);
        const bool open_pressed = popover_press == PopoverPart::Open;
        const bool open_hovered = popover_hover == PopoverPart::Open;
        const COLORREF open_bg = theme.is_light
            ? (open_pressed ? RGB(44, 82, 130) : open_hovered ? RGB(43, 108, 176) : RGB(49, 130, 206))
            : (open_pressed ? RGB(66, 153, 225) : open_hovered ? RGB(99, 179, 237) : RGB(144, 205, 244));
        rounded(dc, p.open, dip(6), open_bg);
        label(dc, p.open, strings.open_dependency_manager, popover_button_font,
              theme.is_light ? RGB(255, 255, 255) : RGB(26, 32, 44), DT_CENTER);
    }

    static LRESULT CALLBACK updates_popover_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (auto* self = instance_for(hwnd, msg, lp)) return self->handle_updates_popover(hwnd, msg, wp, lp);
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    LRESULT handle_updates_popover(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (const auto handled = popover_accessibility.message(msg, wp, lp)) return *handled;
        switch (msg) {
            case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
            case WM_ERASEBKGND: return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                const HDC target = ::BeginPaint(hwnd, &ps);
                RECT area{};
                ::GetClientRect(hwnd, &area);
                if (target && area.right > 0 && area.bottom > 0) {
                    const HDC dc = popover_buffer.update(target, static_cast<int>(area.right),
                                                         static_cast<int>(area.bottom));
                    paint_updates_popover(dc, area);
                    if (dc != target) {
                        ::BitBlt(target, ps.rcPaint.left, ps.rcPaint.top, ps.rcPaint.right - ps.rcPaint.left,
                                 ps.rcPaint.bottom - ps.rcPaint.top, dc, ps.rcPaint.left, ps.rcPaint.top, SRCCOPY);
                    }
                }
                ::EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_SETCURSOR:
                if (LOWORD(lp) == HTCLIENT) {
                    POINT pt{};
                    if (::GetCursorPos(&pt) && ::ScreenToClient(hwnd, &pt)) {
                        ::SetCursor(::LoadCursorW(nullptr,
                            updates_popover_hit(pt) != PopoverPart::None ? IDC_HAND : IDC_ARROW));
                        return TRUE;
                    }
                }
                break;
            case WM_MOUSEMOVE: {
                track_leave(hwnd);
                const PopoverPart next = updates_popover_hit(mouse(lp));
                if (std::exchange(popover_hover, next) != next) ::InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            case WM_MOUSELEAVE:
                if (std::exchange(popover_hover, PopoverPart::None) != PopoverPart::None) {
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                }
                return 0;
            case WM_LBUTTONDOWN:
            case WM_LBUTTONDBLCLK:
                popover_press = updates_popover_hit(mouse(lp));
                if (popover_press != PopoverPart::None) ::SetCapture(hwnd);
                ::InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            case WM_LBUTTONUP: {
                const PopoverPart pressed = std::exchange(popover_press, PopoverPart::None);
                if (::GetCapture() == hwnd) ::ReleaseCapture();
                ::InvalidateRect(hwnd, nullptr, FALSE);
                if (pressed == PopoverPart::None || updates_popover_hit(mouse(lp)) != pressed) return 0;
                press_updates_popover(pressed);
                return 0;
            }
            case WM_CAPTURECHANGED:
                if (popover_press != PopoverPart::None) {
                    popover_press = PopoverPart::None;
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                }
                return 0;
            case WM_NCDESTROY:
                updates_popover = nullptr;
                break;
            default: break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    // Chakra's ghost IconButton in the green scheme: green.600 / green.200 ink, a green.50 / green.100 hover and
    // press in light mode, green.200 at 12% / 24% in dark mode.
    void paint_update_button(HDC dc, const RECT& r) {
        if (::IsRectEmpty(&r)) return;
        const COLORREF ink = theme.is_light ? RGB(47, 133, 90) : RGB(154, 230, 180);
        if (header_press == kHeaderUpdateButton) {
            rounded(dc, r, dip(6), theme.is_light ? RGB(198, 246, 213) : paint_over(ink, theme.header_bg, 0.24f));
        } else if (header_hover == kHeaderUpdateButton) {
            rounded(dc, r, dip(6), theme.is_light ? RGB(240, 255, 244) : paint_over(ink, theme.header_bg, 0.12f));
        }
        (void)paint_icon(dc, "DownloadIcon", centered_icon(r, dip(16)), ink);
    }

    std::wstring update_available_tip() const {
        std::string text = strings.update_available_fmt;
        constexpr std::string_view kVersionNeedle = "{{version}}";
        for (size_t pos = 0; (pos = text.find(kVersionNeedle, pos)) != std::string::npos;) {
            text.replace(pos, kVersionNeedle.size(), update_release_title);
            pos += update_release_title.size();
        }
        return wide(text);
    }

    void paint_dependency_badge(HDC dc, const RECT& button_rect) {
        if (dependency_updates == 0u || ::IsRectEmpty(&button_rect)) return;
        const std::wstring text = dependency_updates > 99u
            ? L"99+" : std::to_wstring(dependency_updates);
        SIZE sz{};
        const HGDIOBJ old_font = ::SelectObject(dc, badge_font);
        ::GetTextExtentPoint32W(dc, text.c_str(), static_cast<int>(text.size()), &sz);
        ::SelectObject(dc, old_font);
        const int badge_h = dip(16);
        const int badge_w = std::max(badge_h, static_cast<int>(sz.cx) + dip(8));
        const int bx = std::max(0, static_cast<int>(button_rect.left) - dip(4));
        const int by = std::max(dip(2), static_cast<int>(button_rect.top) - dip(4));
        const RECT pill = rectangle(bx, by, badge_w, badge_h);
        const COLORREF fill_color = theme.is_light ? RGB(49, 130, 206) : RGB(66, 153, 225);
        rounded(dc, pill, badge_h / 2, fill_color, theme.header_bg);
        label(dc, pill, text, badge_font, RGB(255, 255, 255), DT_CENTER);
    }

    void paint_header_spinner(HDC dc, const RECT& button_rect, COLORREF color, unsigned step) const {
        constexpr double two_pi = 6.283185307179586;
        const RECT box = centered_icon(button_rect, dip(16));
        const int stroke = std::max(2, dip(2));
        const int inset = stroke / 2;
        const RECT ring{box.left + inset, box.top + inset, box.right - inset, box.bottom - inset};
        if (ring.right <= ring.left || ring.bottom <= ring.top) return;
        const int cx = (ring.left + ring.right) / 2;
        const int cy = (ring.top + ring.bottom) / 2;
        const double angle0 = two_pi * static_cast<double>(step % 12u) / 12.0;
        const double angle1 = angle0 + two_pi * 0.75;
        const int sx = cx + static_cast<int>(std::lround(100.0 * std::sin(angle0)));
        const int sy = cy - static_cast<int>(std::lround(100.0 * std::cos(angle0)));
        const int ex = cx + static_cast<int>(std::lround(100.0 * std::sin(angle1)));
        const int ey = cy - static_cast<int>(std::lround(100.0 * std::cos(angle1)));
        if (const HPEN pen = ::CreatePen(PS_SOLID, stroke, color)) {
            const HGDIOBJ old_pen = ::SelectObject(dc, pen);
            const HGDIOBJ old_brush = ::SelectObject(dc, ::GetStockObject(HOLLOW_BRUSH));
            const int direction = ::SetArcDirection(dc, AD_CLOCKWISE);
            ::Arc(dc, ring.left, ring.top, ring.right, ring.bottom, sx, sy, ex, ey);
            if (direction != 0) ::SetArcDirection(dc, direction);
            ::SelectObject(dc, old_pen);
            ::SelectObject(dc, old_brush);
            ::DeleteObject(pen);
        }
    }

    bool header_focus_animating(FocusClock::time_point now) const noexcept {
        return std::ranges::any_of(header_focus_transitions, [now](const FocusTransition& transition) {
            return transition.running(now);
        });
    }

    void finish_header_focus_animation() noexcept {
        header_focus_tick.stop();
        for (auto& transition : header_focus_transitions) transition.duration_ms = 0.0f;
    }

    void reset_header_focus_animation() noexcept {
        header_focus_tick.stop();
        header_focus_transitions = {};
        header_focus_animation_target = -1;
    }

    void on_header_focus_tick() {
        if (!header_focus_tick.consume()) return;
        if (!::IsWindowVisible(header_window)) {
            reset_header_focus_animation();
            return;
        }
        if (!header_focus_animating(FocusClock::now()) || !editor_modal_motion::enabled()
            || !header_focus_tick.request()) {
            finish_header_focus_animation();
        }
        redraw_header();
    }

    void paint_focus_halo(HDC dc, const RECT& bounds, int radius, float progress, COLORREF background) const {
        if (progress <= 0.0f || ::IsRectEmpty(&bounds)) return;
        const int saved = radius == 0 ? ::SaveDC(dc) : 0;
        if (radius == 0) {
            if (saved == 0) return;
            ::ExcludeClipRect(dc, bounds.left, bounds.top, bounds.right, bounds.bottom);
        }
        const float spread = 3.0f * scale * progress;
        const int whole = static_cast<int>(std::floor(spread));
        const auto draw_spread = [&](int width, float coverage) {
            if (width <= 0 || coverage <= 0.0f) return;
            RECT outline = bounds;
            ::InflateRect(&outline, width, width);
            const auto color = paint_over(RGB(66, 153, 225), background, 0.6f * progress * coverage);
            if (radius > 0) rounded(dc, outline, radius + width, color);
            else fill(dc, outline, color);
        };
        // Blend the fractional outer pixel before painting the fully covered pixels.
        draw_spread(whole + 1, spread - whole);
        draw_spread(whole, 1.0f);
        if (saved != 0) ::RestoreDC(dc, saved);
    }

    void paint_header_focus(HDC dc, const HeaderLayout& layout) {
        const int target = header_focus_visible && ::GetFocus() == header_window && header_enabled(header_focus)
            ? header_focus : -1;
        if (target < 0 && header_focus_animation_target < 0 && !header_focus_tick.active()) return;

        const auto now = FocusClock::now();
        if (target != header_focus_animation_target) {
            const int previous = std::exchange(header_focus_animation_target, target);
            const bool animate = editor_modal_motion::enabled();
            if (previous >= 0) header_focus_transitions[static_cast<size_t>(previous)].retarget(false, now, kFocusHalo, animate);
            if (target >= 0) header_focus_transitions[static_cast<size_t>(target)].retarget(true, now, kFocusHalo, animate);
            if (!animate) finish_header_focus_animation();
        }
        if (!header_focus_tick.active() && header_focus_animating(now)
            && !header_focus_tick.start(header_window, kHeaderFocusTimer)) {
            finish_header_focus_animation();
        }

        for (size_t i = 0; i < layout.buttons.size(); ++i) {
            paint_focus_halo(dc, layout.buttons[i], dip(6), header_focus_transitions[i].value(now, kFocusHalo),
                theme.header_bg);
        }
    }

    void paint_header(HDC dc, RECT area) {
        fill(dc, area, theme.window_bg);
        rounded(dc, area, dip(8), theme.header_bg);
        const auto layout = compute_header_layout();
        paint_header_focus(dc, layout);
        if (!::IsRectEmpty(&layout.logo)) {
            logo_painter.paint_logo(dc, logo, layout.logo);
        }
        if (!::IsRectEmpty(&layout.brand_title)) {
            label(dc, layout.brand_title, kBrandTitle, brand_font, body_text(theme.header_bg));
        }
        if (!::IsRectEmpty(&layout.version)) {
            const COLORREF tag_bg = theme.is_light ? theme.neutral_100 : paint_over(RGB(0, 0, 0), theme.header_bg, 0.16f);
            rounded(dc, layout.version, dip(6), tag_bg);
            label(dc, layout.version, kAppVersionLabel, version_font,
                  theme.is_light ? theme.body_ink : theme.neutral_200, DT_CENTER);
        }
        constexpr COLORREF dark[] = {kRun, kPause, kStop};
        constexpr COLORREF light[] = {RGB(47, 133, 90), RGB(183, 121, 31), RGB(197, 48, 48)};
        constexpr std::string_view icon_names[] = {"IoPlay", "IoPause", "IoStop"};
        constexpr std::wstring_view fallback[] = {L"▶", L"Ⅱ", L"■"};
        const auto& colors = theme.is_light ? light : dark;
        for (size_t i = 0; i < header.enabled.size(); ++i) {
            const RECT& r = layout.buttons[i];
            if (::IsRectEmpty(&r)) continue;
            const int k = static_cast<int>(i);
            const COLORREF color = header.enabled[i] ? colors[i] : composite_icon_color(colors[i], theme.header_bg, 40);
            const bool highlighted = header_press == k || header_hover == k;
            rounded(dc, r, dip(6), highlighted ? theme.selector_node_bg : theme.header_bg, color);
            if (i == 2u && header.stopping) {
                paint_header_spinner(dc, r, color, header.stop_spinner_step);
            } else if (!paint_icon(dc, icon_names[i], centered_icon(r, dip(16)), color)) {
                label(dc, r, fallback[i], font, color, DT_CENTER);
            }
        }
        constexpr std::array<std::string_view, 5> action_icons = {
            "BsFillJournalBookmarkFill", "DownloadIcon", "MdFilterAlt", "SiKofi", "SettingsIcon"
        };
        constexpr std::array<std::wstring_view, 5> action_fallbacks = {
            L"", L"", L"", L"", L"⚙"
        };
        for (size_t i = 3; i < static_cast<size_t>(kHeaderUpdateButton); ++i) {
            const RECT& r = layout.buttons[i];
            if (!::IsRectEmpty(&r)) {
                const int k = static_cast<int>(i);
                paint_header_action(dc, k, r, action_icons[i - 3], action_fallbacks[i - 3]);
            }
        }
        paint_update_button(dc, layout.buttons[kHeaderUpdateButton]);
        paint_dependency_badge(dc, layout.buttons[4]);
        for (size_t i = 0; i < layout.usage_ring_count; ++i) {
            const auto& [rect, idx] = layout.usage_rings[i];
            if (idx < readings.size()) paint_usage(dc, rect, readings[idx]);
        }
    }

    RECT scroll_track() const noexcept { return {list_right(), list_top(), width(), list_bottom()}; }
    RECT scroll_thumb() const noexcept {
        const RECT track = scroll_track();
        const int visible = track.bottom - track.top;
        if (visible <= 0 || max_scroll() == 0) return {};
        const int thumb = std::min(visible, std::max(dip(24), static_cast<int>(
            static_cast<double>(visible) * visible / content_height)));
        const int top = track.top + static_cast<int>(static_cast<double>(visible - thumb) * scroll / max_scroll());
        return {track.left, top, track.right, top + thumb};
    }

    template <typename Draw>
    void paint_sidebar_plate(HDC dc, const RECT& plate, int left_edge_width, int right_edge_width, const Draw& draw) {
        if (::IsRectEmpty(&plate)) return;
        draw(dc);

        constexpr int sample_scale = 4;
        RECT clip{};
        const int clip_kind = ::GetClipBox(dc, &clip);
        if (clip_kind == NULLREGION) return;
        if (clip_kind == ERROR) clip = plate;

        const LONG left_end = std::min(plate.right, plate.left + left_edge_width);
        const LONG right_start = std::max(left_end, plate.right - right_edge_width);
        const RECT edges[] = {
            {plate.left, plate.top, left_end, plate.bottom},
            {right_start, plate.top, plate.right, plate.bottom},
        };
        const int destination_state = ::SaveDC(dc);
        if (!destination_state) return;
        if (::SetStretchBltMode(dc, HALFTONE)) {
            ::SetBrushOrgEx(dc, 0, 0, nullptr);
            for (const auto& edge : edges) {
                RECT strip{};
                if (!::IntersectRect(&strip, &edge, &clip)) continue;
                const int width = strip.right - strip.left;
                const int height = strip.bottom - strip.top;
                const int sample_width = width * sample_scale;
                const int sample_height = height * sample_scale;
                const HDC raster = sidebar_plate_buffer.update(dc,
                    std::max(sample_width, sidebar_plate_buffer.width), std::max(sample_height, sidebar_plate_buffer.height));
                if (raster == dc || !sidebar_plate_buffer.previous || sidebar_plate_buffer.previous == HGDI_ERROR)
                    continue;
                fill(raster, {0, 0, sample_width, sample_height}, theme.node_selector_bg);
                const int raster_state = ::SaveDC(raster);
                if (!raster_state) continue;
                const bool scaled = ::SetMapMode(raster, MM_ANISOTROPIC)
                    && ::SetWindowExtEx(raster, 1, 1, nullptr)
                    && ::SetViewportExtEx(raster, sample_scale, sample_scale, nullptr)
                    && ::SetWindowOrgEx(raster, strip.left, strip.top, nullptr);
                if (scaled) {
                    ::IntersectClipRect(raster, strip.left, strip.top, strip.right, strip.bottom);
                    // Sample the plate and its stripe together so shared corners blend as one surface.
                    draw(raster);
                }
                ::RestoreDC(raster, raster_state);
                if (scaled) {
                    ::StretchBlt(dc, strip.left, strip.top, width, height,
                        raster, 0, 0, sample_width, sample_height, SRCCOPY);
                }
            }
        }
        ::RestoreDC(dc, destination_state);
    }

    void draw_node_plate(HDC dc, const RECT& card, const Row& row, float border_progress) const {
        if (::IsRectEmpty(&card)) return;
        const int border = css_border();
        const int radius = dip(kNodeCardRadius);
        const int inside_radius = std::max(1, radius - border);
        const COLORREF background = theme.selector_node_bg;
        fill_sidebar_rounded(dc, card, radius, paint_over(row.color, background, border_progress));
        RECT inside = card;
        ::InflateRect(&inside, -border, -border);
        if (::IsRectEmpty(&inside)) return;
        fill_sidebar_rounded(dc, inside, inside_radius, background);

        // The inner stack starts after the accent stripe and rounds its left corners.
        const int edge = inside.left + dip(kNodeStripeWidth);
        const int saved = ::SaveDC(dc);
        if (saved == 0) return;
        ::IntersectClipRect(dc, inside.left, inside.top,
                            std::min(inside.right, static_cast<LONG>(edge + radius)), inside.bottom);
        fill_sidebar_rounded(dc, inside, inside_radius, row.color);
        if (row.stripe) {
            for (float band = 2.0f; band < kNodeStripeWidth + kNodeCardRadius; band += 4.0f) {
                const int clip = ::SaveDC(dc);
                if (clip == 0) break;
                ::IntersectClipRect(dc, inside.left + dip(band), inside.top,
                                    inside.left + dip(band + 2.0f), inside.bottom);
                fill_sidebar_rounded(dc, inside, inside_radius, background);
                ::RestoreDC(dc, clip);
            }
        }
        fill_sidebar_rounded(dc, {edge, inside.top, card.right + radius, inside.bottom}, radius, background);
        ::RestoreDC(dc, saved);
    }

    void paint_node_plate(HDC dc, const RECT& card, const Row& row, float border_progress) {
        const int radius = dip(kNodeCardRadius);
        paint_sidebar_plate(dc, card, css_border() + dip(kNodeStripeWidth) + radius, radius,
            [&](HDC target) { draw_node_plate(target, card, row, border_progress); });
    }

    bool sidebar_focus_animating(FocusClock::time_point now) const noexcept {
        return sidebar_tab_transition.running(now) || std::ranges::any_of(sidebar_row_transitions,
            [now](const SidebarRowTransition& visual) { return visual.transition.running(now); });
    }

    void finish_sidebar_focus_animation() noexcept {
        sidebar_focus_tick.stop();
        sidebar_tab_transition.duration_ms = 0.0f;
        for (auto& visual : sidebar_row_transitions) visual.transition.duration_ms = 0.0f;
    }

    void reset_sidebar_focus_animation() noexcept {
        sidebar_focus_tick.stop();
        sidebar_tab_transition = {};
        sidebar_row_transitions.clear();
    }

    bool sidebar_focus_visuals_enabled() const noexcept {
        return !overlay_active && ::IsWindowVisible(nodes_window) && ::IsWindowEnabled(nodes_window);
    }

    void on_sidebar_focus_tick() {
        if (!sidebar_focus_tick.consume()) return;
        if (!sidebar_focus_visuals_enabled()) {
            reset_sidebar_focus_animation();
        } else if (!sidebar_focus_animating(FocusClock::now()) || !editor_modal_motion::enabled()
            || !sidebar_focus_tick.request()) {
            finish_sidebar_focus_animation();
        }
        redraw_nodes();
    }

    void update_sidebar_focus_visuals(FocusClock::time_point now) {
        if (!sidebar_focus_visuals_enabled()) {
            reset_sidebar_focus_animation();
            return;
        }
        const bool focused = ::GetFocus() == nodes_window;
        const int focused_row = focused && !clear_focus && selector_focus == 0 && is_focusable_row(row_focus)
            ? row_focus : -1;
        const int pressed_row = drag ? row_focus : -1;
        const auto active = [&](int index, const Row& row) {
            if (row.kind == RowKind::Node) {
                return index == row_hover || (index == focused_row && !star_focus)
                    || (drag && index == pressed_row && drag->source.matches(row));
            }
            return can_expand_row(row) && index == focused_row && sidebar_focus_visible;
        };
        std::optional<bool> animate;
        const auto retarget = [&](FocusTransition& transition, bool target, FocusTiming timing) {
            if (target == transition.target) return;
            if (!animate.has_value()) animate = editor_modal_motion::enabled();
            transition.retarget(target, now, timing, *animate);
        };
        if (selector_compact) sidebar_tab_transition = {};
        else retarget(sidebar_tab_transition, focused && selector_focus == SidebarTab && sidebar_focus_visible, kFocusHalo);

        for (auto& visual : sidebar_row_transitions) {
            const int index = visual.row.row_index;
            retarget(visual.transition, active(index, rows[static_cast<size_t>(index)]), visual.timing());
        }
        for (const int index : {focused_row, row_hover, pressed_row}) {
            if (index < 0 || static_cast<size_t>(index) >= rows.size()) continue;
            const auto& row = rows[static_cast<size_t>(index)];
            if (!active(index, row) || std::ranges::any_of(sidebar_row_transitions,
                [index](const SidebarRowTransition& visual) { return visual.row.row_index == index; })) continue;
            auto& visual = sidebar_row_transitions.emplace_back(
                SidebarRowTransition{{row.id, row.in_favorites, index, row.kind}, {}});
            retarget(visual.transition, true, visual.timing());
        }
        if ((animate.has_value() && !*animate) || (!sidebar_focus_tick.active() && sidebar_focus_animating(now)
            && !sidebar_focus_tick.start(nodes_window, kSidebarFocusTimer))) {
            finish_sidebar_focus_animation();
        }
        std::erase_if(sidebar_row_transitions, [now](const SidebarRowTransition& visual) {
            return !visual.transition.target && !visual.transition.running(now);
        });
    }

    void paint_accordion_focus(HDC dc, FocusClock::time_point now) const {
        const auto is_heading = [this](const SidebarRowTransition& visual) {
            return can_expand_row(rows[static_cast<size_t>(visual.row.row_index)]);
        };
        if (std::ranges::none_of(sidebar_row_transitions, is_heading)) return;
        const int saved = ::SaveDC(dc);
        if (saved == 0) return;
        ::IntersectClipRect(dc, 0, list_top(), list_right(), list_bottom());
        for (const auto& visual : sidebar_row_transitions) {
            if (!is_heading(visual)) continue;
            const auto& row = rows[static_cast<size_t>(visual.row.row_index)];
            const int top = list_top() + sidebar_row_top(row) - scroll;
            const RECT button{0, top, list_right(), top + row.height};
            paint_focus_halo(dc, button, 0, visual.transition.value(now, kFocusHalo), theme.node_selector_bg);
        }
        ::RestoreDC(dc, saved);
    }

    void paint_accordion_chevron(HDC dc, const RECT& icon, COLORREF ink, float open) {
        if (open <= 0.0f || open >= 1.0f) {
            paint_icon(dc, open > 0.0f ? "ChevronUpIcon" : "ChevronDownIcon", icon, ink);
            return;
        }
        // The AccordionIcon path in its 24 x 24 viewBox, relative to the pivot.
        constexpr float path[][2]{{4.59f, -3.41f}, {0.0f, 1.17f}, {-4.59f, -3.41f},
            {-6.0f, -2.0f}, {0.0f, 4.0f}, {6.0f, -2.0f}};
        constexpr float pi = 3.14159265f;
        const float angle = -open * pi;
        const float turn_x = std::cos(angle);
        const float turn_y = std::sin(angle);
        const float center_x = 0.5f * static_cast<float>(icon.left + icon.right);
        const float center_y = 0.5f * static_cast<float>(icon.top + icon.bottom);
        const float size = static_cast<float>(icon.right - icon.left) / 24.0f;
        POINT points[std::size(path)]{};
        for (size_t i = 0; i < std::size(path); ++i) {
            const auto [x, y] = path[i];
            points[i] = {std::lround(center_x + size * (x * turn_x - y * turn_y)),
                std::lround(center_y + size * (x * turn_y + y * turn_x))};
        }
        const auto old_pen = ::SelectObject(dc, ::GetStockObject(NULL_PEN));
        const auto old_brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
        ::SetDCBrushColor(dc, ink);
        ::Polygon(dc, points, static_cast<int>(std::size(points)));
        ::SelectObject(dc, old_brush);
        ::SelectObject(dc, old_pen);
    }

    void paint_node_row(HDC dc, const RECT& card, const Row& row, float border_progress,
                        bool show_star, bool highlight_star) {
        paint_node_plate(dc, card, row, border_progress);
        const int icon_left = card.left + css_border() + dip(kNodeStripeWidth + 8.0f);
        paint_schema_icon(dc, row, rectangle(icon_left, (card.top + card.bottom - dip(16)) / 2,
                          dip(16), dip(16)), theme.selector_icon, theme.selector_icon_opacity);
        if (selector_compact) return;

        const RECT star = favorite_button(card);
        label(dc, {icon_left + dip(24), card.top, star.left, card.bottom},
              row.text, strong_font, body_text(theme.selector_node_bg, 0.92f));
        const bool starred = favorite_ids.contains(row.id);
        if (starred || show_star) {
            const auto color = highlight_star ? kGold : theme.muted_icon;
            paint_icon(dc, starred ? "StarIcon" : "StarOutlineIcon", centered_icon(star, dip(16)), color);
        }
    }

    float node_row_border_progress(int index, FocusClock::time_point now) const noexcept {
        const auto visual = std::ranges::find_if(sidebar_row_transitions,
            [index](const SidebarRowTransition& entry) { return entry.row.row_index == index; });
        return visual == sidebar_row_transitions.end() ? 0.0f : visual->transition.value(now, kNodeTileBorder);
    }

    void paint_sidebar_row(HDC dc, int index, FocusClock::time_point now) {
        const auto& row = rows[static_cast<size_t>(index)];
        const int y = list_top() + sidebar_row_top(row) - scroll;
        const RECT item{dip(16), y, list_right() - dip(16), y + row.height};
        if (row.kind == RowKind::Node) {
            const bool drag_source = drag && drag->started && drag->source.matches(row);
            paint_node_row(dc, node_card(row), row, node_row_border_progress(index, now),
                           drag_source || row_hover == index || (row_focus == index && star_focus),
                           row_hover == index && favorite_hover);
        } else if (row.kind == RowKind::Group) {
            const int mid = (item.top + item.bottom) / 2;
            const int line_bottom = mid + css_border();
            const COLORREF line = paint_over(accordion_divider(), theme.node_selector_bg, 0.60f);
            if (selector_compact || row.text.empty()) {
                fill(dc, {item.left, mid, item.right, line_bottom}, line);
                return;
            }
            const int center = (item.left + item.right) / 2;
            const int half = text_advance(dc, row.text, small_font) / 2 + dip(8);
            if (center - half > item.left) {
                fill(dc, {item.left, mid, center - half, line_bottom}, line);
                fill(dc, {center + half, mid, item.right, line_bottom}, line);
            }
            label(dc, item, row.text, small_font, paint_over(kGroupInk, theme.node_selector_bg, 0.60f), DT_CENTER);
        } else if (row.kind == RowKind::Empty || row.kind == RowKind::DependencyHint) {
            const bool clickable = row.kind == RowKind::DependencyHint;
            const COLORREF background = clickable && row_hover == index
                ? (theme.is_light ? paint_over(theme.neutral_300, theme.neutral_200, 0.50f) : theme.menu_hover_bg)
                : (theme.is_light ? theme.selector_node_bg : theme.bg_700);
            const COLORREF color = body_text(background);
            const int radius = dip(10);
            paint_sidebar_plate(dc, item, radius, radius, [&](HDC target) {
                fill_sidebar_rounded(target, item, radius, background);
            });
            RECT text_bounds{item.left + dip(8), item.top + dip(8), item.right - dip(8), item.bottom - dip(8)};
            if (!selector_compact && clickable) {
                const HGDIOBJ old = ::SelectObject(dc, strong_font);
                ::SetTextColor(dc, color);
                ::SetBkMode(dc, TRANSPARENT);
                ::DrawTextW(dc, const_cast<wchar_t*>(row.text.data()), static_cast<int>(row.text.size()), &text_bounds,
                            DT_CENTER | DT_WORDBREAK | DT_NOPREFIX);
                ::SelectObject(dc, old);
            } else {
                text_bounds.bottom = text_bounds.top + dip(kSmallLineHeight);
                const auto text = selector_compact ? std::wstring_view(L"\u2026") : std::wstring_view(row.text);
                label(dc, text_bounds, text, strong_font, color, DT_CENTER);
            }
        } else {
            fill(dc, {0, item.top - css_border(), list_right(), item.top}, accordion_divider());
            const RECT icon = rectangle(item.left, (item.top + item.bottom - dip(16)) / 2, dip(16), dip(16));
            if (row.kind == RowKind::Category) paint_schema_icon(dc, row, icon, row.color);
            else paint_icon(dc, "StarIcon", icon, row.color);
            const COLORREF ink = body_text(theme.node_selector_bg);
            if (!selector_compact) label(dc, {item.left + dip(24), item.top, item.right - dip(20), item.bottom},
                                        row.text, category_font, ink);
            const auto& chevron = sections[static_cast<size_t>(row.section)].chevron;
            paint_accordion_chevron(dc, centered_icon({item.right - dip(20), item.top, item.right, item.bottom}, dip(20)),
                                     ink, chevron.value(now, kFocusHalo));
        }
        if (!can_expand_row(row) && (row.kind != RowKind::Node || star_focus)
            && ::GetFocus() == nodes_window && !clear_focus && selector_focus == 0 && row_focus == index) {
            RECT focus = accessible_row_bounds(row);
            if (star_focus) focus = favorite_button(focus);
            ::InflateRect(&focus, -dip(2), -dip(2));
            ::DrawFocusRect(dc, &focus);
        }
    }

    void paint_sidebar_disclosure(HDC dc, const SidebarSection& body, int first, int top, FocusClock::time_point now) {
        const RECT clip{0, std::max(list_top(), top), list_right(), std::min(list_bottom(), top + body.visible_height)};
        if (::IsRectEmpty(&clip) || body.opacity <= 0.0f) return;
        const auto paint_rows = [&](HDC target) {
            for (int i = first; i < body.end; ++i) {
                if (list_top() + sidebar_row_top(rows[static_cast<size_t>(i)]) - scroll >= clip.bottom) break;
                paint_sidebar_row(target, i, now);
            }
        };
        if (body.opacity < 1.0f) {
            const int copy_width = static_cast<int>(clip.right - clip.left);
            const int copy_height = static_cast<int>(clip.bottom - clip.top);
            const HDC panel = sidebar_panel_buffer.update(dc, copy_width, list_bottom() - list_top());
            const int saved = panel != dc ? ::SaveDC(panel) : 0;
            if (saved != 0) {
                const bool copied = ::BitBlt(panel, 0, 0, copy_width, copy_height, dc, 0, clip.top, SRCCOPY) != FALSE;
                if (copied) {
                    ::SetViewportOrgEx(panel, 0, -clip.top, nullptr);
                    ::IntersectClipRect(panel, clip.left, clip.top, clip.right, clip.bottom);
                    paint_rows(panel);
                }
                ::RestoreDC(panel, saved);
                const BYTE opacity = static_cast<BYTE>(std::lround(255.0f * body.opacity));
                if (copied && ::AlphaBlend(dc, 0, clip.top, copy_width, copy_height,
                    panel, 0, 0, copy_width, copy_height, {AC_SRC_OVER, 0, opacity, 0})) return;
            }
        }
        const int saved = ::SaveDC(dc);
        if (saved != 0) {
            ::IntersectClipRect(dc, clip.left, clip.top, clip.right, clip.bottom);
            paint_rows(dc);
            ::RestoreDC(dc, saved);
        }
    }

    void paint_nodes(HDC dc, RECT area) {
        const auto now = FocusClock::now();
        update_sidebar_focus_visuals(now);
        fill(dc, area, theme.window_bg);
        area.right = width();
        rounded(dc, area, dip(8), theme.node_selector_bg);
        const RECT tab = sidebar_tab_bounds();
        const RECT tab_body{tab.left, tab.top, tab.right, tab.bottom - css_border(2.0f)};
        if (!selector_compact) label(dc, tab_body, strings.nodes, font, theme.accent, DT_CENTER);
        fill(dc, {tab.left, tab_body.bottom, tab.right, tab.bottom}, selector_compact ? accordion_divider() : theme.accent);
        const RECT search_field = search_field_bounds();
        RECT search_fill = search_field;
        if (::GetFocus() == search) {
            fill(dc, search_field, theme.accent);
            ::InflateRect(&search_fill, -css_border(2.0f), -css_border(2.0f));
        }
        fill(dc, search_fill, search_background());
        const RECT search_leading{search_field.left, search_field.top,
            std::min(search_field.right, static_cast<LONG>(dip(kSearchHeight))), search_field.bottom};
        paint_icon(dc, "SearchIcon", centered_icon(search_leading, dip(16)), theme.fg_300);
        if (!query.empty()) {
            paint_icon(dc, "CloseIcon", centered_icon(search_clear_bounds(), dip(kBodyFontSize * 0.66f)), theme.fg_300);
            if (clear_focus && ::GetFocus() == nodes_window) {
                const RECT focus = search_clear_bounds();
                ::DrawFocusRect(dc, &focus);
            }
        }
        if (!selector_compact) {
            paint_focus_halo(dc, tab, 0, sidebar_tab_transition.value(now, kFocusHalo), search_background());
        }
        const int saved = ::SaveDC(dc);
        ::IntersectClipRect(dc, 0, list_top(), area.right, list_bottom());
        for (int i = first_sidebar_row(scroll); i < static_cast<int>(rows.size());) {
            const auto& row = rows[static_cast<size_t>(i)];
            const auto* body = sidebar_body(row);
            if (body && !sidebar_row_revealed(row)) {
                i = body->end;
                continue;
            }
            if (list_top() + sidebar_row_top(row) - scroll >= list_bottom()) break;
            if (body && (body->visible_height < body->full_height || body->opacity < 1.0f)) {
                const int top = list_top() + body->body_top - body->hidden_before - scroll;
                paint_sidebar_disclosure(dc, *body, i, top, now);
                i = body->end;
            } else {
                paint_sidebar_row(dc, i, now);
                ++i;
            }
        }
        paint_accordion_focus(dc, now);
        ::RestoreDC(dc, saved);
        const RECT thumb = scroll_thumb();
        if (thumb.bottom > thumb.top) rounded(dc, thumb, dip(8), theme.is_light ? theme.neutral_300 : theme.bg_700);
        paint_selector_controls(dc);
    }

    void paint_selector_controls(HDC dc) {
        const bool focused = ::GetFocus() == nodes_window;
        const COLORREF hover_surface = theme.is_light ? theme.neutral_200 : theme.menu_hover_bg;
        if (selector_hover || (focused && selector_focus == CategoryToggle)) {
            const RECT groups = category_toggle_bounds();
            const bool hot = selector_hot == CategoryToggle;
            const COLORREF surface = hot ? hover_surface : theme.bg_700;
            const COLORREF background = selector_hover_color(surface, theme.node_selector_bg, hot);
            rounded(dc, groups, dip(5), background);
            fill(dc, {groups.left, groups.top, groups.right, (groups.top + groups.bottom) / 2}, background);
            // The padded 20×14 Chakra icon maps its nested 16px SVG to 8px,
            // offset by 2px left and 1px up from the category button's center.
            RECT glyph = centered_icon(groups, dip(8));
            ::OffsetRect(&glyph, -dip(2), -dip(1));
            const bool collapsed = categories_collapsed();
            const COLORREF ink = selector_hover_color(body_text(surface), theme.node_selector_bg, hot);
            if (!paint_icon(dc, collapsed ? "BsCaretDownFill" : "BsCaretUpFill", glyph, ink))
                caret(dc, centered_icon(groups, dip(7)), false, collapsed, ink);
            if (focused && selector_focus == CategoryToggle) ::DrawFocusRect(dc, &groups);
        }
        if (show_selector_toggle()) {
            const RECT toggle = selector_toggle_bounds();
            const bool hot = selector_hot == SelectorToggle;
            const COLORREF surface = hot ? hover_surface : theme.bg_700;
            const COLORREF background = selector_hover_color(surface, theme.window_bg, hot);
            rounded(dc, toggle, dip(6), background);
            fill(dc, {toggle.left, toggle.top, (toggle.left + toggle.right) / 2, toggle.bottom}, background);
            const COLORREF ink = selector_hover_color(body_text(surface), theme.window_bg, hot);
            const auto glyph = centered_icon(toggle, dip(8));
            if (!paint_icon(dc, selector_compact ? "BsCaretRightFill" : "BsCaretLeftFill", glyph, ink))
                caret(dc, centered_icon(toggle, dip(7)), true, selector_compact, ink);
            if (selector_toggle_focus_visible()) ::DrawFocusRect(dc, &toggle);
        }
        if (focused && selector_focus == SidebarPanel) {
            const RECT panel = sidebar_panel_bounds();
            ::DrawFocusRect(dc, &panel);
        }
    }

    void paint(HWND hwnd, bool is_header) {
        PAINTSTRUCT ps{};
        const HDC target = ::BeginPaint(hwnd, &ps);
        RECT area{};
        ::GetClientRect(hwnd, &area);
        if (target && area.right > 0 && area.bottom > 0) {
            PaintBuffer& buffer = is_header ? header_buffer : nodes_buffer;
            const HDC dc = buffer.update(target, static_cast<int>(area.right), static_cast<int>(area.bottom));
            if (is_header) paint_header(dc, area);
            else paint_nodes(dc, area);
            if (dc != target) {
                ::BitBlt(target, ps.rcPaint.left, ps.rcPaint.top,
                         ps.rcPaint.right - ps.rcPaint.left, ps.rcPaint.bottom - ps.rcPaint.top,
                         dc, ps.rcPaint.left, ps.rcPaint.top, SRCCOPY);
            }
        }
        ::EndPaint(hwnd, &ps);
    }

    bool paint_viewer_surface(bool is_header, std::vector<ViewerUnderlayBitmap>& surfaces) {
        const auto bounds_px = is_header ? bounds.header : bounds.nodes;
        if (!bounds_px.valid()) return true;
        const int width_px = static_cast<int>(bounds_px.width());
        const int height_px = static_cast<int>(bounds_px.height());
        if (width_px <= 0 || height_px <= 0) return true;
        ViewerUnderlayBitmap bitmap{bounds_px, std::vector<uint8_t>(
            static_cast<size_t>(width_px) * static_cast<size_t>(height_px) * 4u)};
        const HDC dc = ::CreateCompatibleDC(nullptr);
        if (!dc) return false;
        BITMAPINFO dib{};
        dib.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        dib.bmiHeader.biWidth = width_px;
        dib.bmiHeader.biHeight = -height_px;
        dib.bmiHeader.biPlanes = 1;
        dib.bmiHeader.biBitCount = 32;
        dib.bmiHeader.biCompression = BI_RGB;
        void* bits = nullptr;
        const HBITMAP buffer = ::CreateDIBSection(dc, &dib, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (!buffer) {
            ::DeleteDC(dc);
            return false;
        }
        const HGDIOBJ previous = ::SelectObject(dc, buffer);
        if (!previous || previous == HGDI_ERROR) {
            ::DeleteObject(buffer);
            ::DeleteDC(dc);
            return false;
        }
        const RECT area{0, 0, width_px, height_px};
        bool painted = true;
        if (is_header) {
            paint_header(dc, area);
        } else {
            paint_nodes(dc, area);
            if (search && (::GetWindowLongPtrW(search, GWL_STYLE) & WS_VISIBLE)) {
                RECT edit{};
                ::GetClientRect(search, &edit);
                ::MapWindowPoints(search, nodes_window, reinterpret_cast<POINT*>(&edit), 2);
                const int saved = ::SaveDC(dc);
                if (saved) {
                    ::IntersectClipRect(dc, edit.left, edit.top, edit.right, edit.bottom);
                    ::SetViewportOrgEx(dc, edit.left, edit.top, nullptr);
                    ::SendMessageW(search, WM_PRINTCLIENT, reinterpret_cast<WPARAM>(dc), PRF_CLIENT | PRF_ERASEBKGND);
                    ::RestoreDC(dc, saved);
                } else painted = false;
            }
        }
        if (painted && ::GdiFlush()) {
            const auto* bgra = static_cast<const uint8_t*>(bits);
            for (size_t i = 0; i < bitmap.rgba.size(); i += 4u) {
                bitmap.rgba[i] = bgra[i + 2];
                bitmap.rgba[i + 1] = bgra[i + 1];
                bitmap.rgba[i + 2] = bgra[i];
                bitmap.rgba[i + 3] = 255u;
            }
        } else {
            painted = false;
        }
        ::SelectObject(dc, previous);
        ::DeleteObject(buffer);
        ::DeleteDC(dc);
        if (painted) surfaces.push_back(std::move(bitmap));
        return painted;
    }

    static void track_leave(HWND hwnd) {
        TRACKMOUSEEVENT event{sizeof(event), TME_LEAVE, hwnd, 0};
        ::TrackMouseEvent(&event);
    }

    static POINT mouse(LPARAM p) noexcept { return {GET_X_LPARAM(p), GET_Y_LPARAM(p)}; }

    void post_command(unsigned command, HWND source = nullptr) const {
        if (owner && command != 0) ::PostMessageW(owner, WM_COMMAND, command, reinterpret_cast<LPARAM>(source));
    }

    void style_menu(HMENU menu, bool top_level) {
        // Windows draws a popup holding owner-drawn rows in its classic style, whose background is COLOR_MENU
        // whatever the preferred app mode, so every menu, popups included, gets the theme's brush for the area
        // around its rows.
        MENUINFO colors{};
        colors.cbSize = sizeof(colors);
        colors.fMask = MIM_BACKGROUND;
        colors.hbrBack = menu_brush;
        ::SetMenuInfo(menu, &colors);
        const int count = ::GetMenuItemCount(menu);
        for (int i = 0; i < count; ++i) {
            MENUITEMINFOW info{};
            info.cbSize = sizeof(info);
            info.fMask = MIIM_FTYPE | MIIM_SUBMENU | MIIM_DATA;
            const UINT index = static_cast<UINT>(i);
            if (!::GetMenuItemInfoW(menu, index, TRUE, &info)) continue;
            if (info.hSubMenu) style_menu(info.hSubMenu, false);
            if ((info.fType & (MFT_SEPARATOR | MFT_OWNERDRAW)) == MFT_SEPARATOR && !top_level) {
                info.fMask = MIIM_FTYPE | MIIM_DATA;
                info.fType |= MFT_OWNERDRAW;
                info.dwItemData = reinterpret_cast<ULONG_PTR>(&menu_separator);
                ::SetMenuItemInfoW(menu, index, TRUE, &info);
                continue;
            }
            if ((info.fType & (MFT_SEPARATOR | MFT_OWNERDRAW | MFT_BITMAP)) != 0) continue;
            const int length = ::GetMenuStringW(menu, index, nullptr, 0, MF_BYPOSITION);
            if (length <= 0) continue;
            std::wstring text(static_cast<size_t>(length) + 1, L'\0');
            const int copied = ::GetMenuStringW(menu, index, text.data(), length + 1, MF_BYPOSITION);
            if (copied <= 0) continue;
            text.resize(static_cast<size_t>(copied));
            const size_t tab = text.find(L'\t');
            // An item relabelled after a language change keeps its entry.
            MenuText* existing = nullptr;
            for (auto& entry : menu_text) {
                if (info.dwItemData != 0 && reinterpret_cast<ULONG_PTR>(&entry.accessibility) == info.dwItemData)
                    existing = &entry;
            }
            auto& item = existing ? *existing : menu_text.emplace_back();
            item.title = text.substr(0, tab);
            item.shortcut = tab != std::wstring::npos ? text.substr(tab + 1) : std::wstring{};
            item.top_level = top_level;
            item.submenu = info.hSubMenu != nullptr;
            item.accessibility.dwMSAASignature = MSAA_MENU_SIG;
            item.accessibility.cchWText = static_cast<DWORD>(item.title.size());
            item.accessibility.pszWText = item.title.data();
            info.fMask = MIIM_FTYPE | MIIM_DATA;
            info.fType |= MFT_OWNERDRAW;
            info.dwItemData = reinterpret_cast<ULONG_PTR>(&item.accessibility);
            if (!::SetMenuItemInfoW(menu, index, TRUE, &info) && !existing) menu_text.pop_back();
        }
    }

    const MenuText* menu_label(ULONG_PTR data) const noexcept {
        if (data == 0) return nullptr;
        const auto* ptr = reinterpret_cast<const MSAAMENUINFO*>(data);
        for (const auto& item : menu_text) if (&item.accessibility == ptr) return &item;
        return nullptr;
    }

    bool measure_menu_item(MEASUREITEMSTRUCT& item) const {
        if (item.CtlType != ODT_MENU) return false;
        // Row metrics of the old interface's Chromium menus: 28 px items, 17 px separators.
        if (item.itemData == reinterpret_cast<ULONG_PTR>(&menu_separator)) {
            item.itemWidth = 1u;
            item.itemHeight = static_cast<UINT>(menu_px(17));
            return true;
        }
        const auto* data = menu_label(item.itemData);
        if (!data) return false;
        HDC dc = ::GetDC(owner);
        if (!dc) return false;
        RECT name{}, chord{};
        const HGDIOBJ prev = ::SelectObject(dc, menu_font);
        ::DrawTextW(dc, data->title.c_str(), -1, &name, DT_CALCRECT | DT_SINGLELINE);
        ::DrawTextW(dc, data->shortcut.c_str(), -1, &chord, DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX);
        ::SelectObject(dc, prev);
        ::ReleaseDC(owner, dc);
        // USER32 adds horizontal spacing to owner-drawn top-level menu bar items on top of itemWidth.
        // Popup rows: 20 px before the label, 9 px between label and shortcut, 21 px after the shortcut.
        item.itemWidth = static_cast<UINT>(std::max(1L, data->top_level
            ? name.right
            : name.right + chord.right + menu_px(data->shortcut.empty() ? 41 : 50)));
        item.itemHeight = static_cast<UINT>(std::max<LONG>(menu_px(data->top_level ? 25 : 28),
            std::max(name.bottom, chord.bottom) + menu_px(8)));
        return true;
    }

    bool draw_menu_item(const DRAWITEMSTRUCT& item) const {
        if (item.CtlType != ODT_MENU) return false;
        const HDC dc = item.hDC;
        if (item.itemData == reinterpret_cast<ULONG_PTR>(&menu_separator)) {
            // A full-width 1 px line, (94, 94, 94) on the old interface's dark menu.
            fill(dc, item.rcItem, menu_background());
            RECT line = item.rcItem;
            line.top += (line.bottom - line.top - 1) / 2;
            line.bottom = line.top + 1;
            fill(dc, line, menu_high_contrast ? ::GetSysColor(COLOR_GRAYTEXT)
                : paint_over(menu_foreground(false, false), menu_background(), 0.29f));
            return true;
        }
        const auto* data = menu_label(item.itemData);
        if (!data) return false;
        const bool selected = (item.itemState & (ODS_SELECTED | ODS_HOTLIGHT)) != 0;
        // The classic popup behind owner-drawn rows is COLOR_MENU, so every row paints its own background.
        fill(dc, item.rcItem, selected ? menu_selection() : menu_background());
        const COLORREF color = menu_foreground((item.itemState & (ODS_DISABLED | ODS_GRAYED)) != 0, selected);
        RECT text = item.rcItem;
        text.left += menu_px(data->top_level ? 6 : 20);
        if (!data->top_level) text.right -= menu_px(21);
        const UINT flags = DT_VCENTER | DT_SINGLELINE
            | ((item.itemState & ODS_NOACCEL) != 0 ? DT_HIDEPREFIX : 0u);
        const HGDIOBJ old = ::SelectObject(dc, menu_font);
        ::SetBkMode(dc, TRANSPARENT);
        ::SetTextColor(dc, color);
        ::DrawTextW(dc, data->title.c_str(), -1, &text, flags);
        if (!data->top_level && !data->shortcut.empty()) {
            ::DrawTextW(dc, data->shortcut.c_str(), -1, &text, flags | DT_RIGHT | DT_NOPREFIX);
        }
        ::SelectObject(dc, old);
        if (!data->top_level && (item.itemState & ODS_CHECKED) != 0) {
            RECT check = item.rcItem;
            check.right = check.left + menu_px(20);
            label(dc, check, L"✓", menu_font, color, DT_CENTER);
        }
        if (!data->top_level && data->submenu) {
            // A right-pointing triangle in the row's text colour, right-aligned in the 21 px after the shortcut.
            const int height = menu_px(7) | 1;
            const int right = item.rcItem.right - menu_px(8);
            const int top = item.rcItem.top + (item.rcItem.bottom - item.rcItem.top - height) / 2;
            const int left = right - (height + 1) / 2;
            for (int y = 0; y < height; ++y) {
                const int width = std::min(y, height - 1 - y) + 1;
                fill(dc, RECT{left, top + y, left + width, top + y + 1}, color);
            }
            // Windows paints its own arrow, in COLOR_MENUTEXT, on this DC after WM_DRAWITEM returns.
            ::ExcludeClipRect(dc, item.rcItem.left, item.rcItem.top, item.rcItem.right, item.rcItem.bottom);
        }
        return true;
    }

    std::optional<LRESULT> menu_mnemonic(HMENU menu, wchar_t key) const {
        const int count = ::GetMenuItemCount(menu);
        int first = -1;
        int highlighted = -1;
        int next = -1;
        bool several = false;
        for (int i = 0; i < count; ++i) {
            MENUITEMINFOW info{};
            info.cbSize = sizeof(info);
            info.fMask = MIIM_DATA | MIIM_STATE;
            if (!::GetMenuItemInfoW(menu, static_cast<UINT>(i), TRUE, &info)
                || (info.fState & (MFS_DISABLED | MFS_GRAYED)) != 0) continue;
            if ((info.fState & MFS_HILITE) != 0) highlighted = i;
            const auto* data = menu_label(info.dwItemData);
            if (!data) continue;
            size_t marker = data->title.find(L'&');
            while (marker != std::wstring::npos && marker + 1 < data->title.size() && data->title[marker + 1] == L'&') {
                marker = data->title.find(L'&', marker + 2);
            }
            if (marker == std::wstring::npos || marker + 1 >= data->title.size()) continue;
            const wchar_t mnemonic = data->title[marker + 1];
            // Translated labels use ASCII keys; the key's position counts under a layout typing other letters.
            const wchar_t upper = mnemonic >= L'a' && mnemonic <= L'z' ? static_cast<wchar_t>(mnemonic - 32) : mnemonic;
            const bool same_key = ((upper >= L'A' && upper <= L'Z') || (upper >= L'0' && upper <= L'9'))
                && LOBYTE(::VkKeyScanW(key)) == static_cast<BYTE>(upper);
            if (::CompareStringOrdinal(&key, 1, &mnemonic, 1, TRUE) != CSTR_EQUAL && !same_key) continue;
            if (first < 0) first = i;
            else several = true;
            if (highlighted >= 0 && i > highlighted && next < 0) next = i;
        }
        if (first < 0) return std::nullopt;
        return MAKELRESULT(static_cast<WORD>(next >= 0 ? next : first), several ? MNC_SELECT : MNC_EXECUTE);
    }

    LRESULT handle_header(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (const auto handled = header_accessibility.message(msg, wp, lp)) return *handled;
        switch (msg) {
            case WM_TIMER:
                if (wp == kHeaderFocusTimer) {
                    on_header_focus_tick();
                    return 0;
                }
                if (wp == kUpdatesPopoverDelayTimer) {
                    ::KillTimer(hwnd, kUpdatesPopoverDelayTimer);
                    open_updates_popover();
                    return 0;
                }
                if (wp == kUpdatesPopoverCloseTimer) {
                    close_updates_popover();
                    return 0;
                }
                break;
            case kUsageReady: {
                const size_t prev_count = readings.size();
                readings = usage_sampler.snapshot();
                if (prev_count != readings.size()) {
                    // A new ring count moves the rings and the centred Run, Pause and Stop; the buttons on the
                    // right stay put, so a press on one of them (such as the first sample arriving between a
                    // click's press and release) still completes.
                    const auto moved = [](int key) { return key < 3 || key >= 100; };
                    if (moved(header_hover)) header_hover = -1;
                    if (moved(header_press)) {
                        header_press = -1;
                        if (::GetCapture() == header_window) ::ReleaseCapture();
                    }
                    header_usage_press = -1;
                    if (moved(header_hover_tip_key)) header_hover_tip_key = -1;
                    if (::GetFocus() == header_window && header_focus >= 0 && !header_enabled(header_focus)) {
                        header_focus = -1;
                        if (!move_header_focus(1, HeaderFocusSource::Layout, false)) {
                            header_accessibility.focus_changed({});
                        }
                        hide_header_tooltip();
                    } else if (header_tooltip_visible()) {
                        if (header_tip_source == HeaderTipSource::Focus) {
                            refresh_header_tooltip();
                        } else {
                            hide_header_tooltip();
                        }
                    }
                    header_accessibility.structure_changed();
                } else if (header_tooltip_visible() && header_active_tip_key >= 100) {
                    refresh_header_tooltip();
                }
                redraw_header();
                return 0;
            }
            case WM_SHOWWINDOW:
                if (!wp) reset_header_focus_animation();
                [[fallthrough]];
            case WM_ENABLE:
                if (!wp) reset_header_pointer();
                break;
            case WM_CANCELMODE:
                reset_header_pointer();
                break;
            case WM_ERASEBKGND: return 1;
            case WM_PAINT: paint(hwnd, true); return 0;
            case WM_SETCURSOR:
                if (LOWORD(lp) == HTCLIENT) {
                    POINT pt{};
                    if (::GetCursorPos(&pt) && ::ScreenToClient(hwnd, &pt)) {
                        // A greyed Run, Pause or Stop is a disabled button: "not allowed", as in the old interface.
                        const bool enabled = header_hit(pt) >= 0;
                        const int tip = enabled ? -1 : header_tip_target(pt);
                        if (enabled || (tip >= 0 && tip < 3)) {
                            ::SetCursor(::LoadCursorW(nullptr, enabled ? IDC_HAND : IDC_NO));
                            return TRUE;
                        }
                    }
                }
                break;
            case WM_SETFOCUS:
                if (header_tab_anchor < 0 && !header_enabled(header_focus)) {
                    header_focus = -1;
                    for (const int i : kHeaderTabOrder) {
                        if (header_enabled(i)) {
                            header_focus = i;
                            break;
                        }
                    }
                }
                if (header_focus >= 0) {
                    header_accessibility.focus_changed({HeaderButton, {}, header_focus});
                    if (!suppress_header_focus_tip) {
                        show_header_tooltip(header_focus, HeaderTipSource::Focus);
                    }
                } else {
                    header_accessibility.focus_changed({});
                    if (header_tip_source == HeaderTipSource::Focus) hide_header_tooltip();
                }
                redraw_header();
                return 0;
            case WM_KILLFOCUS:
                if (header_tip_source == HeaderTipSource::Focus) hide_header_tooltip();
                redraw_header();
                return 0;
            case WM_NCDESTROY:
                reset_header_focus_animation();
                header_hover = -1;
                header_press = -1;
                header_usage_press = -1;
                header_hover_tip_key = -1;
                hide_header_tooltip();
                header_accessibility.close();
                header_window = nullptr;
                return ::DefWindowProcW(hwnd, msg, wp, lp);
            case WM_MOUSEMOVE: {
                const POINT pt = mouse(lp);
                const int next = header_hit(pt);
                if (header_hover != next) {
                    header_hover = next;
                    redraw_header();
                }
                const bool pointer_down = (wp & (MK_LBUTTON | MK_RBUTTON | MK_MBUTTON)) != 0;
                update_header_tip_hover(pt, pointer_down);
                track_leave(hwnd);
                return 0;
            }
            case WM_MOUSELEAVE: {
                header_hover = -1;
                header_usage_press = -1;
                const int prev_hover = std::exchange(header_hover_tip_key, -1);
                if (header_tip_source == HeaderTipSource::Hover && header_active_tip_key == prev_hover) {
                    hide_header_tooltip();
                }
                redraw_header();
                return 0;
            }
            case WM_LBUTTONDOWN:
            case WM_LBUTTONDBLCLK: {
                const POINT pt = mouse(lp);
                header_press = header_hit(pt);
                if (header_press >= 0) {
                    header_usage_press = -1;
                    header_hover_tip_key = header_press;
                    hide_header_tooltip();
                    focus_header(header_press, HeaderFocusSource::Pointer, /*show_tooltip=*/false);
                    ::SetCapture(hwnd);
                } else {
                    const int tip_hit = header_tip_target(pt);
                    if (tip_hit >= 100) {
                        // Stock SystemStats.tsx Tooltip has closeOnMouseDown=false, closeOnClick=true.
                        header_usage_press = tip_hit;
                        if (header_active_tip_key != tip_hit) hide_header_tooltip();
                    } else {
                        header_usage_press = -1;
                        hide_header_tooltip();
                    }
                }
                redraw_header();
                return 0;
            }
            case WM_LBUTTONUP: {
                const POINT pt = mouse(lp);
                const int previous = std::exchange(header_press, -1);
                const int usage_pressed = std::exchange(header_usage_press, -1);
                if (::GetCapture() == hwnd) ::ReleaseCapture();
                if (previous >= 0) {
                    header_hover = header_hit(pt);
                    header_hover_tip_key = header_tip_target(pt);
                    hide_header_tooltip();
                    redraw_header();
                    if (previous == header_hover) {
                        invoke_header(previous, true);
                    }
                } else {
                    redraw_header();
                    if (usage_pressed >= 100 && header_tip_target(pt) == usage_pressed) {
                        hide_header_tooltip();
                    }
                }
                return 0;
            }
            case WM_CAPTURECHANGED:
                header_press = -1;
                header_usage_press = -1;
                redraw_header();
                return 0;
            default: break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    int row_hit(POINT pt) const {
        if (pt.x < 0 || pt.x >= list_right() || pt.y < list_top() || pt.y >= list_bottom()) return -1;
        const int y = static_cast<int>(pt.y) - list_top() + scroll;
        const int hit = first_sidebar_row(y);
        if (hit >= static_cast<int>(rows.size())) return -1;
        const auto& row = rows[static_cast<size_t>(hit)];
        if (y < sidebar_row_top(row)) return -1;
        if (row.kind == RowKind::Node) {
            const RECT bounds = node_card(row);
            if (!::PtInRect(&bounds, pt)) return -1;
        } else if (row.kind == RowKind::DependencyHint) {
            const RECT bounds = accessible_row_bounds(row);
            if (!::PtInRect(&bounds, pt)) return -1;
        }
        return hit;
    }

    void apply_scroll(int position) {
        const int next = std::clamp(position, 0, max_scroll());
        if (next != scroll) {
            dismiss_discovery(false);
            suppressed_hover_row.reset();
            scroll = next;
            row_hover = -1;
            favorite_hover = false;
            redraw_nodes();
            nodes_accessibility.structure_changed();
        }
    }

    void set_scroll(int position) {
        wheel_scroll.cancel();
        apply_scroll(position);
    }

    bool wheel_at(WPARAM wp, LPARAM lp) {
        if (!nodes_window || overlay_active || !::IsWindowVisible(nodes_window)
            || !::IsWindowEnabled(nodes_window)) return false;
        const HWND capture = ::GetCapture();
        if (capture && capture != nodes_window) return false;
        POINT point = mouse(lp);
        if (!::ScreenToClient(nodes_window, &point) || point.x < 0 || point.x >= width()
            || point.y < list_top() || point.y >= list_bottom()) return false;
        if (!wheel_scrolls_vertical_pane(GET_KEYSTATE_WPARAM(wp))) return true;
        dismiss_discovery(false);
        if (thumb_grab < 0) {
            const int next = wheel_scroll.wheel(nodes_window, kNodesWheelTimer, scroll, max_scroll(),
                list_bottom() - list_top(), GET_WHEEL_DELTA_WPARAM(wp));
            apply_scroll(next);
        }
        return true;
    }

    void navigate_accordion(WPARAM key) {
        const int count = static_cast<int>(rows.size());
        const int direction = key == VK_DOWN || key == VK_HOME ? 1 : -1;
        const auto focus_from = [&](int start) {
            for (int i = start; i >= 0 && i < count; i += direction) {
                if (can_expand_row(rows[static_cast<size_t>(i)])) return focus_row(i);
            }
            return false;
        };
        if ((key == VK_UP || key == VK_DOWN) && focus_from(row_focus + direction)) return;
        focus_from(direction > 0 ? 0 : count - 1);
    }

    void show_selector_drag_image(POINT origin) {
        const int index = resolve_row_target(drag->source);
        if (index < 0) return;
        const auto& row = rows[static_cast<size_t>(index)];
        const RECT source_card = node_card(row);
        SIZE size{source_card.right - source_card.left, source_card.bottom - source_card.top};
        if (size.cx <= 0 || size.cy <= 0) return;

        PaintBuffer raster;
        raster.dc = ::CreateCompatibleDC(nullptr);
        if (!raster.dc) return;
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = size.cx;
        info.bmiHeader.biHeight = -size.cy;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        void* data = nullptr;
        raster.bitmap = ::CreateDIBSection(raster.dc, &info, DIB_RGB_COLORS, &data, nullptr, 0);
        if (!raster.bitmap || !data) return;
        const auto previous = ::SelectObject(raster.dc, raster.bitmap);
        if (!previous || previous == HGDI_ERROR) return;
        raster.previous = previous;

        const RECT card{0, 0, size.cx, size.cy};
        fill(raster.dc, card, theme.node_selector_bg);
        const auto now = FocusClock::now();
        update_sidebar_focus_visuals(now);
        paint_node_row(raster.dc, card, row, node_row_border_progress(index, now), true, false);
        ::GdiFlush();

        // Reproduce the stock snapshot's measured opacity falloff in tile-relative
        // coordinates, with the original mouse press as the bitmap hotspot.
        auto* pixels = static_cast<uint32_t*>(data);
        const float width = static_cast<float>(size.cx);
        const float height = static_cast<float>(size.cy);
        const float radius = std::min(static_cast<float>(dip(kNodeCardRadius)), std::min(width, height) * 0.5f);
        const float hotspot_x = static_cast<float>(drag->image_hotspot.x);
        const float hotspot_y = static_cast<float>(drag->image_hotspot.y);
        for (int y = 0; y < size.cy; ++y) {
            const float fy = static_cast<float>(y) + 0.5f;
            const float fade_y = std::max(0.0f, 1.0f - std::abs(fy - hotspot_y) / (height * 0.68f));
            const float corner_y = std::max(0.0f, radius - std::min(fy, height - fy));
            for (int x = 0; x < size.cx; ++x) {
                const float fx = static_cast<float>(x) + 0.5f;
                const float fade_x = std::max(0.0f, 1.0f - std::abs(fx - hotspot_x) / (width * 0.56f));
                const float corner_x = std::max(0.0f, radius - std::min(fx, width - fx));
                const float coverage = corner_x > 0.0f && corner_y > 0.0f
                    ? std::clamp(radius + 0.5f - std::hypot(corner_x, corner_y), 0.0f, 1.0f) : 1.0f;
                const auto alpha = static_cast<uint32_t>(std::lround(255.0f * 0.76f * fade_x * fade_y * coverage));
                const uint32_t pixel = *pixels;
                const auto premultiply = [pixel, alpha](int shift) {
                    return ((((pixel >> shift) & 0xFFu) * alpha + 127u) / 255u) << shift;
                };
                *pixels++ = (alpha << 24) | premultiply(16) | premultiply(8) | premultiply(0);
            }
        }

        const auto instance = reinterpret_cast<HINSTANCE>(::GetWindowLongPtrW(nodes_window, GWLP_HINSTANCE));
        if (!register_surface(instance, kSelectorDragImageClass, ::DefWindowProcW)) return;
        drag_image = ::CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            kSelectorDragImageClass, L"", WS_POPUP, 0, 0, 0, 0, owner, nullptr, instance, nullptr);
        if (!drag_image) return;
        POINT source{};
        BLENDFUNCTION blend{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
        if (::UpdateLayeredWindow(drag_image, nullptr, &origin, &size, raster.dc, &source, 0, &blend, ULW_ALPHA)) {
            ::ShowWindow(drag_image, SW_SHOWNOACTIVATE);
        } else {
            ::DestroyWindow(std::exchange(drag_image, nullptr));
        }
    }

    void update_selector_drag_feedback(POINT point, bool starting) {
        if (!::ClientToScreen(nodes_window, &point)) return;
        POINT origin{point.x - drag->image_hotspot.x, point.y - drag->image_hotspot.y};
        const POINT last_origin = std::exchange(drag->last_image_position, origin);
        if (starting) {
            show_selector_drag_image(origin);
        } else if (drag_image && (origin.x != last_origin.x || origin.y != last_origin.y)
            && !::UpdateLayeredWindow(drag_image, nullptr, &origin, nullptr, nullptr, nullptr, 0, nullptr, 0)) {
            ::DestroyWindow(std::exchange(drag_image, nullptr));
        }

        const auto drop_bounds = node_drop_bounds ? node_drop_bounds() : bounds.graph_area;
        const bool can_drop = ::ScreenToClient(owner, &point) && drop_bounds.valid()
            && drop_bounds.contains(static_cast<float>(point.x), static_cast<float>(point.y))
            && (!can_add_node || can_add_node());
        ::SetCursor(::LoadCursorW(nullptr, can_drop ? IDC_SIZEALL : IDC_NO));
    }

    void end_selector_drag_feedback() noexcept {
        if (drag_image) ::DestroyWindow(std::exchange(drag_image, nullptr));
        ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
    }

    void cancel_selector_drag() noexcept {
        if (!drag) return;
        if (drag->started) end_selector_drag_feedback();
        drag.reset();
        if (::GetCapture() == nodes_window) ::ReleaseCapture();
        redraw_nodes();
    }

    void click_row(POINT pt, bool double_click) {
        const int hit = row_hit(pt);
        if (hit < 0) return;
        const Row& row = rows[static_cast<size_t>(hit)];
        if (favorite_at(row, pt)) {
            if (!double_click) {
                focus_row(hit, true, /*keyboard=*/false);
                favorite_press = row.id;
                ::SetCapture(nodes_window);
                if (::GetCapture() != nodes_window) favorite_press.reset();
            }
            return;
        }
        if (can_expand_row(row)) {
            focus_row(hit, false, /*keyboard=*/false);
            accordion_press = RowTarget{row.id, row.in_favorites, hit, row.kind};
            ::SetCapture(nodes_window);
            if (::GetCapture() != nodes_window) accordion_press.reset();
        } else if (row.kind == RowKind::DependencyHint && !double_click) {
            post_command(commands.dependencies);
        } else if (row.kind == RowKind::Node) {
            const RECT source_card = node_card(row);
            focus_row(hit, false, /*keyboard=*/false);
            if (double_click) {
                hide_selector_tooltips();
                const std::string id = row.id;
                add_node(id, std::nullopt);
            } else {
                drag = Drag{{row.id, row.in_favorites, hit}, pt,
                    {pt.x - source_card.left, pt.y - source_card.top},
                    (static_cast<double>(pt.x) - dip(16)) / scale,
                    (static_cast<double>(pt.y) - (list_top() + sidebar_row_top(row) - scroll)) / scale};
                ::SetCapture(nodes_window);
                if (::GetCapture() != nodes_window) drag.reset();
            }
        }
    }

    void open_context_menu_for_row(int hit, POINT screen_anchor, bool opened_by_keyboard) {
        if (hit < 0 || static_cast<size_t>(hit) >= rows.size()) return;
        const Row& row = rows[static_cast<size_t>(hit)];
        if (row.kind != RowKind::Node) return;
        hide_selector_tooltips();
        clear_focus = false;
        star_focus = false;
        row_focus = hit;
        row_tab_anchor = -1;
        select_row(hit);
        redraw_nodes();
        menu_origin_target = RowTarget{row.id, row.in_favorites, hit};
        SelectorDiscovery::MenuRequest req{};
        req.schema_id = row.id;
        req.is_favorite = favorite_ids.contains(row.id);
        req.favorite_label = req.is_favorite ? strings.remove_from_favorites : strings.add_to_favorites;
        req.documentation_label = strings.open_documentation;
        req.anchor_screen = screen_anchor;
        req.opened_by_keyboard = opened_by_keyboard;
        if (!discovery.show_context_menu(req)) {
            menu_origin_target.reset();
        }
    }

    void context_menu(POINT pt) {
        const int hit = row_hit(pt);
        if (hit < 0 || rows[static_cast<size_t>(hit)].kind != RowKind::Node) return;
        ::ClientToScreen(nodes_window, &pt);
        open_context_menu_for_row(hit, pt, false);
    }

    bool open_keyboard_context_menu() {
        if (selector_focus != 0 || clear_focus || row_tab_anchor >= 0) return false;
        int idx = -1;
        if (!clear_focus && row_focus >= 0 && static_cast<size_t>(row_focus) < rows.size()
            && rows[static_cast<size_t>(row_focus)].kind == RowKind::Node) {
            idx = row_focus;
        } else if (row_focus < 0 && row_selected >= 0 && static_cast<size_t>(row_selected) < rows.size()
            && rows[static_cast<size_t>(row_selected)].kind == RowKind::Node) {
            idx = row_selected;
        }
        if (idx < 0) return false;
        scroll_to_row(rows[static_cast<size_t>(idx)]);
        const auto anchor = visible_selector_row_screen(idx);
        if (!anchor) return false;
        open_context_menu_for_row(idx, {anchor->left + dip(24), anchor->bottom}, true);
        return true;
    }

    LRESULT handle_nodes(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (const auto handled = nodes_accessibility.message(msg, wp, lp)) return *handled;
        switch (msg) {
            case WM_TIMER:
                if (wp == kSidebarDisclosureTimer) {
                    on_sidebar_disclosure_tick();
                    return 0;
                }
                if (wp == kSidebarFocusTimer) {
                    on_sidebar_focus_tick();
                    return 0;
                }
                if (wp == kNodesWheelTimer) {
                    const int next = wheel_scroll.advance(scroll, max_scroll());
                    if (next != scroll) apply_scroll(next);
                    return 0;
                }
                if (wp == kSelectorWidthTimer) {
                    advance_selector_width();
                    return 0;
                }
                if (wp == kNodeHoverTipTimer) {
                    show_pending_hover_tip();
                    return 0;
                }
                if (wp == kNodeClickHintTimer) {
                    show_pending_click_hint();
                    return 0;
                }
                return 0;
            case WM_SHOWWINDOW:
                if (!wp) {
                    cancel_selector_drag();
                    reset_sidebar_focus_animation();
                    finish_sidebar_disclosure();
                    update_sidebar_sections();
                }
                break;
            case WM_ENABLE:
                if (!wp) {
                    cancel_selector_drag();
                    reset_sidebar_focus_animation();
                    finish_sidebar_disclosure();
                    refresh_sidebar_disclosure();
                }
                redraw_nodes();
                break;
            case WM_ERASEBKGND: return 1;
            case WM_PAINT: paint(hwnd, false); return 0;
            case WM_SETFOCUS:
                if (!clear_focus && selector_focus == 0 && !is_focusable_row(row_focus)) {
                    star_focus = false;
                    row_tab_anchor = -1;
                    if (is_focusable_row(row_selected)) row_focus = row_selected;
                    else row_focus = find_focusable_row(0, 1);
                }
                update_selector_region();
                if (const auto key = focused_sidebar_key()) nodes_accessibility.focus_changed(*key);
                redraw_nodes();
                return 0;
            case WM_KILLFOCUS:
                cancel_selector_drag();
                hide_selector_tooltips();
                update_selector_region();
                redraw_nodes();
                return 0;
            case WM_NCDESTROY:
                cancel_selector_drag();
                reset_sidebar_focus_animation();
                sidebar_disclosure_tick.stop();
                wheel_scroll.cancel();
                ::KillTimer(nodes_window, kSelectorWidthTimer);
                cancel_hover_tip_timer();
                cancel_click_hint_timer();
                nodes_accessibility.close();
                return ::DefWindowProcW(hwnd, msg, wp, lp);
            case WM_CTLCOLOREDIT:
                if (reinterpret_cast<HWND>(lp) == search) {
                    const HDC dc = reinterpret_cast<HDC>(wp);
                    const COLORREF background = search_background();
                    ::SetTextColor(dc, body_text(background));
                    ::SetBkColor(dc, background);
                    ::SetDCBrushColor(dc, background);
                    return reinterpret_cast<LRESULT>(::GetStockObject(DC_BRUSH));
                }
                break;
            case WM_COMMAND:
                if (LOWORD(wp) == kSearchId) {
                    if (HIWORD(wp) == EN_CHANGE) {
                        query = read_query(search);
                        wheel_scroll.cancel();
                        scroll = 0;
                        if (clearing_search || !set_selector_collapsed(false, true)) rebuild_rows();
                        refresh_search();
                        return 0;
                    }
                    if (HIWORD(wp) == EN_SETFOCUS || HIWORD(wp) == EN_KILLFOCUS) refresh_search();
                }
                break;
            case WM_MOUSEWHEEL:
                if (wheel_at(wp, lp)) return 0;
                break;
            case WM_LBUTTONDOWN:
            case WM_LBUTTONDBLCLK: {
                wheel_scroll.cancel();
                dismiss_discovery(false);
                const POINT pt = mouse(lp);
                if (::GetFocus() != hwnd) sidebar_focus_visible = false;
                update_selector_hover(pt);
                if (const uint32_t control = selector_control_at(pt)) {
                    if (control == SelectorToggle) sidebar_focus_visible = false;
                    focus_selector_control(control, /*keyboard=*/false);
                    selector_pressed = control;
                    ::SetCapture(hwnd);
                    return 0;
                }
                ::SetFocus(hwnd);
                const RECT search_field = search_field_bounds();
                if (::PtInRect(&search_field, pt)) {
                    const RECT clear = search_clear_bounds();
                    if (!query.empty() && ::PtInRect(&clear, pt)) clear_search();
                    else {
                        set_selector_collapsed(false, true);
                        focus_search();
                    }
                    return 0;
                }
                const RECT tab = sidebar_tab_bounds();
                if (!selector_compact && ::PtInRect(&tab, pt)) {
                    focus_selector_control(SidebarTab, /*keyboard=*/false);
                    return 0;
                }
                const RECT thumb = scroll_thumb();
                const RECT track = scroll_track();
                if (::PtInRect(&thumb, pt)) {
                    thumb_grab = static_cast<int>(pt.y - thumb.top);
                    ::SetCapture(hwnd);
                } else if (::PtInRect(&track, pt) && max_scroll() > 0) {
                    const int page = std::max(1, height() - list_top());
                    set_scroll(scroll + (pt.y < thumb.top ? -page : page));
                } else {
                    click_row(pt, msg == WM_LBUTTONDBLCLK);
                }
                return 0;
            }
            case WM_SETCURSOR: {
                POINT pt{};
                if (LOWORD(lp) != HTCLIENT || !::GetCursorPos(&pt) || !::ScreenToClient(hwnd, &pt)) break;
                // The old interface's search field is an input across its whole box, its clear cross, the
                // disclosure buttons, the Favorites and category headers and the dependency hint are pointer targets.
                LPCWSTR cursor = nullptr;
                const RECT search_field = search_field_bounds();
                const RECT clear = search_clear_bounds();
                if (selector_control_at(pt) != 0u) cursor = IDC_HAND;
                else if (::PtInRect(&search_field, pt)) {
                    cursor = !query.empty() && ::PtInRect(&clear, pt) ? IDC_HAND : IDC_IBEAM;
                } else if (const int hit = row_hit(pt); hit >= 0) {
                    const RowKind kind = rows[static_cast<size_t>(hit)].kind;
                    if (kind == RowKind::Favorites || kind == RowKind::Category || kind == RowKind::DependencyHint) {
                        cursor = IDC_HAND;
                    }
                }
                if (!cursor) break;
                ::SetCursor(::LoadCursorW(nullptr, cursor));
                return TRUE;
            }
            case WM_MOUSEMOVE: {
                const POINT pt = mouse(lp);
                update_selector_hover(pt);
                if (thumb_grab >= 0) {
                    const RECT track = scroll_track();
                    const RECT thumb = scroll_thumb();
                    const int travel = static_cast<int>((track.bottom - track.top) - (thumb.bottom - thumb.top));
                    if (travel > 0) {
                        const double ratio = static_cast<double>(pt.y - thumb_grab - track.top) / travel;
                        set_scroll(static_cast<int>(std::lround(ratio * max_scroll())));
                    }
                } else if (drag) {
                    const bool starting = !drag->started
                        && (std::abs(pt.x - drag->press.x) >= kSelectorDragThresholdPx
                            || std::abs(pt.y - drag->press.y) >= kSelectorDragThresholdPx);
                    if (starting) {
                        drag->started = true;
                        dismiss_discovery(false);
                        redraw_nodes();
                    }
                    if (drag && drag->started) update_selector_drag_feedback(pt, starting);
                } else {
                    const int next = selector_hot == 0 ? row_hit(pt) : -1;
                    const bool star = next >= 0 && favorite_at(rows[static_cast<size_t>(next)], pt);
                    if (next != row_hover || star != favorite_hover) {
                        row_hover = next;
                        favorite_hover = star;
                        redraw_nodes();
                    }
                    update_node_hover_tip(next);
                    track_leave(hwnd);
                }
                return 0;
            }
            case WM_MOUSELEAVE:
                if (drag) return 0;
                update_selector_cursor();
                row_hover = -1;
                favorite_hover = false;
                suppressed_hover_row.reset();
                cancel_hover_tip_timer();
                if (discovery.active_tooltip_kind() == SelectorDiscovery::TooltipKind::HoverDescription) {
                    discovery.hide_tooltip();
                }
                redraw_nodes();
                return 0;
            case WM_LBUTTONUP: {
                const uint32_t pressed = std::exchange(selector_pressed, 0u);
                std::optional<Drag> completed = std::exchange(drag, std::nullopt);
                const auto starred = std::exchange(favorite_press, std::nullopt);
                const auto accordion = std::exchange(accordion_press, std::nullopt);
                thumb_grab = -1;
                if (completed && completed->started) end_selector_drag_feedback();
                if (::GetCapture() == hwnd) ::ReleaseCapture();
                if (completed) redraw_nodes();
                POINT pt = mouse(lp);
                if (pressed != 0) {
                    if (pressed == selector_control_at(pt)) invoke_selector_control(pressed);
                } else if (accordion) {
                    const int hit = selector_control_at(pt) == 0 ? row_hit(pt) : -1;
                    if (hit >= 0) {
                        const auto& row = rows[static_cast<size_t>(hit)];
                        if (accordion->matches(row)) set_row_expanded(row, !row_expanded(row));
                    }
                } else if (starred) {
                    const int hit = row_hit(pt);
                    if (hit >= 0) {
                        const auto& row = rows[static_cast<size_t>(hit)];
                        if (row.id == *starred && favorite_at(row, pt)) toggle_favorite(*starred);
                    }
                } else if (completed && completed->started) {
                    if (::ClientToScreen(hwnd, &pt) && ::ScreenToClient(owner, &pt)) {
                        add_node(completed->source.schema_id, Drop{pt, completed->grab_x, completed->grab_y});
                    }
                } else if (completed && !completed->started) {
                    const int hit = row_hit(pt);
                    if (hit >= 0 && rows[static_cast<size_t>(hit)].kind == RowKind::Node
                        && rows[static_cast<size_t>(hit)].id == completed->source.schema_id
                        && !favorite_at(rows[static_cast<size_t>(hit)], pt)) {
                        arm_click_hint(hit);
                    }
                }
                return 0;
            }
            case WM_CANCELMODE:
                cancel_selector_drag();
                break;
            case WM_CAPTURECHANGED:
                cancel_selector_drag();
                favorite_press.reset();
                accordion_press.reset();
                thumb_grab = -1;
                selector_pressed = 0;
                return 0;
            case WM_RBUTTONDOWN:
                wheel_scroll.cancel();
                dismiss_discovery(false);
                return 0;
            case WM_RBUTTONUP:
                context_menu(mouse(lp));
                return 0;
            case WM_CONTEXTMENU: {
                POINT pt = mouse(lp);
                if (pt.x != -1 || pt.y != -1) {
                    ::ScreenToClient(hwnd, &pt);
                    context_menu(pt);
                } else {
                    open_keyboard_context_menu();
                }
                return 0;
            }
            default: break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    void move_selector_tab(bool backwards) {
        switch (clear_focus ? static_cast<uint32_t>(SearchClear) : selector_focus) {
            case SidebarTab:
                if (backwards) focus_from_graph(false, true);
                else focus_selector_control(SidebarPanel);
                return;
            case SidebarPanel:
                if (!backwards) focus_search();
                else if (selector_compact) focus_from_graph(false, true);
                else focus_selector_control(SidebarTab);
                return;
            case SearchClear:
                if (backwards) focus_search();
                else focus_selector_control(CategoryToggle);
                return;
            case CategoryToggle:
                if (backwards) focus_search();
                else if (!focus_row(find_focusable_row(0, 1))) focus_selector_control(SelectorToggle);
                return;
            case SelectorToggle:
                if (!backwards) ::SetFocus(owner);
                else if (!focus_row(find_focusable_row(static_cast<int>(rows.size()) - 1, -1))) {
                    focus_selector_control(CategoryToggle);
                }
                return;
            default:
                break;
        }
        if (star_focus && backwards && focus_row(row_focus)) return;
        const int direction = backwards ? -1 : 1;
        const int anchor = row_focus >= 0 ? row_focus : row_tab_anchor;
        const int start = anchor >= 0 ? anchor + direction : backwards ? static_cast<int>(rows.size()) - 1 : 0;
        if (!focus_row(find_focusable_row(start, direction))) {
            focus_selector_control(backwards ? CategoryToggle : SelectorToggle);
        }
    }

    bool translate(const MSG& message) {
        if (updates_popover_visible() && message.hwnd != updates_popover) {
            switch (message.message) {
                case WM_LBUTTONDOWN:
                case WM_RBUTTONDOWN:
                case WM_MBUTTONDOWN:
                case WM_NCLBUTTONDOWN:
                case WM_NCRBUTTONDOWN:
                case WM_NCMBUTTONDOWN:
                    close_updates_popover();
                    break;
                case WM_KEYDOWN:
                    if (message.wParam == VK_ESCAPE) {
                        close_updates_popover();
                        return true;
                    }
                    break;
                default: break;
            }
        }
        if (drag && message.message == WM_KEYDOWN && message.wParam == VK_ESCAPE) {
            cancel_selector_drag();
            return true;
        }
        if (message.hwnd == search) {
            if (message.message == WM_MOUSEMOVE || message.message == WM_MOUSELEAVE) {
                update_selector_cursor();
                if (message.message == WM_MOUSEMOVE) track_leave(search);
            } else if (message.message == WM_LBUTTONDOWN) {
                set_selector_collapsed(false, true);
            }
        } else if (message.hwnd == owner && message.message == WM_MOUSEMOVE && !overlay_active) {
            POINT point = mouse(message.lParam);
            point.x -= static_cast<LONG>(bounds.nodes.x0);
            point.y -= static_cast<LONG>(bounds.nodes.y0);
            const RECT toggle = selector_toggle_bounds();
            // The transparent edge button can also be entered from the graph side.
            if (::PtInRect(&toggle, point) && ::GetCapture() == nullptr && ::IsWindowEnabled(nodes_window)) {
                update_selector_hover(point);
                track_leave(nodes_window);
                return true;
            }
            if (selector_hover) update_selector_hover(point);
        }
        if (message.message == WM_LBUTTONDOWN || message.message == WM_LBUTTONDBLCLK
            || message.message == WM_RBUTTONDOWN || message.message == WM_MBUTTONDOWN
            || message.message == WM_NCLBUTTONDOWN || message.message == WM_NCRBUTTONDOWN
            || message.message == WM_NCMBUTTONDOWN || message.message == WM_MOUSEWHEEL) {
            cancel_hover_tip_timer();
            cancel_click_hint_timer();
            const bool header_left_down = message.hwnd == header_window
                && (message.message == WM_LBUTTONDOWN || message.message == WM_LBUTTONDBLCLK);
            if (!header_left_down) {
                header_usage_press = -1;
                hide_header_tooltip();
            }
        }
        if (message.message == WM_KEYDOWN && message.wParam == VK_ESCAPE && header_tooltip_visible()
            && !(message.hwnd == search && accessibility::native_text_composing(search))) {
            hide_header_tooltip();
            if (message.hwnd == header_window) {
                return true;
            }
        }
        if (discovery.translate_message(message)) return true;
        if (message.message == WM_MOUSEWHEEL
            && (message.hwnd == owner || message.hwnd == header_window || message.hwnd == search)
            && wheel_at(message.wParam, message.lParam)) return true;

        if (message.hwnd == nodes_window
            && ((message.message == WM_KEYDOWN && message.wParam == VK_APPS)
                || ((message.message == WM_KEYDOWN || message.message == WM_SYSKEYDOWN)
                    && message.wParam == VK_F10
                    && (::GetKeyState(VK_SHIFT) & 0x8000) != 0
                    && (::GetKeyState(VK_CONTROL) & 0x8000) == 0
                    && (::GetKeyState(VK_MENU) & 0x8000) == 0))) {
            open_keyboard_context_menu();
            return true;
        }

        if ((message.hwnd != search && message.hwnd != nodes_window && message.hwnd != header_window)
            || message.message != WM_KEYDOWN) return false;
        if (message.hwnd == search && accessibility::native_text_composing(search)) return false;
        const bool alt = (::GetKeyState(VK_MENU) & 0x8000) != 0;
        if (alt) return false;
        const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
        const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
        if (message.hwnd == header_window && !ctrl && header_focus >= 0 && !header_focus_visible) {
            header_focus_visible = true;
            redraw_header();
        }
        if (message.hwnd == nodes_window && !ctrl && !sidebar_focus_visible) {
            sidebar_focus_visible = true;
            if (selector_focus == SelectorToggle) update_selector_region();
            redraw_nodes();
        }
        auto relay_to_graph = [&] {
            if (message.hwnd == search) return false;
            ::SendMessageW(owner, message.message, message.wParam, message.lParam);
            return true;
        };
        if (ctrl && !shift && message.wParam == 'A' && message.hwnd == search) {
            ::SendMessageW(search, EM_SETSEL, 0, -1);
            return true;
        }
        if (message.wParam == VK_TAB) {
            hide_selector_tooltips();
            if (message.hwnd == header_window) {
                if (!ctrl && move_header_focus(shift ? -1 : 1)) return true;
                if (shift || !::IsWindowVisible(nodes_window)) ::SetFocus(owner);
                else focus_selector_control(SidebarTab);
            } else if (ctrl) {
                if (message.hwnd == search) {
                    if (shift) focus_from_graph(false, true);
                    else focus_selector_control(SidebarPanel);
                } else if (shift) focus_search();
                else ::SetFocus(owner);
            } else if (message.hwnd == search) {
                focus_selector_control(shift ? SidebarPanel : CategoryToggle);
            } else {
                move_selector_tab(shift);
            }
            return true;
        }
        // Let Win32App's stock accelerator table own Ctrl+... shortcuts (and native EDIT own Ctrl+C/X/V/Z in search).
        if (ctrl) return false;
        if (message.hwnd == nodes_window && selector_focus != 0 && !shift) {
            if (message.wParam == VK_RETURN || message.wParam == VK_SPACE) {
                invoke_selector_control(selector_focus);
                return true;
            }
            if (selector_focus == SidebarTab
                && (message.wParam == VK_LEFT || message.wParam == VK_RIGHT
                    || message.wParam == VK_HOME || message.wParam == VK_END)) return true;
        }
        if (message.hwnd == header_window && !shift) {
            if (message.wParam == VK_LEFT || message.wParam == VK_RIGHT) {
                move_header_focus(message.wParam == VK_LEFT ? -1 : 1);
                return true;
            }
            if (message.wParam == VK_HOME || message.wParam == VK_END) {
                header_focus = -1;
                header_tab_anchor = -1;
                move_header_focus(message.wParam == VK_HOME ? 1 : -1);
                return true;
            }
            if (message.wParam == VK_RETURN || message.wParam == VK_SPACE) {
                invoke_header(header_focus);
                return true;
            }
            if (message.wParam == VK_ESCAPE) {
                ::SetFocus(owner);
                return true;
            }
        }
        if (message.wParam == VK_APPS || (shift && message.wParam == VK_F10)) return false;
        if (message.hwnd == search) {
            if (message.wParam == VK_ESCAPE) hide_selector_tooltips();
            // A single-line Windows EDIT beeps for Enter/Escape. Stock Search has no submit action.
            return message.wParam == VK_RETURN || message.wParam == VK_ESCAPE;
        }
        if (shift) return false;
        if (message.wParam == VK_ESCAPE) {
            const auto active_tip = discovery.active_tooltip_kind();
            if (active_tip == SelectorDiscovery::TooltipKind::HoverDescription
                || active_tip == SelectorDiscovery::TooltipKind::AddNodeHint
                || hover_tip_target || click_hint_target) {
                hide_selector_tooltips();
                return true;
            }
            if (::GetCapture() == nodes_window) ::ReleaseCapture();
            if (!query.empty()) ::SetWindowTextW(search, L"");
            else ::SetFocus(owner);
            return true;
        }
        if (message.hwnd == nodes_window) {
            const bool accordion = !clear_focus && row_focus >= 0 && static_cast<size_t>(row_focus) < rows.size()
                && can_expand_row(rows[static_cast<size_t>(row_focus)]);
            switch (message.wParam) {
                case VK_UP:
                case VK_DOWN:
                    if (accordion) navigate_accordion(message.wParam);
                    else set_scroll(scroll + (message.wParam == VK_UP ? -dip(40) : dip(40)));
                    return true;
                case VK_HOME:
                case VK_END:
                    if (accordion) navigate_accordion(message.wParam);
                    else set_scroll(message.wParam == VK_HOME ? 0 : max_scroll());
                    return true;
                case VK_RETURN:
                    invoke_focused_row();
                    return true;
                case VK_SPACE:
                    invoke_focused_row(true);
                    return true;
                case VK_LEFT:
                case VK_RIGHT:
                    return true;
                default:
                    break;
            }
        }
        // Match stock ReactFlow window-level deleteKeyCode when focus is on non-text shell chrome;
        // let F5/F6/F7/F11 and all other keys fall through to stock accelerator dispatch.
        if (message.wParam == VK_DELETE || message.wParam == VK_BACK) {
            return relay_to_graph();
        }
        return false;
    }

    bool focus_from_graph(bool backwards, bool last_header = false) {
        if (overlay_active) return false;
        if (backwards && ::IsWindowVisible(nodes_window)) {
            focus_selector_control(SelectorToggle);
            return true;
        }
        if (::IsWindowVisible(header_window)) {
            header_focus = -1;
            header_tab_anchor = -1;
            if (move_header_focus(last_header ? -1 : 1)) return true;
        }
        if (::IsWindowVisible(nodes_window)) {
            if (last_header) ::SetFocus(owner);
            else focus_selector_control(SidebarTab);
            return true;
        }
        return false;
    }
    void sync_usage_sampler() {
        if (!header_window || !nodes_window) return;
        const bool want_active = usage_enabled && !overlay_active;
        const uint16_t effective_port = want_active ? usage_port : 0u;
        if (usage_active == want_active && sampler_port == effective_port) return;
        const bool was_active = usage_active;
        usage_active = want_active;
        sampler_port = effective_port;
        if (!want_active && !readings.empty()) {
            readings.clear();
            if (header_hover_tip_key >= 100) header_hover_tip_key = -1;
            if (header_usage_press >= 100) header_usage_press = -1;
            if (header_active_tip_key >= 100) hide_header_tooltip();
            redraw_header();
            header_accessibility.structure_changed();
        }
        usage_sampler.set_source(effective_port, want_active, [hwnd = header_window] {
            ::PostMessageW(hwnd, kUsageReady, 0, 0);
        });
        if (was_active != want_active) redraw_header();
    }
};

EditorShell::EditorShell() : impl_(std::make_unique<Impl>()) {}
EditorShell::~EditorShell() = default;

bool EditorShell::create(HWND owner, HINSTANCE instance, EditorShellCommands commands,
                         AddNode add_node, FavoritesChanged favorites_changed, CanAddNode can_add_node,
                         OpenDocumentation open_documentation, SelectorLayoutChanged selector_layout_changed,
                         NodeDropBounds node_drop_bounds) {
    impl_->commands = commands;
    impl_->add_node = std::move(add_node);
    impl_->favorites_changed = std::move(favorites_changed);
    impl_->can_add_node = std::move(can_add_node);
    impl_->open_documentation = std::move(open_documentation);
    impl_->selector_layout_changed = std::move(selector_layout_changed);
    impl_->node_drop_bounds = std::move(node_drop_bounds);
    return impl_->create(owner, instance);
}

void EditorShell::destroy() noexcept { impl_->destroy(); }
bool EditorShell::active() const noexcept { return impl_->header_window && impl_->nodes_window; }
const wchar_t* EditorShell::body_font_face() const noexcept { return choose_body_font_face(impl_->has_open_sans); }
float EditorShell::selector_width() const noexcept { return impl_->selector_width; }

bool EditorShell::set_selector_collapsed(bool collapsed) {
    return impl_->set_selector_collapsed(collapsed);
}

void EditorShell::layout(const EditorShellLayout& layout, float scale) {
    impl_->arrange(layout, scale);
}

void EditorShell::set_client_enabled(bool enabled) {
    if (!active()) return;
    if (!enabled) {
        impl_->reset_header_pointer();
        impl_->dismiss_discovery(false);
    }
    ::EnableWindow(impl_->header_window, enabled);
    ::EnableWindow(impl_->nodes_window, enabled);
    impl_->header_accessibility.structure_changed();
    impl_->nodes_accessibility.structure_changed();
}

void EditorShell::dismiss_popups() {
    if (!active()) return;
    impl_->close_updates_popover();
    impl_->header_hover_tip_key = -1;
    impl_->header_usage_press = -1;
    impl_->hide_header_tooltip();
    impl_->dismiss_discovery(false);
}

void EditorShell::show_input_hint(const RECT& screen_anchor, std::string_view markdown,
                                 const SchemaCatalog& catalog, bool align_start) {
    if (!active() || impl_->overlay_active) return;
    impl_->discovery.show_input_hint(screen_anchor, markdown, catalog, align_start);
}

void EditorShell::show_output_tag_hint(const RECT& screen_anchor, std::string_view text) {
    if (!active() || impl_->overlay_active) return;
    impl_->discovery.show_output_tag_hint(screen_anchor, text);
}

void EditorShell::show_node_control_hint(const RECT& screen_anchor, std::string_view text) {
    if (!active() || impl_->overlay_active) return;
    impl_->discovery.show_node_control_hint(screen_anchor, text);
}

void EditorShell::show_path_field_hint(const RECT& screen_anchor, std::string_view text) {
    if (!active() || impl_->overlay_active) return;
    impl_->discovery.show_path_field_hint(screen_anchor, text);
}

void EditorShell::show_viewer_control_hint(const RECT& screen_anchor, std::string_view text, bool secondary) {
    if (!active() || !impl_->overlay_active) return;
    impl_->discovery.show_viewer_control_hint(screen_anchor, text, secondary);
}

void EditorShell::hide_viewer_control_hint(bool secondary) noexcept {
    impl_->discovery.hide_viewer_control_hint(secondary);
}

void EditorShell::show_inline_preview_hint(const RECT& screen_anchor, std::string_view text) {
    if (!active() || impl_->overlay_active) return;
    impl_->discovery.show_inline_preview_hint(screen_anchor, text);
}

void EditorShell::update_inline_preview_hint_text(std::string_view text) {
    impl_->discovery.update_inline_preview_hint_text(text);
}

void EditorShell::hide_inline_preview_hint(bool animate) noexcept {
    impl_->discovery.hide_inline_preview_hint(animate);
}

void EditorShell::hide_input_hint() noexcept {
    const auto kind = impl_->discovery.active_tooltip_kind();
    if (kind == SelectorDiscovery::TooltipKind::InputHint
        || kind == SelectorDiscovery::TooltipKind::OutputTagHint
        || kind == SelectorDiscovery::TooltipKind::NodeControlHint
        || kind == SelectorDiscovery::TooltipKind::PathFieldHint) {
        impl_->discovery.hide_tooltip();
    }
}

void EditorShell::set_overlay_active(bool active, bool wait_for_present) {
    if (impl_->overlay_active == active && impl_->overlay_waiting_for_present == wait_for_present) return;
    const bool opening = active && !impl_->overlay_active;
    impl_->overlay_active = active;
    impl_->overlay_waiting_for_present = wait_for_present;
    if (opening) {
        impl_->discovery.hide_inline_preview_hint();
        impl_->close_updates_popover();
        impl_->reset_header_pointer();
        impl_->dismiss_discovery(false);
        const HWND captured = ::GetCapture();
        if (captured == impl_->header_window || captured == impl_->nodes_window) ::ReleaseCapture();
    } else if (!active) {
        impl_->discovery.hide_viewer_control_hint(false, true);
        impl_->discovery.hide_viewer_control_hint(true, true);
    }
    impl_->sync_usage_sampler();
    impl_->arrange(impl_->bounds, impl_->scale);
    impl_->header_accessibility.structure_changed();
    impl_->nodes_accessibility.structure_changed();
}

bool EditorShell::paint_viewer_underlay(std::vector<ViewerUnderlayBitmap>& surfaces) {
    return !active() || (impl_->paint_viewer_surface(true, surfaces) && impl_->paint_viewer_surface(false, surfaces));
}

void EditorShell::set_catalog(std::shared_ptr<const SchemaCatalog> catalog) {
    if (impl_->catalog == catalog) return;
    impl_->catalog = std::move(catalog);
    impl_->categories = impl_->catalog ? list_catalog_categories(*impl_->catalog) : std::vector<CatalogCategorySummary>{};
    impl_->rebuild_rows();
}

void EditorShell::set_favorites(std::span<const std::string> schema_ids) {
    impl_->set_favorites(schema_ids);
}

std::span<const std::string> EditorShell::favorites() const noexcept { return impl_->favorite_order; }
const EditorShellTheme& EditorShell::theme() const noexcept { return impl_->theme; }

void EditorShell::set_theme(const EditorShellTheme& theme) {
    if (impl_->theme == theme) return;
    impl_->theme = theme;
    impl_->discovery.set_theme(theme);
    if (!active()) return;
    impl_->refresh_search();
    impl_->redraw_header();
    if (impl_->updates_popover_visible()) ::InvalidateRect(impl_->updates_popover, nullptr, FALSE);
}

preview::PaneRect EditorShell::updates_popover_bounds() const {
    return active() ? impl_->updates_popover_bounds() : preview::PaneRect{};
}

void EditorShell::set_translator(const I18nTranslator& translator) {
    impl_->set_translator(translator);
}

void EditorShell::set_header(bool can_run, bool can_pause, bool can_stop, bool paused,
                             std::string_view status, bool stopping, unsigned stop_spinner_step) {
    Impl::Header next{{can_run, can_pause, can_stop}, paused, stopping,
        stopping ? (stop_spinner_step % 12u) : 0u, wide(status)};
    const bool structure_changed = impl_->header.enabled != next.enabled
        || impl_->header.paused != next.paused
        || impl_->header.stopping != next.stopping
        || impl_->header.status != next.status;
    const bool spinner_changed = impl_->header.stop_spinner_step != next.stop_spinner_step;
    if (!structure_changed && !spinner_changed) return;
    const bool paused_changed = impl_->header.paused != next.paused;
    impl_->header = std::move(next);
    if (structure_changed) {
        if (impl_->header_hover >= 0 && !impl_->header_enabled(impl_->header_hover)) {
            impl_->header_hover = -1;
        }
        if (impl_->header_press >= 0 && !impl_->header_enabled(impl_->header_press)) {
            impl_->header_press = -1;
        }
        if (impl_->header_hover_tip_key >= 0
            && impl_->header_hover_tip_key < Impl::kHeaderButtonCount
            && !impl_->header_enabled(impl_->header_hover_tip_key)) {
            impl_->header_hover_tip_key = -1;
        }
        if (impl_->header_tooltip_visible()
            && impl_->header_active_tip_key < Impl::kHeaderButtonCount) {
            if (!impl_->header_enabled(impl_->header_active_tip_key)) {
                impl_->hide_header_tooltip();
            } else if (paused_changed && impl_->header_active_tip_key == 0) {
                impl_->refresh_header_tooltip();
            }
        }
        impl_->clear_disabled_header_focus();
    }
    impl_->redraw_header();
    if (structure_changed) {
        impl_->header_accessibility.structure_changed();
    }
}

void EditorShell::set_dependency_updates(size_t count) {
    if (impl_->dependency_updates == count) return;
    impl_->dependency_updates = count;
    impl_->updates_available_help = impl_->format_updates_available(count);
    if (count > 0u && !impl_->updates_popover_shown && impl_->header_window) {
        ::SetTimer(impl_->header_window, kUpdatesPopoverDelayTimer, kUpdatesPopoverDelayMs, nullptr);
    }
    if (impl_->updates_popover_visible()) {
        if (count == 0u) impl_->close_updates_popover();
        else impl_->place_updates_popover();
    }
    impl_->redraw_header();
    impl_->header_accessibility.structure_changed();
}

size_t EditorShell::dependency_updates() const noexcept {
    return impl_->dependency_updates;
}

void EditorShell::set_update_release(std::string_view title) {
    if (impl_->update_release_title == title) return;
    impl_->update_release_title = title;
    if (impl_->header_tooltip_visible() && impl_->header_active_tip_key == Impl::kHeaderUpdateButton) {
        impl_->refresh_header_tooltip();
    }
    impl_->redraw_header();
    impl_->header_accessibility.structure_changed();
}

void EditorShell::set_usage_source(uint16_t backend_port, bool enabled) {
    if (!active()) return;
    impl_->usage_port = enabled ? backend_port : 0u;
    impl_->usage_enabled = enabled;
    impl_->sync_usage_sampler();
}

bool EditorShell::translate_message(const MSG& message) { return active() && impl_->translate(message); }
bool EditorShell::focus_from_graph(bool backwards) { return active() && impl_->focus_from_graph(backwards); }

bool EditorShell::create_menu_bar(HMENU menu) {
    return active() && impl_->menu_bar.create(impl_->owner, ::GetModuleHandleW(nullptr), menu);
}

void EditorShell::destroy_menu_bar() noexcept { impl_->menu_bar.destroy(); }
void EditorShell::layout_menu_bar(unsigned width, unsigned height, bool visible) {
    impl_->menu_bar.arrange(width, height, visible);
}
unsigned EditorShell::menu_bar_height() const noexcept { return impl_->menu_bar.height(); }
bool EditorShell::translate_menu_key(const MSG& message, bool suppress_alt) {
    return impl_->menu_bar.translate(message, suppress_alt);
}
bool EditorShell::activate_menu_mnemonic(wchar_t mnemonic) { return impl_->menu_bar.activate_mnemonic(mnemonic); }
void EditorShell::reset_menu_keyboard() noexcept { impl_->menu_bar.reset_keyboard(); }
void EditorShell::menu_popup_changed(HMENU menu, bool showing) { impl_->menu_bar.popup_changed(menu, showing); }
void EditorShell::menu_popup_selection(HMENU menu, UINT flags) { impl_->menu_bar.popup_selection(menu, flags); }

void EditorShell::style_menu(HMENU menu) {
    if (!active() || !menu) return;
    if (impl_->menu_bar.active()) {
        const int count = ::GetMenuItemCount(menu);
        for (int i = 0; i < count; ++i) {
            if (HMENU popup = ::GetSubMenu(menu, i)) impl_->style_menu(popup, false);
        }
    } else {
        impl_->style_menu(menu, true);
    }
}

void EditorShell::reload_menu_labels(HMENU menu) {
    if (!active() || !menu) return;
    impl_->menu_bar.reload_labels();
    style_menu(menu);
    if (::GetMenu(impl_->owner) == menu) ::DrawMenuBar(impl_->owner);
}

void EditorShell::update_menu_appearance(HMENU menu, bool light, bool high_contrast) {
    if (!active() || !menu) return;
    impl_->menu_light = light;
    impl_->menu_high_contrast = high_contrast;
    impl_->recreate_menu_font();
    // Chromium's default dark LabelButton foreground for the client menu strip.
    const COLORREF bar_text = light || high_contrast ? impl_->menu_foreground(false, false) : RGB(227, 227, 227);
    const COLORREF active_bar_text = high_contrast ? impl_->menu_foreground(false, true) : bar_text;
    impl_->menu_bar.set_colors({impl_->menu_background(), bar_text, impl_->menu_selection(), active_bar_text,
        impl_->menu_foreground(true, false)});
    if (const HBRUSH brush = ::CreateSolidBrush(impl_->menu_background())) {
        const HBRUSH old = std::exchange(impl_->menu_brush, brush);
        style_menu(menu);
        if (old) ::DeleteObject(old);
    }
    if (::GetMenu(impl_->owner) == menu) ::DrawMenuBar(impl_->owner);
}

void EditorShell::paint_menu_bottom_edge() const {
    if (!active() || impl_->menu_light || impl_->menu_high_contrast || !impl_->menu_brush) return;
    const HWND owner = impl_->owner;
    MENUBARINFO menu{};
    menu.cbSize = sizeof(menu);
    POINT client_origin{};
    RECT window{}, client{};
    if (::IsIconic(owner) || !::GetMenuBarInfo(owner, OBJID_MENU, 0, &menu)
        || !::GetWindowRect(owner, &window) || !::GetClientRect(owner, &client) || ::IsRectEmpty(&client)
        || !::ClientToScreen(owner, &client_origin) || client_origin.y <= menu.rcBar.top) return;

    // USER32 paints a separate separator immediately above the client area.
    const LONG left = client_origin.x - window.left;
    const LONG bottom = client_origin.y - window.top;
    const RECT edge{left, bottom - 1, left + client.right, bottom};
    if (const HDC dc = ::GetWindowDC(owner)) {
        ::FillRect(dc, &edge, impl_->menu_brush);
        ::ReleaseDC(owner, dc);
    }
}

bool EditorShell::measure_menu_item(MEASUREITEMSTRUCT& item) const { return impl_->measure_menu_item(item); }
bool EditorShell::draw_menu_item(const DRAWITEMSTRUCT& item) const { return impl_->draw_menu_item(item); }
std::optional<LRESULT> EditorShell::menu_char(HMENU menu, wchar_t key) {
    if (const auto initial = impl_->menu_bar.popup_char(menu, key)) return initial;
    return impl_->menu_mnemonic(menu, key);
}

} // namespace cn::app
