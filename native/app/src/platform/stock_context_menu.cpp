#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/stock_context_menu.hpp"

#include "platform/editor_automation.hpp"
#include "platform/stock_icon_painter.hpp"

#include <windowsx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cwctype>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr wchar_t kMenuWindowClass[] = L"ChaiNNerCStockContextMenu";
constexpr UINT kWmMenuCheckFocus = WM_APP + 11;
constexpr UINT_PTR kTimerSubmenuOpen = 1;
constexpr UINT_PTR kTimerSubmenuClose = 2;
constexpr UINT kSubmenuOpenDelayMs = 140;
constexpr UINT kSubmenuCloseDelayMs = 180;
constexpr uint32_t kMenuItemAxKind = 1u;
constexpr size_t kMaxSubmenuDepth = 8u;

// Exact stock Chakra MenuList / MenuItem / MenuDivider metrics (DIP).
// With 1 physical px border on top & bottom (2px total = 1.33 DIP at 1.5x):
// - 2 items: 1 + 12 + 54 + 54 + 12 + 1 = 134 px = 89.33 DIP at 1.5x
// - 7 items + 3 dividers: 1 + 12 + 7*54 + 3*25 + 12 + 1 = 479 px = 319.33 DIP at 1.5x
constexpr int kMenuBorderPx = 1;
constexpr float kMenuMinWidthDip = 224.0f;
constexpr float kMenuPadYDip = 8.0f;
constexpr float kMenuPadXDip = 12.0f;
constexpr float kMenuItemHeightDip = 36.0f;
constexpr float kMenuDividerPadYDip = 8.0f;
constexpr float kMenuFontDip = 16.0f;
constexpr float kMenuIconSizeDip = 0.8f * kMenuFontDip; // Chakra MenuIcon's 1em SVG inside the 0.8em wrapper.
constexpr float kMenuIconGapDip = 12.0f;
constexpr float kMenuChevronSizeDip = 14.0f;
constexpr float kMenuShortcutGapDip = 16.0f;
constexpr float kMenuRadiusDip = 6.0f;
constexpr float kMenuShortcutFontDip = 13.0f;

int px(float dip, float scale) noexcept {
    return static_cast<int>(std::lround(dip * scale));
}

float sanitize_scale(float scale) noexcept {
    if (!std::isfinite(scale) || scale <= 0.0f) return 1.0f;
    return std::clamp(scale, 0.25f, 8.0f);
}

bool is_divider_item(const StockContextMenuItem& item) noexcept {
    return item.command == 0u && item.label.empty() && item.children.empty();
}

COLORREF blend_color(COLORREF a, COLORREF b, float t) noexcept {
    const auto mix = [t](BYTE ca, BYTE cb) noexcept {
        return static_cast<BYTE>(std::lround(
            static_cast<float>(ca) * (1.0f - t) + static_cast<float>(cb) * t));
    };
    return RGB(
        mix(GetRValue(a), GetRValue(b)),
        mix(GetGValue(a), GetGValue(b)),
        mix(GetBValue(a), GetBValue(b))
    );
}

void fill_rect_color(HDC dc, const RECT& bounds, COLORREF color) {
    ::SetDCBrushColor(dc, color);
    ::FillRect(dc, &bounds, static_cast<HBRUSH>(::GetStockObject(DC_BRUSH)));
}

RECT client_rect(HWND hwnd) noexcept {
    RECT rc{};
    if (hwnd) ::GetClientRect(hwnd, &rc);
    return rc;
}

RECT owner_screen_client_rect(HWND owner) noexcept {
    RECT rc{};
    if (!owner || !::GetClientRect(owner, &rc)) return {};
    ::MapWindowPoints(owner, nullptr, reinterpret_cast<LPPOINT>(&rc), 2);
    return rc;
}

RECT window_screen_rect(HWND hwnd) noexcept {
    RECT rc{};
    if (!hwnd || !::GetWindowRect(hwnd, &rc)) return {};
    return rc;
}

bool rects_equal(const RECT& a, const RECT& b) noexcept {
    return a.left == b.left && a.top == b.top && a.right == b.right && a.bottom == b.bottom;
}

RECT monitor_work_area(POINT pt) noexcept {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    const HMONITOR mon = ::MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
    if (mon && ::GetMonitorInfoW(mon, &mi)) {
        return mi.rcWork;
    }
    RECT fallback{};
    ::SystemParametersInfoW(SPI_GETWORKAREA, 0, &fallback, 0);
    return fallback;
}

RECT compute_clamp_rect(HWND host, POINT ref_screen, int min_w, int min_h) noexcept {
    const RECT work = monitor_work_area(ref_screen);
    const RECT host_rc = owner_screen_client_rect(host);
    RECT inter{};
    if (::IntersectRect(&inter, &host_rc, &work)
        && (inter.right - inter.left) >= min_w
        && (inter.bottom - inter.top) >= min_h) {
        return inter;
    }
    if ((host_rc.right - host_rc.left) > 0 && (host_rc.bottom - host_rc.top) > 0) {
        RECT clipped{};
        if (::IntersectRect(&clipped, &host_rc, &work)) return clipped;
        return host_rc;
    }
    return work;
}

wchar_t fold_char(wchar_t ch) noexcept {
    wchar_t out = ch;
    if (::LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE, &ch, 1, &out, 1, nullptr, nullptr, 0) == 1) {
        return out;
    }
    return static_cast<wchar_t>(std::towlower(static_cast<wint_t>(ch)));
}

struct ParsedLabel {
    std::wstring display;
    wchar_t mnemonic = L'\0';
    wchar_t leading_char = L'\0';
};

ParsedLabel parse_menu_label(std::wstring_view raw) {
    ParsedLabel out{};
    out.display.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == L'&') {
            if (i + 1u < raw.size() && raw[i + 1u] == L'&') {
                out.display.push_back(L'&');
                ++i;
            } else if (i + 1u < raw.size()) {
                if (out.mnemonic == L'\0') {
                    out.mnemonic = fold_char(raw[i + 1u]);
                }
            }
            continue;
        }
        out.display.push_back(raw[i]);
    }
    for (wchar_t ch : out.display) {
        if (!std::iswspace(static_cast<wint_t>(ch))) {
            out.leading_char = fold_char(ch);
            break;
        }
    }
    return out;
}

std::string_view canonical_menu_icon_name(std::string_view icon) noexcept {
    if (icon == "CopyIcon") return "MdContentCopy";
    if (icon == "CutIcon") return "MdContentCut";
    if (icon == "PasteIcon" || icon == "ClipboardIcon") return "BsClipboard";
    if (icon == "LockIcon") return "FlowLockIcon";
    if (icon == "UnlockIcon") return "FlowUnlockIcon";
    if (icon == "AddIcon") return "FlowPlusIcon";
    if (icon == "RepeatIcon") return "MdLoop";
    if (icon == "CheckIcon") return "BsCheck";
    if (icon == "ChevronRight") return "ChevronRightIcon";
    if (icon == "JournalIcon" || icon == "DocsIcon") return "BsFillJournalBookmarkFill";
    if (icon == "PlayIcon") return "MdPlayArrow";
    if (icon == "DisableIcon") return "MdPlayDisabled";
    if (icon == "SkipIcon") return "IoMdFastforward";
    if (icon == "PreviewIcon" || icon == "EyeIcon") return "BsEyeFill";
    return icon;
}

// Crisp scaled fallback icon for stock icons absent from the packed 64x64 mask bundle (e.g. DeleteIcon).
bool paint_fallback_menu_icon(HDC dc, std::string_view icon, const RECT& r, COLORREF color, float scale) {
    const int w = static_cast<int>(r.right - r.left);
    const int h = static_cast<int>(r.bottom - r.top);
    if (w <= 2 || h <= 2) return false;

    const int stroke = std::max(1, static_cast<int>(std::lround(1.35f * scale)));
    if (icon == "DeleteIcon" || icon == "TrashIcon") {
        const HPEN pen = ::CreatePen(PS_SOLID, stroke, color);
        if (!pen) return false;
        const HGDIOBJ old_pen = ::SelectObject(dc, pen);
        const HGDIOBJ old_brush = ::SelectObject(dc, ::GetStockObject(HOLLOW_BRUSH));

        const auto sx = [&](float frac) noexcept {
            return static_cast<int>(r.left) + static_cast<int>(std::lround(static_cast<float>(w) * frac));
        };
        const auto sy = [&](float frac) noexcept {
            return static_cast<int>(r.top) + static_cast<int>(std::lround(static_cast<float>(h) * frac));
        };

        // Top lid bar and centered handle
        ::MoveToEx(dc, sx(0.16f), sy(0.26f), nullptr);
        ::LineTo(dc, sx(0.84f), sy(0.26f));
        ::MoveToEx(dc, sx(0.38f), sy(0.26f), nullptr);
        ::LineTo(dc, sx(0.38f), sy(0.14f));
        ::LineTo(dc, sx(0.62f), sy(0.14f));
        ::LineTo(dc, sx(0.62f), sy(0.26f));

        // Can body outline
        const POINT body[4] = {
            {sx(0.24f), sy(0.28f)},
            {sx(0.30f), sy(0.86f)},
            {sx(0.70f), sy(0.86f)},
            {sx(0.76f), sy(0.28f)},
        };
        ::Polyline(dc, body, 4);

        // Two interior ribs
        ::MoveToEx(dc, sx(0.42f), sy(0.42f), nullptr);
        ::LineTo(dc, sx(0.44f), sy(0.74f));
        ::MoveToEx(dc, sx(0.58f), sy(0.42f), nullptr);
        ::LineTo(dc, sx(0.56f), sy(0.74f));

        ::SelectObject(dc, old_brush);
        ::SelectObject(dc, old_pen);
        ::DeleteObject(pen);
        return true;
    }

    if (icon == "ChevronRightIcon" || icon == "ChevronRight") {
        const HPEN pen = ::CreatePen(PS_SOLID, stroke, color);
        if (!pen) return false;
        const HGDIOBJ old_pen = ::SelectObject(dc, pen);
        const int cx = static_cast<int>(r.left) + w / 2;
        const int cy = static_cast<int>(r.top) + h / 2;
        const int arm = std::max(2, h / 4);
        ::MoveToEx(dc, cx - arm / 2, cy - arm, nullptr);
        ::LineTo(dc, cx + arm / 2, cy);
        ::LineTo(dc, cx - arm / 2, cy + arm);
        ::SelectObject(dc, old_pen);
        ::DeleteObject(pen);
        return true;
    }

    if (icon == "CheckIcon" || icon == "BsCheck") {
        const HPEN pen = ::CreatePen(PS_SOLID, std::max(1, static_cast<int>(std::lround(1.6f * scale))), color);
        if (!pen) return false;
        const HGDIOBJ old_pen = ::SelectObject(dc, pen);
        const int x0 = static_cast<int>(r.left) + w / 5;
        const int y0 = static_cast<int>(r.top) + (h * 55) / 100;
        const int x1 = static_cast<int>(r.left) + (w * 42) / 100;
        const int y1 = static_cast<int>(r.top) + (h * 76) / 100;
        const int x2 = static_cast<int>(r.left) + (w * 82) / 100;
        const int y2 = static_cast<int>(r.top) + (h * 26) / 100;
        ::MoveToEx(dc, x0, y0, nullptr);
        ::LineTo(dc, x1, y1);
        ::LineTo(dc, x2, y2);
        ::SelectObject(dc, old_pen);
        ::DeleteObject(pen);
        return true;
    }

    return false;
}

int CALLBACK detect_font_enum_proc(const LOGFONTW*, const TEXTMETRICW*, DWORD, LPARAM lparam) {
    *reinterpret_cast<bool*>(lparam) = true;
    return 0;
}

bool detect_open_sans_loaded() noexcept {
    HDC dc = ::CreateCompatibleDC(nullptr);
    if (!dc) return false;
    LOGFONTW lf{};
    lf.lfCharSet = DEFAULT_CHARSET;
    std::wstring_view name = L"Open Sans";
    std::copy_n(name.data(), name.size(), lf.lfFaceName);
    lf.lfFaceName[name.size()] = L'\0';
    bool found = false;
    ::EnumFontFamiliesExW(dc, &lf, &detect_font_enum_proc, reinterpret_cast<LPARAM>(&found), 0);
    ::DeleteDC(dc);
    return found;
}

HFONT make_menu_font(int height_px, const wchar_t* family) {
    return ::CreateFontW(
        -std::max(1, height_px), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, DEFAULT_PITCH, family
    );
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
        width = 0;
        height = 0;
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

struct RowEntry {
    StockContextMenuItem item;
    ParsedLabel parsed;
    bool divider = false;
    int top = 0;    // content-space top offset relative to list content start
    int height = 0; // physical px height
};

struct MenuLevel {
    HWND hwnd = nullptr;
    std::wstring accessible_name;
    std::vector<RowEntry> rows;
    bool has_leading_icon_col = false;
    int width = 0;
    int height = 0;
    int content_height = 0;
    int scroll = 0;
    int max_scroll = 0;
    int active_item = -1;
    int pressed_item = -1;
    int open_child_index = -1;
    int pending_open_index = -1;
    bool hover_attached = false;
    PaintBuffer buffer;
    accessibility::Window accessibility;
};

thread_local bool g_in_modal_track = false;

} // namespace

struct StockContextMenu::Impl {
    struct LevelWindowTag {
        Impl* owner = nullptr;
        size_t depth = 0u;
    };

    static inline thread_local Impl* active_menu = nullptr;

    HWND anchor_owner = nullptr;
    HWND root_owner = nullptr;
    HINSTANCE instance = nullptr;
    std::span<const uint8_t> icon_masks;
    bool has_open_sans = false;
    float scale = 1.0f;
    EditorShellTheme theme{};
    Callbacks callbacks;

    HFONT font = nullptr;
    HFONT shortcut_font = nullptr;
    StockIconPainter icon_painter;

    std::vector<std::unique_ptr<MenuLevel>> levels;
    std::vector<std::unique_ptr<LevelWindowTag>> tags;
    RECT initial_anchor_rect{};
    RECT initial_root_rect{};
    bool shown = false;
    bool keyboard_nav = false;
    bool closing = false;

    ~Impl() { destroy(); }

    int dip(float value) const noexcept { return px(value, scale); }

    bool visible() const noexcept {
        return shown && !levels.empty() && levels[0]->hwnd && ::IsWindowVisible(levels[0]->hwnd) != FALSE;
    }

    bool anchor_valid() const noexcept {
        if (!root_owner || !::IsWindow(root_owner) || !::IsWindowVisible(root_owner) || ::IsIconic(root_owner)) {
            return false;
        }
        if (!anchor_owner || !::IsWindow(anchor_owner) || !::IsWindowVisible(anchor_owner)
            || !::IsWindowEnabled(anchor_owner)) {
            return false;
        }
        if (!rects_equal(owner_screen_client_rect(root_owner), initial_root_rect)) {
            return false;
        }
        if (!rects_equal(window_screen_rect(anchor_owner), initial_anchor_rect)) {
            return false;
        }
        return true;
    }

    bool owns_window(HWND hwnd) const noexcept {
        if (!hwnd) return false;
        for (const auto& level : levels) {
            if (level && level->hwnd == hwnd) return true;
        }
        return false;
    }

    std::optional<size_t> depth_for_hwnd(HWND hwnd) const noexcept {
        if (!hwnd) return std::nullopt;
        for (size_t i = 0; i < levels.size(); ++i) {
            if (levels[i] && levels[i]->hwnd == hwnd) return i;
        }
        return std::nullopt;
    }

    void recreate_fonts() {
        if (font) ::DeleteObject(std::exchange(font, nullptr));
        if (shortcut_font) ::DeleteObject(std::exchange(shortcut_font, nullptr));
        const wchar_t* family = has_open_sans ? L"Open Sans" : L"Segoe UI";
        font = make_menu_font(dip(kMenuFontDip), family);
        shortcut_font = make_menu_font(dip(kMenuShortcutFontDip), family);
    }

    static bool ensure_window_class(HINSTANCE inst) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = 0;
        wc.lpfnWndProc = &Impl::level_proc;
        wc.hInstance = inst;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = kMenuWindowClass;
        return ::RegisterClassExW(&wc) != 0 || ::GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
    }

    static LRESULT CALLBACK level_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lp);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        }
        auto* tag = reinterpret_cast<LevelWindowTag*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (tag && tag->owner) {
            return tag->owner->handle_level_message(tag->depth, hwnd, msg, wp, lp);
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    bool create(HWND owner, HINSTANCE inst, std::span<const uint8_t> masks,
                bool open_sans, Callbacks cbs) {
        destroy();
        if (!owner || !::IsWindow(owner)) return false;
        anchor_owner = owner;
        HWND root = ::GetAncestor(owner, GA_ROOT);
        root_owner = (root && ::IsWindow(root)) ? root : owner;
        instance = inst ? inst : ::GetModuleHandleW(nullptr);
        icon_masks = masks.empty() ? load_stock_icon_masks(instance) : masks;
        has_open_sans = open_sans;
        callbacks = std::move(cbs);
        if (!ensure_window_class(instance)) {
            destroy();
            return false;
        }
        recreate_fonts();
        return true;
    }

    void close_levels_from(size_t from_depth) noexcept {
        while (levels.size() > from_depth) {
            auto level = std::move(levels.back());
            levels.pop_back();
            if (level) {
                if (level->hwnd && ::IsWindow(level->hwnd)) {
                    ::KillTimer(level->hwnd, kTimerSubmenuOpen);
                    ::KillTimer(level->hwnd, kTimerSubmenuClose);
                    if (::GetCapture() == level->hwnd) ::ReleaseCapture();
                }
                level->accessibility.close();
                if (level->hwnd && ::IsWindow(level->hwnd)) {
                    ::SetWindowLongPtrW(level->hwnd, GWLP_USERDATA, 0);
                    ::DestroyWindow(level->hwnd);
                }
                level->hwnd = nullptr;
                level->buffer.reset();
            }
            if (tags.size() > levels.size()) {
                tags.resize(levels.size());
            }
        }
        if (from_depth > 0u && from_depth - 1u < levels.size() && levels[from_depth - 1u]) {
            auto& parent = *levels[from_depth - 1u];
            const bool changed = parent.open_child_index >= 0;
            parent.open_child_index = -1;
            parent.pending_open_index = -1;
            if (parent.hwnd && ::IsWindow(parent.hwnd)) {
                ::KillTimer(parent.hwnd, kTimerSubmenuOpen);
                ::KillTimer(parent.hwnd, kTimerSubmenuClose);
                if (changed) {
                    ::InvalidateRect(parent.hwnd, nullptr, FALSE);
                    parent.accessibility.structure_changed();
                }
            }
        }
    }

    bool has_hover_attached_child(size_t depth) const noexcept {
        return depth + 1u < levels.size() && levels[depth + 1u]->hover_attached;
    }

    void close_hover_child_outside(size_t depth, POINT screen) {
        if (!has_hover_attached_child(depth)) return;
        const auto over = depth_for_hwnd(::WindowFromPoint(screen));
        if (over && *over > depth) return;

        auto& parent = *levels[depth];
        if (over && *over == depth && ::ScreenToClient(parent.hwnd, &screen)
            && item_at(parent, screen) == parent.open_child_index) return;
        if (const auto focus = depth_for_hwnd(::GetFocus()); focus && *focus > depth) {
            ::SetFocus(parent.hwnd);
        }
        close_levels_from(depth + 1u);
    }

    void destroy() noexcept {
        callbacks = {};
        closing = true;
        shown = false;
        if (active_menu == this) active_menu = nullptr;
        close_levels_from(0u);
        tags.clear();
        if (font) ::DeleteObject(std::exchange(font, nullptr));
        if (shortcut_font) ::DeleteObject(std::exchange(shortcut_font, nullptr));
        icon_painter.reset();
        icon_masks = {};
        anchor_owner = nullptr;
        root_owner = nullptr;
        instance = nullptr;
        initial_anchor_rect = {};
        initial_root_rect = {};
        closing = false;
    }

    // -----------------------------------------------------------------------
    // Level Layout, Hit-Testing, Clamping & Scrolling
    // -----------------------------------------------------------------------

    int list_content_top() const noexcept { return kMenuBorderPx + dip(kMenuPadYDip); }

    RECT row_client_rect(const MenuLevel& level, size_t index) const noexcept {
        if (index >= level.rows.size()) return {};
        const auto& row = level.rows[index];
        const int top = list_content_top() + row.top - level.scroll;
        return {kMenuBorderPx, top, std::max(kMenuBorderPx, level.width - kMenuBorderPx), top + row.height};
    }

    int item_at(const MenuLevel& level, POINT pt) const noexcept {
        const int top_clip = list_content_top();
        const int bottom_clip = level.height - kMenuBorderPx - dip(kMenuPadYDip);
        if (pt.x < kMenuBorderPx || pt.x >= level.width - kMenuBorderPx
            || pt.y < top_clip || pt.y >= bottom_clip) {
            return -1;
        }
        const int y = static_cast<int>(pt.y) - top_clip + level.scroll;
        for (size_t i = 0; i < level.rows.size(); ++i) {
            const auto& row = level.rows[i];
            if (y >= row.top && y < row.top + row.height) {
                return row.divider ? -1 : static_cast<int>(i);
            }
        }
        return -1;
    }

    static bool is_interactive_row(const MenuLevel& level, int index) noexcept {
        if (index < 0 || static_cast<size_t>(index) >= level.rows.size()) return false;
        const auto& row = level.rows[static_cast<size_t>(index)];
        return !row.divider && row.item.enabled;
    }

    static int find_first_enabled(const MenuLevel& level) noexcept {
        for (size_t i = 0; i < level.rows.size(); ++i) {
            if (is_interactive_row(level, static_cast<int>(i))) return static_cast<int>(i);
        }
        return -1;
    }

    static int find_last_enabled(const MenuLevel& level) noexcept {
        for (size_t i = level.rows.size(); i > 0u; --i) {
            if (is_interactive_row(level, static_cast<int>(i - 1u))) return static_cast<int>(i - 1u);
        }
        return -1;
    }

    static int find_next_enabled(const MenuLevel& level, int current, int step) noexcept {
        const int count = static_cast<int>(level.rows.size());
        if (count == 0 || step == 0) return -1;
        int idx = current;
        if (idx < 0 || idx >= count) {
            return step > 0 ? find_first_enabled(level) : find_last_enabled(level);
        }
        for (int tries = 0; tries < count; ++tries) {
            idx = (idx + step + count) % count;
            if (is_interactive_row(level, idx)) return idx;
        }
        return -1;
    }

    void scroll_row_into_view(MenuLevel& level, int index) {
        if (level.max_scroll <= 0 || index < 0 || static_cast<size_t>(index) >= level.rows.size()) return;
        const auto& row = level.rows[static_cast<size_t>(index)];
        const int view_h = std::max(1, level.height - (kMenuBorderPx + dip(kMenuPadYDip)) * 2);
        int next = level.scroll;
        if (row.top < next) next = row.top;
        else if (row.top + row.height > next + view_h) next = row.top + row.height - view_h;
        next = std::clamp(next, 0, level.max_scroll);
        if (next != level.scroll) {
            level.scroll = next;
            if (level.hwnd) ::InvalidateRect(level.hwnd, nullptr, FALSE);
            level.accessibility.structure_changed();
        }
    }

    void set_level_scroll(MenuLevel& level, int next_scroll) {
        const int clamped = std::clamp(next_scroll, 0, level.max_scroll);
        if (clamped == level.scroll) return;
        level.scroll = clamped;
        if (level.hwnd) ::InvalidateRect(level.hwnd, nullptr, FALSE);
        level.accessibility.structure_changed();
    }

    void set_active_item(size_t depth, int index, bool notify_focus) {
        if (depth >= levels.size() || !levels[depth]) return;
        auto& level = *levels[depth];
        if (index >= 0 && !is_interactive_row(level, index)) index = -1;
        if (level.active_item == index) return;
        level.active_item = index;
        if (index >= 0) scroll_row_into_view(level, index);
        if (level.hwnd) ::InvalidateRect(level.hwnd, nullptr, FALSE);
        if (notify_focus && level.hwnd && ::GetFocus() == level.hwnd) {
            if (level.active_item >= 0) {
                level.accessibility.focus_changed({kMenuItemAxKind, {}, level.active_item});
            } else {
                level.accessibility.focus_changed({});
            }
        }
    }

    std::unique_ptr<MenuLevel> build_level(std::span<const StockContextMenuItem> items,
                                           std::wstring_view accessible_name) {
        auto level = std::make_unique<MenuLevel>();
        level->accessible_name = std::wstring(accessible_name);
        level->rows.reserve(items.size());

        const int item_h = std::max(1, dip(kMenuItemHeightDip));
        const int divider_h = std::max(1, dip(kMenuDividerPadYDip) * 2 + 1);
        const int pad_x = dip(kMenuPadXDip);
        const int icon_size = dip(kMenuIconSizeDip);
        const int icon_gap = dip(kMenuIconGapDip);
        const int chevron_size = dip(kMenuChevronSizeDip);
        const int shortcut_gap = dip(kMenuShortcutGapDip);

        int y = 0;
        for (const auto& src : items) {
            RowEntry entry{};
            entry.item = src;
            entry.divider = is_divider_item(src);
            entry.top = y;
            entry.height = entry.divider ? divider_h : item_h;
            if (!entry.divider) {
                entry.parsed = parse_menu_label(src.label);
                if (!src.icon.empty() || src.checked) {
                    level->has_leading_icon_col = true;
                }
            }
            y += entry.height;
            level->rows.push_back(std::move(entry));
        }
        level->content_height = y;

        int max_row_w = 0;
        if (HDC dc = ::CreateCompatibleDC(nullptr)) {
            for (const auto& row : level->rows) {
                if (row.divider) continue;
                int row_w = pad_x * 2;
                if (level->has_leading_icon_col) row_w += icon_size + icon_gap;
                if (!row.parsed.display.empty()) {
                    const HGDIOBJ old = ::SelectObject(dc, font);
                    SIZE sz{};
                    ::GetTextExtentPoint32W(
                        dc, row.parsed.display.c_str(),
                        static_cast<int>(row.parsed.display.size()), &sz
                    );
                    ::SelectObject(dc, old);
                    row_w += static_cast<int>(sz.cx);
                }
                if (!row.item.children.empty()) {
                    row_w += shortcut_gap + chevron_size;
                } else if (!row.item.shortcut.empty()) {
                    const HGDIOBJ old = ::SelectObject(dc, shortcut_font);
                    SIZE sz{};
                    ::GetTextExtentPoint32W(
                        dc, row.item.shortcut.c_str(),
                        static_cast<int>(row.item.shortcut.size()), &sz
                    );
                    ::SelectObject(dc, old);
                    row_w += shortcut_gap + static_cast<int>(sz.cx);
                } else if (row.item.checked && !row.item.icon.empty()) {
                    row_w += shortcut_gap + chevron_size;
                }
                max_row_w = std::max(max_row_w, row_w);
            }
            ::DeleteDC(dc);
        }

        const int pad_y = dip(kMenuPadYDip);
        level->width = std::max(dip(kMenuMinWidthDip), max_row_w + kMenuBorderPx * 2);
        level->height = level->content_height + (kMenuBorderPx + pad_y) * 2;
        return level;
    }

    RECT visible_level_bounds(const MenuLevel& level) const noexcept {
        RECT bounds = client_rect(level.hwnd);
        if (level.hover_attached) {
            RECT host = client_rect(root_owner);
            ::MapWindowPoints(root_owner, level.hwnd, reinterpret_cast<LPPOINT>(&host), 2);
            ::IntersectRect(&bounds, &bounds, &host);
        }
        return bounds;
    }

    void bind_level_accessibility(size_t depth) {
        if (depth >= levels.size() || !levels[depth] || !levels[depth]->hwnd) return;
        MenuLevel* level_ptr = levels[depth].get();
        accessibility::Callbacks cb{};
        cb.describe = [this, depth](const accessibility::Key& key) -> std::optional<accessibility::Element> {
            if (depth >= levels.size() || !levels[depth]) return std::nullopt;
            const auto& lvl = *levels[depth];
            const bool vis = shown && lvl.hwnd && ::IsWindowVisible(lvl.hwnd) != FALSE;
            accessibility::Element el{};
            el.offscreen = !vis;
            if (key.kind == 0u) {
                el.type = UIA_MenuControlTypeId;
                el.name = lvl.accessible_name;
                el.automation_id = depth == 0u ? L"StockContextMenu" : L"StockContextSubmenu";
                el.bounds = visible_level_bounds(lvl);
                el.offscreen |= lvl.hover_attached && ::IsRectEmpty(&el.bounds);
                el.focusable = vis;
                el.focused = vis && ::GetFocus() == lvl.hwnd && lvl.active_item < 0;
                return el;
            }
            if (key.kind == kMenuItemAxKind && key.part >= 0
                && static_cast<size_t>(key.part) < lvl.rows.size()) {
                const auto& row = lvl.rows[static_cast<size_t>(key.part)];
                if (row.divider) return std::nullopt;
                const RECT r = row_client_rect(lvl, static_cast<size_t>(key.part));
                RECT clip{
                    kMenuBorderPx, list_content_top(),
                    std::max(kMenuBorderPx, lvl.width - kMenuBorderPx),
                    std::max(list_content_top(), lvl.height - kMenuBorderPx - dip(kMenuPadYDip))
                };
                if (lvl.hover_attached) {
                    const RECT visible = visible_level_bounds(lvl);
                    ::IntersectRect(&clip, &clip, &visible);
                }
                el.offscreen = !vis || !::IntersectRect(&el.bounds, &r, &clip);
                el.type = UIA_MenuItemControlTypeId;
                el.name = row.parsed.display;
                el.accelerator = row.item.shortcut;
                el.automation_id = row.item.command != 0u
                    ? (L"MenuItem." + std::to_wstring(row.item.command))
                    : (L"Submenu." + std::to_wstring(key.part));
                el.enabled = row.item.enabled;
                el.focusable = vis && row.item.enabled;
                el.focused = vis && ::GetFocus() == lvl.hwnd && lvl.active_item == key.part;
                el.patterns = accessibility::Invoke;
                if (!row.item.children.empty()) {
                    el.patterns |= accessibility::ExpandCollapse;
                    el.expanded = (lvl.open_child_index == key.part);
                } else if (row.item.checked) {
                    el.patterns |= accessibility::Toggle;
                    el.toggled = true;
                }
                return el;
            }
            return std::nullopt;
        };
        cb.children = [this, depth](const accessibility::Key& key) {
            std::vector<accessibility::Key> out;
            if (key.kind != 0u || depth >= levels.size() || !levels[depth]) return out;
            const auto& lvl = *levels[depth];
            if (!shown || !lvl.hwnd || !::IsWindowVisible(lvl.hwnd)) return out;
            for (size_t i = 0; i < lvl.rows.size(); ++i) {
                if (!lvl.rows[i].divider) {
                    out.push_back({kMenuItemAxKind, {}, static_cast<int>(i)});
                }
            }
            return out;
        };
        cb.hit = [this, depth](POINT pt) -> std::optional<accessibility::Key> {
            if (depth >= levels.size() || !levels[depth]) return std::nullopt;
            if (levels[depth]->hover_attached) {
                const RECT visible = visible_level_bounds(*levels[depth]);
                if (!::PtInRect(&visible, pt)) return std::nullopt;
            }
            const int idx = item_at(*levels[depth], pt);
            if (idx >= 0) return accessibility::Key{kMenuItemAxKind, {}, idx};
            return accessibility::Key{};
        };
        cb.focus = [this, depth]() -> std::optional<accessibility::Key> {
            if (depth >= levels.size() || !levels[depth]) return std::nullopt;
            const auto& lvl = *levels[depth];
            if (!shown || !lvl.hwnd || ::GetFocus() != lvl.hwnd) return std::nullopt;
            if (lvl.active_item >= 0) return accessibility::Key{kMenuItemAxKind, {}, lvl.active_item};
            return accessibility::Key{};
        };
        cb.act = [this, depth](const accessibility::Key& key, const accessibility::Action& action) {
            if (!visible() || depth >= levels.size() || !levels[depth]) return;
            auto& lvl = *levels[depth];
            if (key.kind == 0u) {
                if (action.command == accessibility::Command::Focus && lvl.hwnd) ::SetFocus(lvl.hwnd);
                return;
            }
            if (key.kind != kMenuItemAxKind || !is_interactive_row(lvl, key.part)) return;
            switch (action.command) {
                case accessibility::Command::Focus:
                    if (lvl.hwnd) ::SetFocus(lvl.hwnd);
                    set_active_item(depth, key.part, true);
                    break;
                case accessibility::Command::Expand:
                    if (!lvl.rows[static_cast<size_t>(key.part)].item.children.empty()) {
                        open_submenu(depth, key.part, true);
                    }
                    break;
                case accessibility::Command::Collapse:
                    if (lvl.open_child_index == key.part) {
                        close_levels_from(depth + 1u);
                        if (lvl.hwnd) ::SetFocus(lvl.hwnd);
                    }
                    break;
                case accessibility::Command::Invoke:
                case accessibility::Command::Toggle:
                    activate_item(depth, key.part);
                    break;
                default:
                    break;
            }
        };
        level_ptr->accessibility.bind(level_ptr->hwnd, std::move(cb));
    }

    bool spawn_level_window(size_t depth, std::unique_ptr<MenuLevel> level,
                            POINT desired_screen, const RECT* parent_screen_rect,
                            bool focus_new_level, bool select_first_item) {
        if (!root_owner || !::IsWindow(root_owner) || !level || level->rows.empty()) return false;
        const RECT owner_client = client_rect(root_owner);
        const int owner_w = static_cast<int>(owner_client.right - owner_client.left);
        const int owner_h = static_cast<int>(owner_client.bottom - owner_client.top);
        if (owner_w <= 0 || owner_h <= 0) return false;

        POINT client_origin = desired_screen;
        // The stock hover child is attached to the Reset row and clipped by the editor viewport.
        if (!level->hover_attached) {
            const RECT clamp = compute_clamp_rect(root_owner, desired_screen,
                std::min(level->width, owner_w), std::min(level->height, owner_h));
            const int clamp_w = std::max(1, static_cast<int>(clamp.right - clamp.left));
            const int clamp_h = std::max(1, static_cast<int>(clamp.bottom - clamp.top));
            level->width = std::min({level->width, owner_w, clamp_w});
            const int natural_h = level->height;
            level->height = std::min({level->height, owner_h, clamp_h});
            level->max_scroll = std::max(0, natural_h - level->height);

            if (parent_screen_rect) {
                // Deliberate submenu invocation keeps the rows reachable at the right edge.
                if (client_origin.x + level->width > clamp.right) {
                    client_origin.x = parent_screen_rect->left - level->width + kMenuBorderPx;
                }
            } else {
                if (client_origin.x + level->width > clamp.right) client_origin.x -= level->width;
                if (client_origin.y + level->height > clamp.bottom) client_origin.y -= level->height;
            }
            client_origin.x = std::clamp(client_origin.x, clamp.left, std::max(clamp.left, clamp.right - level->width));
            client_origin.y = std::clamp(client_origin.y, clamp.top, std::max(clamp.top, clamp.bottom - level->height));
        }
        ::ScreenToClient(root_owner, &client_origin);
        if (!level->hover_attached) {
            client_origin.x = std::clamp<LONG>(client_origin.x, 0, std::max<LONG>(0, owner_w - level->width));
            client_origin.y = std::clamp<LONG>(client_origin.y, 0, std::max<LONG>(0, owner_h - level->height));
        }

        auto tag = std::make_unique<LevelWindowTag>(LevelWindowTag{this, depth});
        HWND hwnd = ::CreateWindowExW(
            0, kMenuWindowClass, level->accessible_name.c_str(),
            WS_CHILD | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
            client_origin.x, client_origin.y, level->width, level->height,
            root_owner, nullptr, instance, tag.get()
        );
        if (!hwnd) return false;

        const int radius = std::max(2, dip(kMenuRadiusDip));
        if (HRGN rgn = ::CreateRoundRectRgn(0, 0, level->width + 1, level->height + 1, radius * 2, radius * 2)) {
            if (!::SetWindowRgn(hwnd, rgn, TRUE)) {
                ::DeleteObject(rgn);
            }
        }

        level->hwnd = hwnd;
        level->active_item = select_first_item ? find_first_enabled(*level) : -1;

        levels.push_back(std::move(level));
        tags.push_back(std::move(tag));
        bind_level_accessibility(depth);

        shown = true;
        ::SetWindowPos(
            hwnd, HWND_TOP,
            client_origin.x, client_origin.y, levels[depth]->width, levels[depth]->height,
            focus_new_level ? SWP_SHOWWINDOW : (SWP_SHOWWINDOW | SWP_NOACTIVATE)
        );
        if (focus_new_level) {
            ::SetFocus(hwnd);
        }
        ::InvalidateRect(hwnd, nullptr, FALSE);
        levels[depth]->accessibility.structure_changed();
        if (focus_new_level && ::GetFocus() == hwnd) {
            if (levels[depth]->active_item >= 0) {
                levels[depth]->accessibility.focus_changed({kMenuItemAxKind, {}, levels[depth]->active_item});
            } else {
                levels[depth]->accessibility.focus_changed({});
            }
        }
        return true;
    }

    bool show(POINT anchor_screen, std::span<const StockContextMenuItem> items,
              bool opened_by_keyboard, std::wstring_view accessible_name, bool highlight_first_on_pointer_open) {
        if (!root_owner || !::IsWindow(root_owner) || !::IsWindowVisible(root_owner) || ::IsIconic(root_owner)
            || !anchor_owner || !::IsWindow(anchor_owner) || !::IsWindowVisible(anchor_owner)
            || !::IsWindowEnabled(anchor_owner) || items.empty()) {
            return false;
        }

        // Dismiss any other open StockContextMenu cleanly before opening this one.
        if (active_menu && active_menu != this) {
            active_menu->dismiss(false);
        }
        if (visible()) dismiss(false);

        auto root = build_level(items, accessible_name);
        if (!root || root->rows.empty()) return false;

        initial_root_rect = owner_screen_client_rect(root_owner);
        initial_anchor_rect = window_screen_rect(anchor_owner);
        keyboard_nav = opened_by_keyboard;
        active_menu = this;
        const bool select_first = opened_by_keyboard || highlight_first_on_pointer_open;
        if (!spawn_level_window(0u, std::move(root), anchor_screen, nullptr, true, select_first)) {
            if (active_menu == this) active_menu = nullptr;
            return false;
        }
        return true;
    }

    bool open_submenu(size_t parent_depth, int item_index, bool focus_submenu) {
        if (!visible() || parent_depth >= levels.size() || parent_depth + 1u >= kMaxSubmenuDepth) return false;
        auto& parent = *levels[parent_depth];
        if (!is_interactive_row(parent, item_index)) return false;
        const auto& row = parent.rows[static_cast<size_t>(item_index)];
        if (row.item.children.empty()) return false;
        const bool hover_attached = !focus_submenu && row.item.submenu_style == StockContextSubmenuStyle::HoverAttached;

        if (parent.open_child_index == item_index && parent_depth + 1u < levels.size()
            && (!focus_submenu || !has_hover_attached_child(parent_depth))) {
            if (focus_submenu && levels[parent_depth + 1u]->hwnd) {
                auto& sub = *levels[parent_depth + 1u];
                if (sub.active_item < 0) sub.active_item = find_first_enabled(sub);
                ::SetFocus(sub.hwnd);
                ::InvalidateRect(sub.hwnd, nullptr, FALSE);
                if (sub.active_item >= 0) {
                    sub.accessibility.focus_changed({kMenuItemAxKind, {}, sub.active_item});
                }
            }
            return true;
        }

        close_levels_from(parent_depth + 1u);
        auto child = build_level(row.item.children, row.parsed.display);
        if (!child || child->rows.empty()) return false;
        child->hover_attached = hover_attached;

        RECT parent_screen = client_rect(parent.hwnd);
        ::MapWindowPoints(parent.hwnd, nullptr, reinterpret_cast<LPPOINT>(&parent_screen), 2);
        RECT row_screen = row_client_rect(parent, static_cast<size_t>(item_index));
        ::MapWindowPoints(parent.hwnd, nullptr, reinterpret_cast<LPPOINT>(&row_screen), 2);

        const POINT desired{
            parent_screen.right - kMenuBorderPx,
            row_screen.top - dip(kMenuPadYDip) - kMenuBorderPx
        };
        if (!spawn_level_window(parent_depth + 1u, std::move(child), desired, &parent_screen,
                                focus_submenu, focus_submenu)) {
            return false;
        }
        parent.open_child_index = item_index;
        parent.pending_open_index = -1;
        ::InvalidateRect(parent.hwnd, nullptr, FALSE);
        parent.accessibility.structure_changed();
        return true;
    }

    void dismiss(bool restore_focus) {
        if (closing || (!shown && levels.empty())) return;
        closing = true;
        shown = false;
        if (active_menu == this) active_menu = nullptr;
        close_levels_from(0u);
        closing = false;

        if (callbacks.on_dismissed) {
            callbacks.on_dismissed(restore_focus);
        }
    }

    void activate_item(size_t depth, int index) {
        if (!visible() || depth >= levels.size() || !levels[depth]) return;
        auto& lvl = *levels[depth];
        if (!is_interactive_row(lvl, index)) return;
        const auto& row = lvl.rows[static_cast<size_t>(index)];
        if (!row.item.children.empty()) {
            open_submenu(depth, index, true);
            return;
        }
        const UINT cmd = row.item.command;
        if (cmd == 0u) return;

        // Close all menu windows BEFORE dispatching callback so reentrancy is safe.
        closing = true;
        shown = false;
        if (active_menu == this) active_menu = nullptr;
        close_levels_from(0u);
        closing = false;

        if (callbacks.on_command) {
            callbacks.on_command(cmd);
        }
    }

    // -----------------------------------------------------------------------
    // Painting (Single Shared Chakra MenuList Renderer)
    // -----------------------------------------------------------------------

    void paint_menu_icon(HDC dc, std::string_view icon_name, const RECT& r, COLORREF color) {
        if (icon_name.empty()) return;
        const std::string_view canonical = canonical_menu_icon_name(icon_name);
        const auto mask = resolve_ui_icon_mask(icon_masks, canonical);
        if (!mask.empty() && icon_painter.paint(dc, mask, r, color)) return;
        paint_fallback_menu_icon(dc, icon_name, r, color, scale);
    }

    void paint_level(size_t depth, HWND hwnd) {
        PAINTSTRUCT ps{};
        const HDC target = ::BeginPaint(hwnd, &ps);
        RECT area{};
        ::GetClientRect(hwnd, &area);
        if (target && area.right > 0 && area.bottom > 0 && depth < levels.size() && levels[depth]) {
            auto& lvl = *levels[depth];
            const HDC dc = lvl.buffer.update(target, static_cast<int>(area.right), static_cast<int>(area.bottom));
            const int radius = std::max(2, dip(kMenuRadiusDip));
            fill_rect_color(dc, area, theme.menu_bg);

            const int pad_x = dip(kMenuPadXDip);
            const int pad_y = dip(kMenuPadYDip);
            const int icon_size = dip(kMenuIconSizeDip);
            const int icon_gap = dip(kMenuIconGapDip);
            const int chevron_size = dip(kMenuChevronSizeDip);
            const int shortcut_gap = dip(kMenuShortcutGapDip);

            const COLORREF shortcut_fg = blend_color(theme.menu_fg, theme.menu_bg, 0.42f);
            const COLORREF divider_color = blend_color(theme.menu_border, theme.menu_bg, 0.25f);
            HIGHCONTRASTW contrast{};
            contrast.cbSize = sizeof(contrast);
            const bool high_contrast = !theme.is_light
                && ::SystemParametersInfoW(SPI_GETHIGHCONTRAST, contrast.cbSize, &contrast, 0)
                && (contrast.dwFlags & HCF_HIGHCONTRASTON) != 0;
            const bool inherits_dark_ink = !theme.is_light && !high_contrast;
            const COLORREF ink = inherits_dark_ink ? theme.body_ink : theme.menu_fg;
            const float ink_opacity = inherits_dark_ink ? 0.92f : 1.0f;

            const int clip_top = kMenuBorderPx + pad_y;
            const int clip_bottom = std::max(clip_top, static_cast<int>(area.bottom) - kMenuBorderPx - pad_y);
            const int saved = ::SaveDC(dc);
            ::IntersectClipRect(dc, kMenuBorderPx, clip_top,
                                std::max(kMenuBorderPx, static_cast<int>(area.right) - kMenuBorderPx),
                                clip_bottom);

            ::SetBkMode(dc, TRANSPARENT);
            const bool level_has_focus = (::GetFocus() == hwnd);

            for (size_t i = 0; i < lvl.rows.size(); ++i) {
                const auto& row = lvl.rows[i];
                const RECT r = row_client_rect(lvl, i);
                if (r.bottom <= clip_top) continue;
                if (r.top >= clip_bottom) break;

                if (row.divider) {
                    const LONG mid_y = (r.top + r.bottom) / 2;
                    fill_rect_color(dc, {kMenuBorderPx, mid_y, area.right - kMenuBorderPx, mid_y + 1}, divider_color);
                    continue;
                }

                const int idx = static_cast<int>(i);
                const bool is_active = (lvl.active_item == idx);
                const bool is_open_parent = (lvl.open_child_index == idx);
                const bool highlighted = row.item.enabled && (is_active || is_open_parent);
                const COLORREF row_bg = highlighted ? theme.menu_hover_bg : theme.menu_bg;
                if (highlighted) {
                    fill_rect_color(dc, r, row_bg);
                    if (is_active && keyboard_nav && level_has_focus) {
                        RECT focus = r;
                        ::InflateRect(&focus, -std::max(1, dip(2)), -std::max(1, dip(2)));
                        ::DrawFocusRect(dc, &focus);
                    }
                }

                const float opacity = ink_opacity * (row.item.enabled ? 1.0f : 0.4f);
                const COLORREF fg = blend_color(ink, row_bg, 1.0f - opacity);
                int text_left = kMenuBorderPx + pad_x;
                if (lvl.has_leading_icon_col) {
                    const int icon_y = static_cast<int>((r.top + r.bottom - icon_size) / 2);
                    const RECT icon_rc{text_left, icon_y, text_left + icon_size, icon_y + icon_size};
                    if (!row.item.icon.empty()) {
                        paint_menu_icon(dc, row.item.icon, icon_rc, fg);
                    } else if (row.item.checked) {
                        paint_menu_icon(dc, "BsCheck", icon_rc, fg);
                    }
                    text_left += icon_size + icon_gap;
                }

                int text_right = static_cast<int>(r.right) - pad_x;
                if (!row.item.children.empty()) {
                    const int cy = static_cast<int>((r.top + r.bottom - chevron_size) / 2);
                    const RECT chev_rc{text_right - chevron_size, cy, text_right, cy + chevron_size};
                    paint_menu_icon(dc, "ChevronRightIcon", chev_rc, fg);
                    text_right = static_cast<int>(chev_rc.left) - shortcut_gap / 2;
                } else if (!row.item.shortcut.empty()) {
                    const HGDIOBJ old_sf = ::SelectObject(dc, shortcut_font);
                    SIZE sz{};
                    ::GetTextExtentPoint32W(
                        dc, row.item.shortcut.c_str(),
                        static_cast<int>(row.item.shortcut.size()), &sz
                    );
                    const int sc_left = std::max(text_left, text_right - static_cast<int>(sz.cx));
                    RECT sc_rc{sc_left, r.top, text_right, r.bottom};
                    ::SetTextColor(dc, row.item.enabled ? shortcut_fg : fg);
                    ::DrawTextW(
                        dc, row.item.shortcut.c_str(), static_cast<int>(row.item.shortcut.size()), &sc_rc,
                        DT_RIGHT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX
                    );
                    ::SelectObject(dc, old_sf);
                    text_right = sc_left - shortcut_gap / 2;
                } else if (row.item.checked && !row.item.icon.empty()) {
                    const int cy = static_cast<int>((r.top + r.bottom - chevron_size) / 2);
                    const RECT chk_rc{text_right - chevron_size, cy, text_right, cy + chevron_size};
                    paint_menu_icon(dc, "BsCheck", chk_rc, fg);
                    text_right = static_cast<int>(chk_rc.left) - shortcut_gap / 2;
                }

                if (text_right > text_left && !row.parsed.display.empty()) {
                    const HGDIOBJ old_f = ::SelectObject(dc, font);
                    ::SetTextColor(dc, fg);
                    RECT text_rc{text_left, r.top, text_right, r.bottom};
                    const std::wstring_view draw_str = (keyboard_nav && row.parsed.mnemonic != L'\0')
                        ? std::wstring_view(row.item.label)
                        : std::wstring_view(row.parsed.display);
                    const UINT flags = DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS
                        | ((keyboard_nav && row.parsed.mnemonic != L'\0') ? 0u : DT_NOPREFIX);
                    ::DrawTextW(dc, draw_str.data(), static_cast<int>(draw_str.size()), &text_rc, flags);
                    ::SelectObject(dc, old_f);
                }
            }

            if (saved != 0) ::RestoreDC(dc, saved);

            // Crisp 1px rounded outer border matching Chakra MenuList borderColor.
            const HGDIOBJ old_brush = ::SelectObject(dc, ::GetStockObject(HOLLOW_BRUSH));
            const HGDIOBJ old_pen = ::SelectObject(dc, ::GetStockObject(DC_PEN));
            ::SetDCPenColor(dc, theme.menu_border);
            ::RoundRect(dc, 0, 0, area.right, area.bottom, radius * 2, radius * 2);
            ::SelectObject(dc, old_pen);
            ::SelectObject(dc, old_brush);

            if (dc != target) {
                ::BitBlt(
                    target, ps.rcPaint.left, ps.rcPaint.top,
                    ps.rcPaint.right - ps.rcPaint.left, ps.rcPaint.bottom - ps.rcPaint.top,
                    dc, ps.rcPaint.left, ps.rcPaint.top, SRCCOPY
                );
            }
        }
        ::EndPaint(hwnd, &ps);
    }

    // -----------------------------------------------------------------------
    // Mouse & Window Procedure per Level
    // -----------------------------------------------------------------------

    LRESULT handle_level_message(size_t depth, HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (depth < levels.size() && levels[depth]) {
            if (const auto handled = levels[depth]->accessibility.message(msg, wp, lp)) {
                return *handled;
            }
        }
        switch (msg) {
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT:
                paint_level(depth, hwnd);
                return 0;
            case WM_SETCURSOR:
                if (LOWORD(lp) == HTCLIENT && depth < levels.size() && levels[depth]) {
                    POINT pt{};
                    if (::GetCursorPos(&pt) && ::ScreenToClient(hwnd, &pt)) {
                        // The old interface's items are buttons (pointer, "not allowed" when disabled); a
                        // submenu parent is a link without a button role, which keeps the arrow.
                        const int hit = item_at(*levels[depth], pt);
                        if (hit >= 0) {
                            const auto& item = levels[depth]->rows[static_cast<size_t>(hit)].item;
                            ::SetCursor(::LoadCursorW(nullptr, !item.children.empty() ? IDC_ARROW
                                : item.enabled ? IDC_HAND : IDC_NO));
                            return TRUE;
                        }
                    }
                }
                break;
            case WM_MOUSEMOVE: {
                if (depth >= levels.size() || !levels[depth]) return 0;
                // Cancel any pending close timer on parent levels since pointer is inside a child level.
                for (size_t d = 0; d < depth; ++d) {
                    if (levels[d] && levels[d]->hwnd) {
                        ::KillTimer(levels[d]->hwnd, kTimerSubmenuClose);
                    }
                }
                auto& lvl = *levels[depth];
                if (::GetFocus() != hwnd) {
                    ::SetFocus(hwnd);
                }
                const POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                const int hit = item_at(lvl, pt);
                if (has_hover_attached_child(depth) && hit != lvl.open_child_index) {
                    POINT screen = pt;
                    if (::ClientToScreen(hwnd, &screen)) close_hover_child_outside(depth, screen);
                }
                if (keyboard_nav && hit >= 0) {
                    keyboard_nav = false;
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                }
                if (is_interactive_row(lvl, hit)) {
                    set_active_item(depth, hit, true);
                    const auto& row = lvl.rows[static_cast<size_t>(hit)];
                    if (!row.item.children.empty()) {
                        ::KillTimer(hwnd, kTimerSubmenuClose);
                        if (row.item.submenu_style == StockContextSubmenuStyle::HoverAttached) {
                            open_submenu(depth, hit, false);
                        } else if (lvl.open_child_index != hit && lvl.pending_open_index != hit) {
                            lvl.pending_open_index = hit;
                            ::SetTimer(hwnd, kTimerSubmenuOpen, kSubmenuOpenDelayMs, nullptr);
                        }
                    } else {
                        lvl.pending_open_index = -1;
                        ::KillTimer(hwnd, kTimerSubmenuOpen);
                        if (lvl.open_child_index >= 0 && !has_hover_attached_child(depth)) {
                            ::SetTimer(hwnd, kTimerSubmenuClose, kSubmenuCloseDelayMs, nullptr);
                        }
                    }
                } else {
                    lvl.pending_open_index = -1;
                    ::KillTimer(hwnd, kTimerSubmenuOpen);
                    if (lvl.open_child_index >= 0 && !has_hover_attached_child(depth)) {
                        ::SetTimer(hwnd, kTimerSubmenuClose, kSubmenuCloseDelayMs, nullptr);
                    } else if (lvl.open_child_index < 0) {
                        set_active_item(depth, -1, false);
                    }
                }
                TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd, 0};
                ::TrackMouseEvent(&tme);
                return 0;
            }
            case WM_MOUSELEAVE:
                if (depth < levels.size() && levels[depth]) {
                    auto& lvl = *levels[depth];
                    lvl.pending_open_index = -1;
                    ::KillTimer(hwnd, kTimerSubmenuOpen);
                    const bool leaving_attached_child = lvl.hover_attached && depth > 0u;
                    if (leaving_attached_child || has_hover_attached_child(depth)) {
                        POINT screen{};
                        if (::GetCursorPos(&screen)) {
                            close_hover_child_outside(leaving_attached_child ? depth - 1u : depth, screen);
                        }
                    }
                }
                return 0;
            case WM_TIMER:
                if (depth < levels.size() && levels[depth]) {
                    auto& lvl = *levels[depth];
                    if (wp == kTimerSubmenuOpen) {
                        ::KillTimer(hwnd, kTimerSubmenuOpen);
                        const int target = std::exchange(lvl.pending_open_index, -1);
                        if (target >= 0 && lvl.active_item == target) {
                            open_submenu(depth, target, false);
                        }
                        return 0;
                    }
                    if (wp == kTimerSubmenuClose) {
                        ::KillTimer(hwnd, kTimerSubmenuClose);
                        if (lvl.open_child_index >= 0 && lvl.active_item != lvl.open_child_index) {
                            // Keep submenu open if cursor moved into any descendant submenu window.
                            POINT cur{};
                            bool over_child = false;
                            if (::GetCursorPos(&cur)) {
                                for (size_t d = depth + 1u; d < levels.size(); ++d) {
                                    if (levels[d] && levels[d]->hwnd) {
                                        RECT rc{};
                                        if (::GetWindowRect(levels[d]->hwnd, &rc) && ::PtInRect(&rc, cur)) {
                                            over_child = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (!over_child) {
                                close_levels_from(depth + 1u);
                            }
                        }
                        return 0;
                    }
                }
                return 0;
            case WM_MOUSEWHEEL:
                if (depth < levels.size() && levels[depth] && levels[depth]->max_scroll > 0) {
                    set_level_scroll(
                        *levels[depth],
                        levels[depth]->scroll - GET_WHEEL_DELTA_WPARAM(wp) * dip(kMenuItemHeightDip) / WHEEL_DELTA
                    );
                    return 0;
                }
                return 0;
            case WM_LBUTTONDOWN: {
                if (depth >= levels.size() || !levels[depth]) return 0;
                auto& lvl = *levels[depth];
                const POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                const int hit = item_at(lvl, pt);
                if (is_interactive_row(lvl, hit)) {
                    lvl.pressed_item = hit;
                    set_active_item(depth, hit, true);
                    if (!lvl.rows[static_cast<size_t>(hit)].item.children.empty()) {
                        const bool hover_attached = lvl.rows[static_cast<size_t>(hit)].item.submenu_style
                            == StockContextSubmenuStyle::HoverAttached;
                        lvl.pressed_item = -1;
                        if (hover_attached && ::GetFocus() != hwnd) ::SetFocus(hwnd);
                        open_submenu(depth, hit, !hover_attached);
                    } else {
                        ::SetCapture(hwnd);
                    }
                }
                return 0;
            }
            case WM_LBUTTONUP: {
                if (depth >= levels.size() || !levels[depth]) return 0;
                const int pressed = std::exchange(levels[depth]->pressed_item, -1);
                if (::GetCapture() == hwnd) ::ReleaseCapture();
                const POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (pressed >= 0 && pressed == item_at(*levels[depth], pt)) {
                    activate_item(depth, pressed);
                }
                return 0;
            }
            case WM_CAPTURECHANGED:
                if (depth < levels.size() && levels[depth]) {
                    levels[depth]->pressed_item = -1;
                }
                return 0;
            case WM_SETFOCUS:
                if (visible() && depth < levels.size() && levels[depth]) {
                    auto& lvl = *levels[depth];
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                    if (lvl.active_item >= 0) {
                        lvl.accessibility.focus_changed({kMenuItemAxKind, {}, lvl.active_item});
                    } else {
                        lvl.accessibility.focus_changed({});
                    }
                }
                return 0;
            case WM_KILLFOCUS:
                if (visible()) {
                    const HWND next_focus = reinterpret_cast<HWND>(wp);
                    if (!owns_window(next_focus)) {
                        ::PostMessageW(hwnd, kWmMenuCheckFocus, 0, 0);
                    }
                }
                return 0;
            case kWmMenuCheckFocus:
                if (visible() && (!anchor_valid() || !owns_window(::GetFocus()))) {
                    dismiss(false);
                }
                return 0;
            case WM_NCDESTROY: {
                const bool unexpected_root_destroy = !closing && depth == 0u && shown;
                if (depth < levels.size() && levels[depth] && levels[depth]->hwnd == hwnd) {
                    levels[depth]->accessibility.close();
                    levels[depth]->hwnd = nullptr;
                }
                ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                if (unexpected_root_destroy) {
                    closing = true;
                    shown = false;
                    if (active_menu == this) active_menu = nullptr;
                    close_levels_from(0u);
                    closing = false;
                    if (callbacks.on_dismissed) {
                        callbacks.on_dismissed(false);
                    }
                }
                break;
            }
            default:
                break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    // -----------------------------------------------------------------------
    // Keyboard Navigation, Submenus & Stock Access Keys / Typeahead
    // -----------------------------------------------------------------------

    size_t focused_depth() const noexcept {
        if (const auto d = depth_for_hwnd(::GetFocus())) return *d;
        return levels.empty() ? 0u : (levels.size() - 1u);
    }

    bool handle_character_access(size_t depth, wchar_t raw_ch) {
        if (depth >= levels.size() || !levels[depth]) return false;
        if (raw_ch < 0x20 || std::iswspace(static_cast<wint_t>(raw_ch))) return false;
        const wchar_t target = fold_char(raw_ch);
        auto& lvl = *levels[depth];
        const int count = static_cast<int>(lvl.rows.size());
        if (count == 0) return false;

        // 1. Explicit '&' mnemonic match (if any item specifies one).
        int first_mnemonic = -1;
        int next_mnemonic = -1;
        int mnemonic_matches = 0;
        for (int i = 0; i < count; ++i) {
            if (!is_interactive_row(lvl, i)) continue;
            if (lvl.rows[static_cast<size_t>(i)].parsed.mnemonic == target) {
                ++mnemonic_matches;
                if (first_mnemonic < 0) first_mnemonic = i;
                if (lvl.active_item >= 0 && i > lvl.active_item && next_mnemonic < 0) next_mnemonic = i;
            }
        }
        if (mnemonic_matches > 0) {
            const int chosen = next_mnemonic >= 0 ? next_mnemonic : first_mnemonic;
            keyboard_nav = true;
            set_active_item(depth, chosen, true);
            if (mnemonic_matches == 1) {
                activate_item(depth, chosen);
            }
            return true;
        }

        // 2. Stock Chakra / ARIA first-letter typeahead (cycles through matching enabled items).
        const int start = lvl.active_item >= 0 ? (lvl.active_item + 1) % count : 0;
        for (int offset = 0; offset < count; ++offset) {
            const int i = (start + offset) % count;
            if (!is_interactive_row(lvl, i)) continue;
            if (lvl.rows[static_cast<size_t>(i)].parsed.leading_char == target) {
                keyboard_nav = true;
                set_active_item(depth, i, true);
                if (lvl.hwnd) ::InvalidateRect(lvl.hwnd, nullptr, FALSE);
                return true;
            }
        }
        return false;
    }

    bool translate_message(const MSG& msg) {
        if (!visible()) return false;
        if (!anchor_valid()) {
            dismiss(false);
            return false;
        }

        switch (msg.message) {
            case WM_LBUTTONDOWN:
            case WM_LBUTTONDBLCLK:
            case WM_RBUTTONDOWN:
            case WM_RBUTTONDBLCLK:
            case WM_MBUTTONDOWN:
            case WM_MBUTTONDBLCLK:
            case WM_XBUTTONDOWN:
            case WM_NCLBUTTONDOWN:
            case WM_NCLBUTTONDBLCLK:
            case WM_NCRBUTTONDOWN:
            case WM_NCMBUTTONDOWN:
            case WM_NCXBUTTONDOWN:
                if (!owns_window(msg.hwnd)) {
                    dismiss(false);
                }
                return false;
            case WM_MOUSEWHEEL:
                if (const auto d = depth_for_hwnd(msg.hwnd)) {
                    if (levels[*d]->max_scroll > 0) {
                        set_level_scroll(
                            *levels[*d],
                            levels[*d]->scroll - GET_WHEEL_DELTA_WPARAM(msg.wParam) * dip(kMenuItemHeightDip) / WHEEL_DELTA
                        );
                    }
                    return true;
                }
                dismiss(false);
                return true;
            case WM_SYSKEYDOWN:
                if (msg.wParam == VK_MENU || msg.wParam == VK_F10) {
                    dismiss(false);
                }
                return false;
            case WM_CHAR:
                if (owns_window(msg.hwnd)) {
                    const size_t d = focused_depth();
                    handle_character_access(d, static_cast<wchar_t>(msg.wParam));
                    return true;
                }
                return false;
            case WM_KEYDOWN:
                break;
            default:
                return false;
        }

        if (!owns_window(msg.hwnd) && msg.hwnd != root_owner
            && !(root_owner && ::IsChild(root_owner, msg.hwnd))) {
            return false;
        }

        const bool alt = (::GetKeyState(VK_MENU) & 0x8000) != 0;
        const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
        if (alt) {
            dismiss(false);
            return false;
        }
        if (ctrl) return true;

        const size_t d = focused_depth();
        if (d >= levels.size() || !levels[d]) return true;
        auto& lvl = *levels[d];

        switch (msg.wParam) {
            case VK_ESCAPE:
            case VK_TAB:
                dismiss(true);
                return true;
            case VK_DOWN: {
                keyboard_nav = true;
                const int next = find_next_enabled(lvl, lvl.active_item, 1);
                if (next >= 0) {
                    if (lvl.open_child_index >= 0 && lvl.open_child_index != next) {
                        close_levels_from(d + 1u);
                    }
                    set_active_item(d, next, true);
                    if (lvl.hwnd) ::InvalidateRect(lvl.hwnd, nullptr, FALSE);
                }
                return true;
            }
            case VK_UP: {
                keyboard_nav = true;
                const int prev = find_next_enabled(lvl, lvl.active_item, -1);
                if (prev >= 0) {
                    if (lvl.open_child_index >= 0 && lvl.open_child_index != prev) {
                        close_levels_from(d + 1u);
                    }
                    set_active_item(d, prev, true);
                    if (lvl.hwnd) ::InvalidateRect(lvl.hwnd, nullptr, FALSE);
                }
                return true;
            }
            case VK_HOME:
            case VK_PRIOR: {
                keyboard_nav = true;
                const int first = find_first_enabled(lvl);
                if (first >= 0) {
                    if (lvl.open_child_index >= 0 && lvl.open_child_index != first) {
                        close_levels_from(d + 1u);
                    }
                    set_active_item(d, first, true);
                    if (lvl.hwnd) ::InvalidateRect(lvl.hwnd, nullptr, FALSE);
                }
                return true;
            }
            case VK_END:
            case VK_NEXT: {
                keyboard_nav = true;
                const int last = find_last_enabled(lvl);
                if (last >= 0) {
                    if (lvl.open_child_index >= 0 && lvl.open_child_index != last) {
                        close_levels_from(d + 1u);
                    }
                    set_active_item(d, last, true);
                    if (lvl.hwnd) ::InvalidateRect(lvl.hwnd, nullptr, FALSE);
                }
                return true;
            }
            case VK_RIGHT:
                keyboard_nav = true;
                if (is_interactive_row(lvl, lvl.active_item)
                    && !lvl.rows[static_cast<size_t>(lvl.active_item)].item.children.empty()) {
                    open_submenu(d, lvl.active_item, true);
                }
                return true;
            case VK_LEFT:
                keyboard_nav = true;
                if (d > 0u) {
                    const int parent_item = levels[d - 1u]->open_child_index;
                    close_levels_from(d);
                    auto& parent = *levels[d - 1u];
                    if (parent.hwnd) {
                        ::SetFocus(parent.hwnd);
                        if (parent_item >= 0) set_active_item(d - 1u, parent_item, true);
                        ::InvalidateRect(parent.hwnd, nullptr, FALSE);
                        if (parent.active_item >= 0) {
                            parent.accessibility.focus_changed({kMenuItemAxKind, {}, parent.active_item});
                        }
                    }
                }
                return true;
            case VK_RETURN:
            case VK_SPACE:
                if (is_interactive_row(lvl, lvl.active_item)) {
                    activate_item(d, lvl.active_item);
                }
                return true;
            default: {
                // Allow printable characters to translate into WM_CHAR for access keys / typeahead
                // while preventing stray shortcuts from leaking to the background canvas.
                if (owns_window(msg.hwnd)) {
                    MSG copy = msg;
                    ::TranslateMessage(&copy);
                } else {
                    const UINT ch = ::MapVirtualKeyW(static_cast<UINT>(msg.wParam), MAPVK_VK_TO_CHAR);
                    if (ch != 0u && (ch & 0x80000000u) == 0u) {
                        handle_character_access(d, static_cast<wchar_t>(ch & 0xFFFFu));
                    }
                }
                return true;
            }
        }
    }
};

StockContextMenu::StockContextMenu() : impl_(std::make_unique<Impl>()) {}
StockContextMenu::~StockContextMenu() = default;

bool StockContextMenu::create(HWND owner, HINSTANCE instance, std::span<const uint8_t> icon_masks,
                              bool has_open_sans, Callbacks callbacks) {
    return impl_->create(owner, instance, icon_masks, has_open_sans, std::move(callbacks));
}

void StockContextMenu::destroy() noexcept { impl_->destroy(); }

void StockContextMenu::set_theme(const EditorShellTheme& theme) {
    if (impl_->theme == theme) return;
    impl_->theme = theme;
    for (const auto& lvl : impl_->levels) {
        if (lvl && lvl->hwnd && ::IsWindowVisible(lvl->hwnd)) {
            ::InvalidateRect(lvl->hwnd, nullptr, FALSE);
        }
    }
}

void StockContextMenu::set_scale(float scale) {
    const float next = sanitize_scale(scale);
    if (impl_->scale == next) return;
    impl_->scale = next;
    if (impl_->visible()) impl_->dismiss(false);
    impl_->recreate_fonts();
}

bool StockContextMenu::show(POINT anchor_screen, std::span<const StockContextMenuItem> items,
                            bool opened_by_keyboard, std::wstring_view accessible_name,
                            bool highlight_first_on_pointer_open) {
    return impl_->show(anchor_screen, items, opened_by_keyboard, accessible_name, highlight_first_on_pointer_open);
}

void StockContextMenu::dismiss(bool restore_focus) { impl_->dismiss(restore_focus); }
bool StockContextMenu::visible() const noexcept { return impl_->visible(); }
bool StockContextMenu::anchor_valid() const noexcept { return impl_->anchor_valid(); }
bool StockContextMenu::owns_window(HWND hwnd) const noexcept { return impl_->owns_window(hwnd); }
bool StockContextMenu::translate_message(const MSG& message) { return impl_->translate_message(message); }

UINT track_stock_context_menu(
    HWND owner,
    HINSTANCE instance,
    POINT screen,
    float ui_scale,
    const EditorShellTheme& theme,
    std::span<const StockContextMenuItem> items,
    bool opened_by_keyboard
) {
    if (!owner || !::IsWindow(owner) || !::IsWindowVisible(owner) || !::IsWindowEnabled(owner)
        || items.empty() || g_in_modal_track) {
        return 0u;
    }

    HWND root_owner = ::GetAncestor(owner, GA_ROOT);
    if (!root_owner || !::IsWindow(root_owner)) root_owner = owner;
    if (!::IsWindowVisible(root_owner) || ::IsIconic(root_owner)) return 0u;

    // Release any lingering pointer capture before opening the menu.
    if (::GetCapture() != nullptr) ::ReleaseCapture();

    const HWND previous_focus = ::GetFocus();
    const bool was_active = (::GetActiveWindow() == root_owner);

    struct ModalTrackGuard {
        HWND root = nullptr;
        bool active = false;
        bool sent_enter_loop = false;

        void exit() noexcept {
            if (active) {
                active = false;
                g_in_modal_track = false;
            }
            if (sent_enter_loop) {
                sent_enter_loop = false;
                if (root && ::IsWindow(root)) {
                    ::SendMessageW(root, WM_EXITMENULOOP, TRUE, 0);
                }
            }
        }

        ~ModalTrackGuard() { exit(); }
    } guard{root_owner, true, false};
    g_in_modal_track = true;

    // Notify host of shortcut menu loop (dismisses tooltips/footer popups and keeps Vulkan painting live).
    ::SendMessageW(root_owner, WM_ENTERMENULOOP, TRUE, 0);
    guard.sent_enter_loop = true;

    if (!::IsWindow(owner) || !::IsWindowVisible(owner) || !::IsWindowEnabled(owner)
        || !::IsWindow(root_owner) || !::IsWindowVisible(root_owner) || ::IsIconic(root_owner)) {
        return 0u;
    }

    UINT chosen = 0u;
    bool command_picked = false;
    bool want_restore_focus = false;
    bool done = false;
    StockContextMenu::Callbacks callbacks{};
    callbacks.on_command = [&](UINT cmd) {
        chosen = cmd;
        command_picked = true;
        done = true;
    };
    callbacks.on_dismissed = [&](bool restore_focus) {
        want_restore_focus = restore_focus;
        done = true;
    };

    StockContextMenu menu;
    const HINSTANCE inst = instance ? instance : ::GetModuleHandleW(nullptr);
    const bool has_open_sans = detect_open_sans_loaded();
    if (!menu.create(owner, inst, {}, has_open_sans, std::move(callbacks))) {
        return 0u;
    }
    menu.set_theme(theme);
    menu.set_scale(ui_scale);

    const bool highlight_first_on_pointer_open = std::ranges::none_of(items, [](const auto& item) {
        return item.submenu_style == StockContextSubmenuStyle::HoverAttached;
    });
    if (!menu.show(screen, items, opened_by_keyboard, L"Context menu", highlight_first_on_pointer_open)) {
        menu.destroy();
        return 0u;
    }

    std::optional<MSG> pass_through_msg;
    MSG msg{};
    while (!done && menu.visible()) {
        if (!menu.anchor_valid() || (was_active && ::GetActiveWindow() != root_owner)) {
            break;
        }

        const BOOL gm = ::GetMessageW(&msg, nullptr, 0, 0);
        if (gm <= 0) {
            if (gm == 0) ::PostQuitMessage(static_cast<int>(msg.wParam));
            break;
        }

        const bool inside = menu.owns_window(msg.hwnd);
        if (!menu.anchor_valid() || (was_active && ::GetActiveWindow() != root_owner)) {
            if (!inside) pass_through_msg = msg;
            break;
        }

        const bool is_outside_pointer_down = !inside
            && (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK
                || msg.message == WM_RBUTTONDOWN || msg.message == WM_RBUTTONDBLCLK
                || msg.message == WM_MBUTTONDOWN || msg.message == WM_MBUTTONDBLCLK
                || msg.message == WM_XBUTTONDOWN
                || msg.message == WM_NCLBUTTONDOWN || msg.message == WM_NCLBUTTONDBLCLK
                || msg.message == WM_NCRBUTTONDOWN || msg.message == WM_NCMBUTTONDOWN
                || msg.message == WM_NCXBUTTONDOWN);
        const bool is_outside_menu_key = !inside
            && msg.message == WM_SYSKEYDOWN && (msg.wParam == VK_MENU || msg.wParam == VK_F10);
        const bool is_lifecycle_exit =
            (msg.message == WM_ACTIVATEAPP && msg.wParam == FALSE)
            || msg.message == WM_CANCELMODE
            || msg.message == WM_CLOSE
            || msg.message == WM_SYSCOMMAND;

        if (is_outside_pointer_down || is_outside_menu_key || is_lifecycle_exit) {
            // Dismiss FIRST, exit modal state, then dispatch in exact original sequence so
            // outside clicks pass through cleanly (matching stock ContextMenuContext) with no
            // unmatched button-up or out-of-order re-queued messages.
            pass_through_msg = msg;
            break;
        }

        if (menu.translate_message(msg)) {
            continue;
        }
        ::TranslateMessage(&msg);
        ::DispatchMessageW(&msg);
    }

    const bool menu_held_focus = menu.owns_window(::GetFocus());
    menu.destroy();
    guard.exit();

    auto restore_host_focus = [&]() noexcept {
        if (!::IsWindow(root_owner) || ::GetActiveWindow() != root_owner) return;
        if (previous_focus && ::IsWindow(previous_focus)
            && ::IsWindowVisible(previous_focus) && ::IsWindowEnabled(previous_focus)) {
            ::SetFocus(previous_focus);
        } else if (::GetFocus() == nullptr && ::IsWindowVisible(root_owner) && ::IsWindowEnabled(root_owner)) {
            ::SetFocus(root_owner);
        }
    };

    if (pass_through_msg) {
        if (pass_through_msg->hwnd == nullptr || ::IsWindow(pass_through_msg->hwnd)) {
            ::TranslateMessage(&*pass_through_msg);
            ::DispatchMessageW(&*pass_through_msg);
        }
        // Only restore focus if the pass-through message did not claim focus and left focus NULL.
        if (menu_held_focus && ::GetFocus() == nullptr) {
            restore_host_focus();
        }
        return 0u;
    }

    if (command_picked || want_restore_focus || menu_held_focus || ::GetFocus() == nullptr) {
        restore_host_focus();
    }
    return chosen;
}

} // namespace cn::app
