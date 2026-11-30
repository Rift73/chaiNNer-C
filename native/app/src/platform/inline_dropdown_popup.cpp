#include "platform/inline_dropdown_popup.hpp"

#include "core/i18n.hpp"
#include "platform/edit_cue.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/editor_shell.hpp"
#include "platform/pane_scroll_tick.hpp"
#include "platform/simple_select_type_ahead.hpp"
#include "platform/stock_commands.hpp"
#include "platform/windows_wheel_delta.hpp"
#include "render/inline_node_fields.hpp"

#include <commctrl.h>
#include <windowsx.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>

namespace cn::app {
namespace {

constexpr wchar_t kWindowClass[] = L"ChaiNNerCInlineOptions";
constexpr wchar_t kClosingListProperty[] = L"ChaiNNerCClosingListOptions";
constexpr UINT kWmSelectAnchorChanged = WM_APP + 1;
constexpr UINT kWmListLostActivation = WM_APP + 2;
constexpr UINT_PTR kHintTimer = 1;
constexpr UINT_PTR kListMotionTimer = 2;
constexpr UINT_PTR kListMotionSubclass = 2;
constexpr UINT_PTR kSelectAccessibilitySubclass = 1u;
constexpr uint32_t kSelectOptionKind = 1u;
constexpr int kPopupWidthDip = 320;
constexpr int kListHeightLimitDip = 320;
constexpr int kPopupGutterDip = 8;
constexpr int kListCornerRadiusDip = 6;
constexpr int kListPaddingDip = 4;
constexpr int kListTextPaddingDip = 8;
constexpr int kListScrollWidthDip = 9;
constexpr int kSearchHeightDip = 32;
constexpr int kOptionHeightDip = 25;
constexpr int kGroupHeightDip = 22;
constexpr int kOptionLineHeightDip = 21;
constexpr int kGroupLineHeightDip = 18;
constexpr UINT kListTextFormat = DT_WORDBREAK | DT_NOPREFIX;
constexpr int kDividerMarginsDip = 8;
constexpr int kListBoxMaxItemHeight = 255;
constexpr int kSelectVisibleRows = 20;
// The internal Chromium picker specifies these in its own pixels, before monitor-DIP rounding.
constexpr int kSelectBorder = 1;
constexpr int kSelectTrailingPadding = 2;
constexpr float kListEnterMs = 150.0f;

namespace motion = editor_modal_motion;

const std::wstring& select_separator() {
    static const std::wstring label(30, L'\u23af');
    return label;
}

COLORREF blend(COLORREF base, COLORREF ink, float opacity) noexcept {
    const auto channel = [opacity](BYTE back, BYTE front) {
        return static_cast<BYTE>(std::lround(back + (front - back) * opacity));
    };
    return RGB(channel(GetRValue(base), GetRValue(ink)), channel(GetGValue(base), GetGValue(ink)),
        channel(GetBValue(base), GetBValue(ink)));
}

bool set_window_region(HWND window, HRGN region) noexcept {
    if (::SetWindowRgn(window, region, FALSE)) return true;
    if (region) ::DeleteObject(region);
    return false;
}

void fill_rounded(HDC dc, const RECT& bounds, int radius, COLORREF color) {
    if (::IsRectEmpty(&bounds)) return;
    const auto old_brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const auto old_pen = ::SelectObject(dc, ::GetStockObject(NULL_PEN));
    ::SetDCBrushColor(dc, color);
    if (radius > 0) {
        ::RoundRect(dc, bounds.left, bounds.top, bounds.right, bounds.bottom, radius * 2, radius * 2);
    } else {
        ::Rectangle(dc, bounds.left, bounds.top, bounds.right, bounds.bottom);
    }
    ::SelectObject(dc, old_pen);
    ::SelectObject(dc, old_brush);
}

std::wstring to_wide(std::string_view value) {
    if (value.empty() || value.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return {};
    const int count = static_cast<int>(value.size());
    const int length = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), count, nullptr, 0);
    if (!length) return {};
    std::wstring result(static_cast<size_t>(length), L'\0');
    ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), count, result.data(), length);
    return result;
}

std::wstring lowercase(std::wstring_view text) {
    if (text.empty()) return {};
    const int count = static_cast<int>(text.size());
    const int length = ::LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE,
        text.data(), count, nullptr, 0, nullptr, nullptr, 0);
    if (!length) return std::wstring(text);
    std::wstring lower(static_cast<size_t>(length), L'\0');
    ::LCMapStringEx(LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE,
        text.data(), count, lower.data(), length, nullptr, nullptr, 0);
    return lower;
}

bool is_space(wchar_t ch) {
    WORD type = 0;
    return ::GetStringTypeW(CT_CTYPE1, &ch, 1, &type) && (type & C1_SPACE) != 0;
}

std::vector<std::wstring_view> split_terms(std::wstring_view query) {
    std::vector<std::wstring_view> terms;
    size_t at = 0;
    while (at < query.size()) {
        if (is_space(query[at])) { ++at; continue; }
        const size_t first = at;
        while (at < query.size() && !is_space(query[at])) ++at;
        terms.push_back(query.substr(first, at - first));
    }
    return terms;
}

struct Item {
    std::wstring label;
    std::wstring search;
    std::string hint;
    JsonValue value;
    bool is_group = false;
    bool enabled = true;
    bool selected = false;
};

struct Popup {
    enum class Lifetime { Preparing, Open, Closing, Detached };

    Popup(HWND owner, const QueryInlinePopupPlacement& placement, bool simple_select,
          const InlineSelectUpdate& select_update, PlainSelectPopupStyle style,
          EditorShell* shell = nullptr, const SchemaCatalog* catalog = nullptr,
          const I18nTranslator* translator = nullptr, std::function<bool(HWND)> extra_owner_target = {})
        : owner(owner), placement(&placement), simple_select(simple_select), select_update(&select_update), style(style),
          font_face(style.font_face ? style.font_face : L"Segoe UI"),
          shell(shell), catalog(catalog), extra_owner_target(std::move(extra_owner_target)),
          search_placeholder(translator ? to_wide(translator->translate("inputs.dropdown.search", "Search...")) : L"Search..."),
          no_matching_options(translator
              ? to_wide(translator->translate("inputs.dropdown.noMatchingOptions", "No matching options."))
              : L"No matching options.") { this->style.font_face = font_face.c_str(); }
    ~Popup() {
        destroy();
        if (font) ::DeleteObject(font);
        if (bold) ::DeleteObject(bold);
        if (group_font) ::DeleteObject(group_font);
        if (search_font) ::DeleteObject(search_font);
        if (background) ::DeleteObject(background);
        if (focus_background) ::DeleteObject(focus_background);
    }

    HWND owner;
    const QueryInlinePopupPlacement* placement;
    const bool simple_select;
    const InlineSelectUpdate* select_update;
    PlainSelectPopupStyle style;
    const std::wstring font_face;
    std::optional<ListDropdownIdentity> identity;
    EditorShell* shell;
    const SchemaCatalog* catalog;
    std::function<bool(HWND)> extra_owner_target;
    std::wstring search_placeholder;
    std::wstring no_matching_options;
    std::vector<Item> items;
    std::vector<size_t> visible;
    std::vector<int> row_ends;
    std::vector<int> resting_row_ends;
    std::vector<int> gutter_row_ends;
    std::optional<size_t> highlight;
    std::optional<size_t> hover;
    std::optional<size_t> pressed;
    // Blink records keyboard choices as provisional. Hover changes only the open list's selection.
    std::optional<size_t> keyboard_selection;
    SimpleSelectTypeAhead select_type_ahead;
    accessibility::Window list_accessibility;
    std::optional<size_t> accessibility_focus;
    bool list_subclassed = false;
    std::optional<JsonValue> chosen;
    HWND window = nullptr;
    HWND list = nullptr;
    HWND search = nullptr;
    HFONT font = nullptr;
    HFONT bold = nullptr;
    HFONT group_font = nullptr;
    HFONT search_font = nullptr;
    COLORREF background_color = 0;
    COLORREF foreground = 0;
    COLORREF scroll_color = 0;
    COLORREF list_border_color = 0;
    HBRUSH background = nullptr;
    HBRUSH focus_background = nullptr;
    float css_scale = 1.0f;
    int search_height = 0;
    bool searchable = false;
    bool unavailable_registry_method = false;
    bool close_search_on_tab = false;
    bool reflowing = false;
    Lifetime lifetime = Lifetime::Preparing;
    bool motion_allowed = false;
    float opacity = 1.0f;
    std::optional<motion::Fade> fade;
    PaneScrollTick motion_tick;
    int list_font_px = 0;
    int group_font_px = 0;
    int search_font_px = 0;
    int measured_list_width = 0;
    bool list_overflows = false;
    RECT list_viewport{};
    RECT list_clip{};
    SIZE popup_region_size{};
    int popup_region_radius = 0;
    double list_scroll_css = 0.0;
    std::optional<int> scrollbar_grab;
    int select_leading_padding = 0;
    int select_text_width = 0;
    uint64_t hint_deadline = 0;
    std::optional<POINT> keyboard_hint_pointer;
    std::optional<size_t> outgoing_row;
    bool outgoing_choice_applied = false;

    bool closing() const noexcept { return lifetime == Lifetime::Closing || lifetime == Lifetime::Detached; }
    bool can_pick_outgoing() const noexcept {
        return lifetime == Lifetime::Detached && identity && !outgoing_choice_applied
            && ::GetActiveWindow() == owner && ::IsWindowEnabled(owner);
    }
    LRESULT outgoing_mouse_activation(LPARAM message) const noexcept {
        const bool left_button = HIWORD(message) == WM_LBUTTONDOWN || HIWORD(message) == WM_LBUTTONDBLCLK;
        return left_button && can_pick_outgoing() ? MA_NOACTIVATE : MA_NOACTIVATEANDEAT;
    }
    void notify_select(HWND popup, const JsonValue* value = nullptr) {
        if (select_update && *select_update) (*select_update)(popup, value);
    }
    bool is_light() const noexcept { return shell ? shell->theme().is_light : style.is_light; }
    // A plain Select's list is the light native list only in a light theme; a dark theme lists on its own background.
    bool white_select_list() const noexcept { return simple_select && is_light(); }
    int scale(int dip) const noexcept { return static_cast<int>(std::lround(dip * css_scale)); }
    static int list_border_px(float scale) noexcept { return std::max(1, static_cast<int>(scale)); }
    int displayed_list_border(float width = 1.0f) const noexcept {
        return list_border_px(css_scale * width);
    }
    int row_start(size_t row) const noexcept { return row > 0 ? row_ends[row - 1] : 0; }
    int row_height(size_t row) const noexcept {
        return row < row_ends.size() ? row_ends[row] - row_start(row)
            : std::clamp(scale(kOptionHeightDip), 1, kListBoxMaxItemHeight);
    }
    size_t row_at_offset(int y) const noexcept {
        return static_cast<size_t>(std::ranges::upper_bound(row_ends, y) - row_ends.begin());
    }
    HFONT create_font(int pixels, int weight, DWORD quality) const {
        return ::CreateFontW(-pixels, 0, 0, 0, weight, FALSE, FALSE, FALSE,
            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, quality,
            DEFAULT_PITCH, shell ? shell->body_font_face() : style.font_face);
    }
    HFONT create_option_font(int pixels, int weight) const {
        // The stock popover's composited option text has grayscale glyph coverage.
        return create_font(pixels, weight, simple_select ? CLEARTYPE_QUALITY : ANTIALIASED_QUALITY);
    }
    void measure_list_rows(int width, std::vector<int>& ends) const {
        // Measure at the resting width and font size. The opening/closing scale only projects these rows.
        const int option_pixels = std::max(1, scale(14));
        const int heading_pixels = std::max(1, scale(12));
        const bool borrow_option = font && bold && list_font_px == option_pixels;
        const bool borrow_heading = group_font && group_font_px == heading_pixels;
        const HFONT normal = borrow_option ? font : create_option_font(option_pixels, FW_NORMAL);
        const HFONT strong = borrow_option ? bold : create_option_font(option_pixels, FW_BOLD);
        const HFONT heading = borrow_heading ? group_font : create_option_font(heading_pixels, FW_BOLD);
        const HDC dc = ::GetDC(owner);
        const HGDIOBJ original = dc ? ::GetCurrentObject(dc, OBJ_FONT) : nullptr;
        const int text_width = std::max(1, width - 2 * (scale(kListPaddingDip) + scale(kListTextPaddingDip)));
        const auto extra_lines = [&](const std::wstring& label, HFONT face) {
            if (!dc || !face) return 0;
            ::SelectObject(dc, face);
            TEXTMETRICW metrics{};
            if (!::GetTextMetricsW(dc, &metrics) || metrics.tmHeight <= 0) return 0;
            RECT text{0, 0, text_width, 0};
            const int height = ::DrawTextW(dc, label.c_str(), -1, &text, kListTextFormat | DT_CALCRECT);
            return std::max(0, (height - 1) / static_cast<int>(metrics.tmHeight));
        };
        const size_t count = std::max(size_t{1}, visible.size());
        ends.clear();
        ends.reserve(count);
        // Round cumulative boundaries so half-pixel rows do not drift at fractional scale.
        int css_height = 0;
        int divider_pixels = 0;
        int natural_end = 0;
        int list_end = 0;
        const int border_pixels = list_border_px(css_scale);
        for (size_t row = 0; row < count; ++row) {
            const Item* item = visible.empty() ? nullptr : &items[visible[row]];
            if (!item || !item->is_group) {
                css_height += kOptionHeightDip + kOptionLineHeightDip
                    * extra_lines(item ? item->label : no_matching_options, item && item->selected ? strong : normal);
            } else if (!item->label.empty()) {
                css_height += kGroupHeightDip + kGroupLineHeightDip * extra_lines(item->label, heading);
            } else {
                css_height += kDividerMarginsDip;
                divider_pixels += border_pixels;
            }
            const int next_end = scale(css_height) + divider_pixels;
            list_end += std::clamp(next_end - natural_end, 1, kListBoxMaxItemHeight);
            ends.push_back(list_end);
            natural_end = next_end;
        }
        if (dc) {
            if (original) ::SelectObject(dc, original);
            ::ReleaseDC(owner, dc);
        }
        if (!borrow_option) {
            if (normal) ::DeleteObject(normal);
            if (strong) ::DeleteObject(strong);
        }
        if (!borrow_heading && heading) ::DeleteObject(heading);
    }
    void recreate_fonts() {
        const auto pixels = [&](float css) {
            return std::max(1, static_cast<int>(std::lround(css * css_scale)));
        };
        const int normal = pixels(simple_select ? style.option_font_css : 14.0f);
        if (simple_select || list_font_px != normal) {
            if (const HFONT next = create_option_font(normal, FW_NORMAL)) {
                if (list) ::SendMessageW(list, WM_SETFONT, reinterpret_cast<WPARAM>(next), FALSE);
                if (const HFONT old = std::exchange(font, next)) ::DeleteObject(old);
                list_font_px = normal;
            }
            if (const HFONT next = create_option_font(pixels(simple_select ? 15.4f : 14.0f), FW_BOLD)) {
                if (const HFONT old = std::exchange(bold, next)) ::DeleteObject(old);
            }
        }
        if (search && search_font_px != normal) {
            if (const HFONT next = create_font(normal, FW_NORMAL, CLEARTYPE_QUALITY)) {
                ::SendMessageW(search, WM_SETFONT, reinterpret_cast<WPARAM>(next), FALSE);
                if (const HFONT old = std::exchange(search_font, next)) ::DeleteObject(old);
                search_font_px = normal;
            }
        }
        const int group = pixels(simple_select ? 11.9f : 12.0f);
        if (simple_select || group_font_px != group) {
            if (const HFONT next = create_option_font(group, simple_select ? FW_NORMAL : FW_BOLD)) {
                if (const HFONT old = std::exchange(group_font, next)) ::DeleteObject(old);
                group_font_px = group;
            }
        }
    }
    HFONT select_row_font(const Item& row) const {
        return row.is_group ? (row.label.empty() ? group_font : bold) : font;
    }
    const std::wstring& select_row_label(const Item& row) const {
        return row.is_group && row.label.empty() ? select_separator() : row.label;
    }
    void measure_select_rows(float monitor_scale) {
        const int padding = static_cast<int>(std::lround(4 * monitor_scale)) * 2;
        const int minimum = std::max(24, static_cast<int>(std::lround(24 * monitor_scale)));
        HDC dc = ::GetDC(owner);
        HGDIOBJ original = dc ? ::GetCurrentObject(dc, OBJ_FONT) : nullptr;
        row_ends.clear();
        select_text_width = 0;
        int end = 0;
        for (const auto index : visible) {
            const auto& row = items[index];
            int height = minimum;
            if (dc) {
                if (const HFONT face = select_row_font(row)) ::SelectObject(dc, face);
                TEXTMETRICW metrics{};
                if (::GetTextMetricsW(dc, &metrics)) {
                    height = std::max(height, static_cast<int>(metrics.tmHeight + metrics.tmExternalLeading) + padding);
                }
                const auto& value = select_row_label(row);
                SIZE extent{};
                if (::GetTextExtentPoint32W(dc, value.data(), static_cast<int>(value.size()), &extent)) {
                    select_text_width = std::max(select_text_width, static_cast<int>(extent.cx));
                }
            }
            end += std::min(height, kListBoxMaxItemHeight);
            row_ends.push_back(end);
        }
        if (dc) {
            if (original) ::SelectObject(dc, original);
            ::ReleaseDC(owner, dc);
        }
    }
    std::optional<RECT> layout_select(const InlinePopupPlacement& current, const RECT& anchor) {
        if (visible.empty()) return std::nullopt;
        MONITORINFO monitor{};
        monitor.cbSize = sizeof(monitor);
        if (!::GetMonitorInfoW(::MonitorFromRect(&anchor, MONITOR_DEFAULTTONEAREST), &monitor)) return std::nullopt;
        const RECT& work = monitor.rcWork;
        const UINT window_dpi = ::GetDpiForWindow(owner);
        const UINT dpi = window_dpi != 0 ? window_dpi : USER_DEFAULT_SCREEN_DPI;
        const float monitor_scale = static_cast<float>(dpi) / 96.0f;
        select_leading_padding = static_cast<int>(std::lround(style.leading_padding_css * current.scale));
        if (!font || css_scale != current.scale) {
            css_scale = current.scale;
            recreate_fonts();
        }
        measure_select_rows(monitor_scale);

        const auto round_out = [monitor_scale](LONG pixels) -> LONG {
            return std::lround(std::ceil(static_cast<double>(pixels) / monitor_scale) * monitor_scale);
        };
        constexpr LONG frame = kSelectBorder * 2;
        const LONG intrinsic_height = round_out(row_ends[std::min<size_t>(visible.size(), kSelectVisibleRows) - 1] + frame);
        const LONG lower_edge = std::clamp(anchor.bottom, work.top, work.bottom);
        const LONG upper_edge = std::clamp(anchor.top, work.top, work.bottom);
        const LONG below = work.bottom - lower_edge;
        const LONG above = upper_edge - work.top;
        const bool place_above = below < intrinsic_height && above > below;
        const LONG height = std::min(intrinsic_height, place_above ? above : below);
        if (height <= frame) return std::nullopt;
        const LONG scrollbar = height - frame < row_ends.back() ? ::GetSystemMetricsForDpi(SM_CXVSCROLL, dpi) : 0;
        const LONG intrinsic_width = select_text_width + select_leading_padding + kSelectTrailingPadding + frame;
        const LONG width = std::min(work.right - work.left,
            round_out(std::max(anchor.right - anchor.left, intrinsic_width + scrollbar)));
        if (width <= frame) return std::nullopt;
        const bool align_trailing = anchor.left + width > work.right && anchor.right - width >= work.left;
        const LONG x = std::clamp(align_trailing ? anchor.right - width : anchor.left, work.left, work.right - width);
        const LONG y = place_above ? upper_edge - height : lower_edge;
        return RECT{x, y, x + width, y + height};
    }
    std::optional<RECT> layout(UINT zoom_command = 0) {
        if (!placement) return std::nullopt;
        const InlinePopupPlacement current = (*placement)(zoom_command);
        if (!current.field.valid()) return std::nullopt;
        const RECT anchor = inline_popup_screen_rect(owner, current.field);
        if (simple_select) return layout_select(current, anchor);
        const auto area = inline_popup_work_area(owner, anchor);
        RECT client{};
        if (!area || !::GetClientRect(owner, &client)) return std::nullopt;
        const auto px = [factor = current.scale](int dip) {
            return static_cast<int>(std::lround(dip * factor));
        };
        const int next_search_height = searchable ? px(kSearchHeightDip) : 0;
        const int border = 2 * list_border_px(current.scale);
        const LONG width = std::min<LONG>(px(kPopupWidthDip), area->right - area->left);
        const int client_width = static_cast<int>(width) - border;
        const int list_padding = 2 * px(kListPaddingDip);
        const int max_list_height = std::min({px(kListHeightLimitDip), static_cast<int>(client.bottom) / 2,
            static_cast<int>(area->bottom - area->top) - next_search_height - border});
        if (client_width <= 0 || max_list_height <= list_padding) return std::nullopt;
        if (css_scale != current.scale || measured_list_width != client_width) {
            resting_row_ends.clear();
            gutter_row_ends.clear();
            measured_list_width = client_width;
        }
        css_scale = current.scale;
        search_height = next_search_height;
        if (resting_row_ends.empty()) measure_list_rows(client_width, resting_row_ends);
        list_overflows = resting_row_ends.back() + list_padding > max_list_height;
        if (list_overflows && gutter_row_ends.empty()) {
            measure_list_rows(client_width - std::max(1, px(kListScrollWidthDip)), gutter_row_ends);
        }
        const auto& rows = list_overflows ? gutter_row_ends : resting_row_ends;
        const int height = search_height + std::min(max_list_height, rows.back() + list_padding) + border;
        const int gap = px(kPopupGutterDip);
        const LONG end_aligned = anchor.right - width;
        const bool align_end = anchor.left + width > area->right - gap && end_aligned >= area->left + gap;
        const LONG x = std::clamp(align_end ? end_aligned : anchor.left, area->left, area->right - width);
        const LONG below = anchor.bottom + gap;
        const LONG above = anchor.top - gap - height;
        const bool flip = below + height > area->bottom - gap && (above >= area->top + gap
            || anchor.top - area->top > area->bottom - anchor.bottom);
        const LONG y = std::clamp(flip ? above : below, area->top, area->bottom - height);
        return RECT{x, y, x + width, y + height};
    }
    void update_displayed_rows(bool update_list) {
        const auto& rows = list_overflows ? gutter_row_ends : resting_row_ends;
        row_ends.resize(rows.size());
        int old_start = 0;
        int start = 0;
        for (size_t row = 0; row < rows.size(); ++row) {
            const int old_end = row_ends[row];
            const int end = std::max(start + 1, rows[row]);
            row_ends[row] = end;
            if (update_list && end - start != old_end - old_start) {
                ::SendMessageW(list, LB_SETITEMHEIGHT, row, static_cast<LPARAM>(end - start));
            }
            old_start = old_end;
            start = end;
        }
    }
    void update_popup_region(const RECT& client) {
        const int radius = scale(kListCornerRadiusDip);
        if (popup_region_radius == radius && popup_region_size.cx == client.right
            && popup_region_size.cy == client.bottom) return;
        if (const HRGN region = ::CreateRoundRectRgn(0, 0, client.right + 1, client.bottom + 1, 2 * radius, 2 * radius)) {
            if (set_window_region(window, region)) {
                popup_region_size = {client.right, client.bottom};
                popup_region_radius = radius;
            }
        }
    }
    void arrange(const RECT& bounds, LRESULT select_top = -1) {
        if (!simple_select) {
            recreate_fonts();
            update_displayed_rows(list != nullptr);
        }
        ::SetWindowPos(window, nullptr, bounds.left, bounds.top, bounds.right - bounds.left,
            bounds.bottom - bounds.top, SWP_NOACTIVATE | SWP_NOZORDER);
        RECT client{};
        ::GetClientRect(window, &client);
        if (simple_select) {
            ::MoveWindow(list, kSelectBorder, kSelectBorder, client.right - kSelectBorder * 2,
                client.bottom - kSelectBorder * 2, TRUE);
            if (select_top >= 0) ::SendMessageW(list, LB_SETTOPINDEX, static_cast<WPARAM>(select_top), 0);
            return;
        }
        update_popup_region(client);
        const LONG border = displayed_list_border();
        const int head = search ? scale(kSearchHeightDip) : 0;
        list_viewport = {border, border + head, client.right - border, client.bottom - border};
        if (search) {
            const int text_height = scale(21);
            const LONG left = border + head;
            ::MoveWindow(search, left, border + (head - text_height) / 2,
                std::max(1L, list_viewport.right - left - scale(8)), text_height, TRUE);
        }
        position_scrolled_list();
        ::InvalidateRect(window, nullptr, TRUE);
    }
    bool enabled(size_t row) const {
        return row < visible.size() && items[visible[row]].enabled && !items[visible[row]].is_group;
    }
    // Invalidates the popup's own frame, leaving out the option list: an erase there would blank the
    // rows, which repaint only when the list itself is invalidated.
    void invalidate_frame() const noexcept {
        RECT client{};
        ::GetClientRect(window, &client);
        const HRGN frame = ::CreateRectRgnIndirect(&client);
        RECT rows{};
        if (frame && list && ::GetWindowRect(list, &rows)) {
            ::MapWindowPoints(nullptr, window, reinterpret_cast<POINT*>(&rows), 2);
            if (const HRGN cut = ::CreateRectRgnIndirect(&rows)) {
                ::CombineRgn(frame, frame, cut, RGN_DIFF);
                ::DeleteObject(cut);
            }
        }
        ::InvalidateRgn(window, frame, TRUE);
        if (frame) ::DeleteObject(frame);
    }
    void destroy() {
        close_select_accessibility();
        if (window) {
            if (::GetPropW(owner, kClosingListProperty) == window) ::RemovePropW(owner, kClosingListProperty);
            ::DestroyWindow(window);
        }
    }
    bool show_opacity(float value) {
        if (!window) return false;
        opacity = value;
        return motion::apply_opacity(window, value);
    }
    void settle_open() {
        motion_tick.stop();
        fade.reset();
        if (!window) return;
        opacity = 1.0f;
        if (!motion::restore_opacity(window)) destroy();
    }
    bool begin_fade(bool exiting, float from) {
        if (!motion_allowed || !motion::enabled() || !motion::set_layered(window, true)
            || !show_opacity(from) || !motion_tick.start(window, kListMotionTimer)) return false;
        fade = motion::Fade{motion::Clock::now(), opacity, exiting};
        return true;
    }
    void on_motion_timer() {
        if (!fade || !motion_tick.consume()) return;
        const auto sample = motion::sample(*fade, motion::Clock::now(), kListEnterMs);
        if (!sample.finished && show_opacity(sample.opacity) && motion_tick.request()) return;
        if (closing()) destroy();
        else settle_open();
    }
    void close() {
        if (closing()) return;
        if (simple_select || lifetime != Lifetime::Open) {
            destroy();
            return;
        }
        end_scrollbar_drag();
        hide_hint();
        pressed.reset();
        lifetime = Lifetime::Closing;
        if (opacity <= 0.0f || !begin_fade(true, opacity)) destroy();
    }
    bool detach(bool picked) {
        if (lifetime != Lifetime::Closing || !window || !fade) return false;
        if (const auto prior = static_cast<HWND>(::GetPropW(owner, kClosingListProperty)); prior && prior != window) {
            ::DestroyWindow(prior);
        }
        if (!::SetPropW(owner, kClosingListProperty, window)) return false;
        placement = nullptr;
        select_update = nullptr;
        extra_owner_target = {};
        shell = nullptr;
        catalog = nullptr;
        outgoing_choice_applied = picked;
        lifetime = Lifetime::Detached;
        return true;
    }
    void cancel() {
        if (simple_select && keyboard_selection) pick(keyboard_selection);
        close();
    }
    void reflow_for_zoom(UINT command) {
        hide_hint();
        hover.reset();
        pressed.reset();
        reflow_placement(command);
    }
    void reflow_placement(UINT command) {
        if (reflowing || closing() || !window || !list) return;
        reflowing = true;
        const float previous_scale = css_scale;
        const LRESULT top = simple_select ? ::SendMessageW(list, LB_GETTOPINDEX, 0, 0) : -1;
        if (const auto bounds = layout(command)) {
            const bool metrics_changed = css_scale != previous_scale;
            if (simple_select && metrics_changed) {
                for (size_t row = 0; row < row_ends.size(); ++row) {
                    ::SendMessageW(list, LB_SETITEMHEIGHT, row, row_height(row));
                }
            }
            RECT before{};
            if (!simple_select || command || metrics_changed || !::GetWindowRect(window, &before)
                || !::EqualRect(&before, &*bounds)) {
                arrange(*bounds, top);
            }
        } else {
            destroy();
        }
        reflowing = false;
    }
    void hide_hint() {
        if (hint_deadline && window) ::KillTimer(window, kHintTimer);
        hint_deadline = 0;
        keyboard_hint_pointer.reset();
        if (shell) shell->hide_input_hint();
    }
    void show_hint(std::optional<size_t> row) {
        hide_hint();
        if (!shell || !catalog || !row || *row >= visible.size()) return;
        const auto& item = items[visible[*row]];
        if (item.hint.empty()) return;
        RECT bounds{};
        if (!item_bounds(*row, bounds)) return;
        ::MapWindowPoints(list, nullptr, reinterpret_cast<POINT*>(&bounds), 2);
        shell->show_input_hint(bounds, item.hint, *catalog, false);
    }
    void on_hint_timer() {
        if (!hint_deadline || hint_deadline > ::GetTickCount64()) return;
        POINT cursor{};
        if (::GetCursorPos(&cursor) && ::WindowFromPoint(cursor) == list
            && ::ScreenToClient(list, &cursor) && row_at(cursor) == hover) {
            show_hint(hover);
        } else {
            hide_hint();
        }
    }
    bool item_bounds(size_t row, RECT& bounds) const {
        RECT client{};
        ::GetClientRect(list, &client);
        if (::SendMessageW(list, LB_GETITEMRECT, row, reinterpret_cast<LPARAM>(&bounds)) == LB_ERR) return false;
        if (!simple_select) {
            client.top = list_clip.top;
            bounds.left += scale(kListPaddingDip);
            bounds.right -= scale(kListPaddingDip);
        }
        return ::IntersectRect(&bounds, &bounds, &client) != FALSE;
    }
    std::optional<size_t> row_at(POINT point) const {
        const LRESULT top = ::SendMessageW(list, LB_GETTOPINDEX, 0, 0);
        if (top < 0 || static_cast<size_t>(top) >= visible.size()) return std::nullopt;
        const auto row = row_at_offset(row_start(static_cast<size_t>(top)) + point.y);
        RECT bounds{};
        return row < visible.size() && item_bounds(row, bounds) && ::PtInRect(&bounds, point)
            ? std::optional<size_t>{row} : std::nullopt;
    }
    std::optional<size_t> row_at(LPARAM point) const {
        return row_at(POINT{GET_X_LPARAM(point), GET_Y_LPARAM(point)});
    }
    void set_highlight(std::optional<size_t> row) {
        const auto previous = highlight;
        const bool changed = highlight != row;
        const bool notify = simple_select && changed && ::UiaClientsAreListening();
        const auto previous_focus = notify ? select_focus_key() : std::nullopt;
        highlight = row;
        if (changed && (row || accessibility_focus == previous)) accessibility_focus.reset();
        ::SendMessageW(list, LB_SETCURSEL, row.value_or(static_cast<size_t>(-1)), 0);
        if (!simple_select) {
            if (row) reveal_list_row(*row);
            position_scrolled_list();
        }
        ::InvalidateRect(list, nullptr, FALSE);
        if (notify) notify_select_highlight(previous_focus);
    }
    struct SelectScroll {
        bool scrollable = false;
        size_t top = 0;
        size_t max_top = 0;
        int view = 0;
        int max_offset = 0;
        double percent = -1.0;
        double view_size = 100.0;
    };
    static accessibility::Key select_row_key(size_t row) {
        return {kSelectOptionKind, {}, static_cast<int>(row)};
    }
    static std::optional<size_t> select_row_index(const accessibility::Key& key) noexcept {
        if (key.kind != kSelectOptionKind || !key.id.empty() || key.document != 0u
            || key.detail != -1 || key.part < 0) return std::nullopt;
        return static_cast<size_t>(key.part);
    }
    std::optional<accessibility::Key> select_focus_key() const {
        if (!simple_select || !window || !list || !::IsWindowVisible(list) || ::GetFocus() != list) return std::nullopt;
        if (::IsWindowEnabled(list)) {
            if (accessibility_focus && enabled(*accessibility_focus)) return select_row_key(*accessibility_focus);
            if (highlight && enabled(*highlight)) return select_row_key(*highlight);
        }
        return accessibility::Key{};
    }
    void notify_select_focus() {
        if (!simple_select || !::UiaClientsAreListening()) return;
        if (const auto key = select_focus_key()) list_accessibility.focus_changed(*key);
    }
    void notify_select_highlight(const std::optional<accessibility::Key>& previous_focus) {
        if (!simple_select || !list || !::IsWindowVisible(list) || !::UiaClientsAreListening()) return;
        list_accessibility.selection_changed(
            highlight && *highlight < visible.size() ? select_row_key(*highlight) : accessibility::Key{});
        const auto next_focus = select_focus_key();
        if (next_focus && next_focus != previous_focus) list_accessibility.focus_changed(*next_focus);
    }
    void ensure_select_row_visible(size_t row) {
        if (!list || row >= visible.size()) return;
        RECT bounds{};
        if (item_bounds(row, bounds)) return;
        const auto s = select_scroll();
        if (!s.scrollable) return;
        size_t target = s.top;
        if (row < s.top) {
            target = row;
        } else if (row_ends[row] > row_start(s.top) + s.view) {
            const auto it = std::ranges::lower_bound(row_ends, row_ends[row] - s.view);
            target = std::min(std::min(static_cast<size_t>(it - row_ends.begin()) + 1u, row), s.max_top);
        }
        if (target != s.top) {
            ::SendMessageW(list, LB_SETTOPINDEX, static_cast<WPARAM>(target), 0);
            ::InvalidateRect(list, nullptr, FALSE);
        }
    }
    SelectScroll select_scroll() const {
        SelectScroll s{};
        if (!list || visible.size() <= 1u || row_ends.size() != visible.size()) return s;
        RECT client{};
        if (!::GetClientRect(list, &client) || client.bottom <= client.top) return s;
        s.view = static_cast<int>(client.bottom - client.top);
        const int content = row_ends.back();
        if (content <= s.view) return s;
        const LRESULT top_res = ::SendMessageW(list, LB_GETTOPINDEX, 0, 0);
        s.top = top_res >= 0 && static_cast<size_t>(top_res) < row_ends.size()
            ? static_cast<size_t>(top_res) : 0u;
        const auto it = std::ranges::lower_bound(row_ends, content - s.view);
        s.max_top = std::max(s.top, std::min(static_cast<size_t>(it - row_ends.begin()) + 1u, row_ends.size() - 1u));
        s.max_offset = row_start(s.max_top);
        if (s.max_top == 0u || s.max_offset <= 0) return s;
        s.scrollable = true;
        s.view_size = std::clamp(100.0 * static_cast<double>(s.view) / static_cast<double>(content), 0.0, 100.0);
        s.percent = s.top >= s.max_top ? 100.0
            : std::clamp(100.0 * static_cast<double>(row_start(s.top)) / static_cast<double>(s.max_offset), 0.0, 100.0);
        return s;
    }
    int list_gutter() const noexcept {
        return !simple_select && list_overflows ? std::max(1, scale(kListScrollWidthDip)) : 0;
    }
    int list_view_height() const noexcept {
        return std::max(0L, list_viewport.bottom - list_viewport.top);
    }
    int list_content_height() const noexcept {
        return row_ends.empty() ? 0 : row_ends.back() + 2 * scale(kListPaddingDip);
    }
    int list_max_scroll() const noexcept {
        return std::max(0, list_content_height() - list_view_height());
    }
    double list_scroll_px() const noexcept {
        return std::clamp(list_scroll_css * css_scale, 0.0,
            static_cast<double>(list_max_scroll()));
    }
    void set_list_scroll(double position) noexcept {
        list_scroll_css = std::clamp(position, 0.0, static_cast<double>(list_max_scroll()))
            / static_cast<double>(css_scale);
    }
    RECT list_scrollbar_track() const {
        const int gutter = list_gutter();
        if (gutter == 0) return {};
        return {list_viewport.right - gutter, list_viewport.top, list_viewport.right, list_viewport.bottom};
    }
    RECT list_scrollbar_thumb(const RECT& track) const {
        const int range = list_max_scroll();
        if (range == 0 || ::IsRectEmpty(&track)) return {};
        const int height = static_cast<int>(track.bottom - track.top);
        const int total = list_content_height();
        const int thumb = std::clamp(static_cast<int>(std::lround(static_cast<double>(height) * height / total)),
            std::min(scale(20), height), height);
        const int offset = static_cast<int>(std::lround((height - thumb) * list_scroll_px() / range));
        return {track.left, track.top + offset, track.right, track.top + offset + thumb};
    }
    bool update_list_clip(const RECT& clip) {
        if (::EqualRect(&clip, &list_clip)) return true;
        const bool clipped = !::IsRectEmpty(&clip);
        const HRGN region = clipped ? ::CreateRectRgnIndirect(&clip) : nullptr;
        if ((clipped && !region) || !set_window_region(list, region)) return false;
        list_clip = clip;
        return true;
    }
    void position_scrolled_list() {
        if (!list || row_ends.empty() || ::IsRectEmpty(&list_viewport)) return;
        const int area_height = list_view_height();
        const int width = std::max(1L, list_viewport.right - list_viewport.left - list_gutter());
        const int offset = static_cast<int>(std::lround(list_scroll_px()));
        const int pad = scale(kListPaddingDip);
        const size_t row = std::min(row_at_offset(std::max(0, offset - pad)), row_ends.size() - 1u);
        const int first = row_start(row);
        int y = pad + first - offset;
        int height = std::min(row_ends.back() - first, area_height - y);
        // Win32 scrolls by rows. Let the first row extend above the viewport and clip it at the pixel offset.
        if (y < 0 && !update_list_clip({0, -y, width, height})) {
            y = 0;
            height = std::min(row_ends.back() - first, area_height);
        }
        if (::SetWindowPos(list, nullptr, list_viewport.left, list_viewport.top + y, width, std::max(0, height),
                SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOREDRAW)) {
            if (y >= 0) update_list_clip({});
            ::SendMessageW(list, LB_SETTOPINDEX, static_cast<WPARAM>(row), 0);
        }
        ::RedrawWindow(window, &list_viewport, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_ALLCHILDREN);
    }
    void reveal_list_row(size_t row) {
        if (row >= row_ends.size()) return;
        const int view = list_view_height();
        const int pad = scale(kListPaddingDip);
        const int top = row_start(row) + pad;
        const int bottom = row_ends[row] + pad;
        const int offset = static_cast<int>(std::lround(list_scroll_px()));
        const bool above = top < offset;
        const bool below = bottom > offset + view;
        // Stock scrollIntoView with block nearest retains the current offset if both or neither edge is clipped.
        if (above != below) {
            const bool fits = bottom - top <= view;
            set_list_scroll(above == fits ? top : bottom - view);
        }
    }
    size_t nearest_top(int y, size_t max_top) const {
        size_t target = std::min(row_at_offset(y), max_top);
        if (target < max_top && row_start(target + 1u) - y < y - row_start(target)) ++target;
        return target;
    }
    void scroll_list_to(double position) {
        const long before = std::lround(list_scroll_px());
        set_list_scroll(position);
        if (std::lround(list_scroll_px()) != before) position_scrolled_list();
    }
    void wheel_list(WPARAM keys) {
        if (!wheel_scrolls_vertical_pane(GET_KEYSTATE_WPARAM(keys)) || list_max_scroll() == 0) return;
        const auto delta = windows_wheel_delta(GET_WHEEL_DELTA_WPARAM(keys));
        if (delta.amount == 0.0) return;
        const auto dpi = ::GetDpiForWindow(window);
        const double unit = delta.by_page ? 0.875 * list_view_height() : (dpi ? dpi / 96.0 : 1.0);
        scroll_list_to(list_scroll_px() + delta.amount * unit);
    }
    bool begin_list_scrollbar(POINT point) {
        const RECT track = list_scrollbar_track();
        if (!::PtInRect(&track, point)) return false;
        const RECT thumb = list_scrollbar_thumb(track);
        if (::IsRectEmpty(&thumb)) return true;
        if (::PtInRect(&thumb, point)) {
            scrollbar_grab = point.y - thumb.top;
            ::SetCapture(window);
        } else {
            const int view = list_view_height();
            scroll_list_to(list_scroll_px() + (point.y < thumb.top ? -view : view));
        }
        return true;
    }
    void drag_list_scrollbar(POINT point) {
        const RECT track = list_scrollbar_track();
        const RECT thumb = list_scrollbar_thumb(track);
        const LONG travel = track.bottom - track.top - (thumb.bottom - thumb.top);
        if (scrollbar_grab && !::IsRectEmpty(&thumb) && travel > 0) {
            const double ratio = static_cast<double>(point.y - *scrollbar_grab - track.top) / travel;
            scroll_list_to(ratio * list_max_scroll());
        }
    }
    void end_scrollbar_drag() {
        if (scrollbar_grab && ::GetCapture() == window) ::ReleaseCapture();
        scrollbar_grab.reset();
    }
    void paint_list_scrollbar(HDC dc) const {
        const RECT track = list_scrollbar_track();
        const RECT thumb = list_scrollbar_thumb(track);
        const int radius = std::min(thumb.right - thumb.left, thumb.bottom - thumb.top) / 2;
        fill_rounded(dc, thumb, radius, scroll_color);
    }
    void scroll_select(const accessibility::Action& action) {
        const auto s = select_scroll();
        if (!s.scrollable) return;
        size_t target = s.top;
        if (action.command == accessibility::Command::ScrollTo) {
            const double clamped = std::clamp(action.amount, 0.0, 100.0);
            if (clamped <= 0.0) {
                target = 0u;
            } else if (clamped >= 100.0) {
                target = s.max_top;
            } else {
                const int target_y = static_cast<int>(std::lround(clamped * static_cast<double>(s.max_offset) / 100.0));
                target = nearest_top(target_y, s.max_top);
            }
        } else if (action.command == accessibility::Command::ScrollBy) {
            const bool forward = action.amount > 0.0;
            const bool large = std::abs(action.amount) > 1.0;
            if (!large) {
                target = forward ? std::min(s.top + 1u, s.max_top) : (s.top > 0u ? s.top - 1u : 0u);
            } else if (forward) {
                const int next_y = std::min(row_start(s.top) + s.view, s.max_offset);
                target = std::min(std::max(s.top + 1u, row_at_offset(next_y)), s.max_top);
            } else if (s.top > 0u) {
                const int prev_y = std::max(0, row_start(s.top) - s.view);
                target = std::min(s.top - 1u, row_at_offset(prev_y));
            }
        }
        if (target != s.top) {
            ::SendMessageW(list, LB_SETTOPINDEX, static_cast<WPARAM>(target), 0);
            ::InvalidateRect(list, nullptr, FALSE);
        }
    }
    static LRESULT CALLBACK select_list_proc(
        HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR context
    ) {
        auto* popup = reinterpret_cast<Popup*>(context);
        if (message == WM_NCDESTROY) {
            ::RemoveWindowSubclass(hwnd, select_list_proc, id);
            if (popup) {
                popup->list_subclassed = false;
                popup->list_accessibility.close();
                if (popup->list == hwnd) popup->list = nullptr;
            }
            return ::DefSubclassProc(hwnd, message, wparam, lparam);
        }
        if (popup) {
            if (const auto handled = popup->list_accessibility.message(message, wparam, lparam)) return *handled;
            if (message == WM_SETFOCUS) popup->notify_select_focus();
        }
        return ::DefSubclassProc(hwnd, message, wparam, lparam);
    }
    void bind_select_accessibility(std::wstring name) {
        if (!simple_select || !list) return;
        close_select_accessibility();
        list_subclassed = ::SetWindowSubclass(
            list, select_list_proc, kSelectAccessibilitySubclass, reinterpret_cast<DWORD_PTR>(this)) != FALSE;
        if (!list_subclassed) return;
        accessibility::Callbacks cb{};
        cb.describe = [this, name = std::move(name)](const accessibility::Key& key) -> std::optional<accessibility::Element> {
            if (!simple_select || !window || !list) return std::nullopt;
            const bool visible_now = ::IsWindowVisible(list) != FALSE;
            const bool list_enabled = ::IsWindowEnabled(list) != FALSE;
            accessibility::Element el{};
            if (key.kind == 0u) {
                RECT client{};
                const bool has_client = ::GetClientRect(list, &client) != FALSE && !::IsRectEmpty(&client);
                el.type = UIA_ListControlTypeId;
                el.name = name;
                el.automation_id = L"SimpleSelectList";
                el.bounds = has_client ? client : RECT{};
                el.patterns = accessibility::Selection;
                el.multi_select = false;
                el.enabled = list_enabled;
                el.offscreen = !visible_now || !has_client;
                el.focusable = visible_now && list_enabled;
                el.focused = select_focus_key() == key;
                if (const auto scroll = select_scroll(); scroll.scrollable) {
                    el.patterns |= accessibility::Scroll;
                    el.scroll_percent = scroll.percent;
                    el.scroll_view_size = scroll.view_size;
                }
                return el;
            }
            const auto row = select_row_index(key);
            if (!row || *row >= visible.size()) return std::nullopt;
            const auto& item = items[visible[*row]];
            RECT bounds{};
            const bool onscreen = visible_now && item_bounds(*row, bounds);
            const bool row_enabled = list_enabled && enabled(*row);
            el.type = UIA_ListItemControlTypeId;
            el.name = select_row_label(item);
            el.automation_id = L"SimpleSelectOption." + std::to_wstring(*row);
            el.bounds = onscreen ? bounds : RECT{};
            el.parent = {};
            el.patterns = accessibility::SelectionItem;
            el.add_replaces_selection = true;
            el.enabled = row_enabled;
            el.focusable = visible_now && row_enabled;
            el.focused = select_focus_key() == key;
            el.offscreen = !onscreen;
            el.selected = visible_now && highlight == *row;
            return el;
        };
        cb.children = [this](const accessibility::Key& key) {
            std::vector<accessibility::Key> out;
            if (key.kind != 0u || !simple_select || !window || !list || !::IsWindowVisible(list)) return out;
            out.reserve(visible.size());
            for (size_t i = 0; i < visible.size(); ++i) out.push_back(select_row_key(i));
            return out;
        };
        cb.hit = [this](POINT point) -> std::optional<accessibility::Key> {
            if (!simple_select || !window || !list || !::IsWindowVisible(list)) return std::nullopt;
            if (const auto row = row_at(point)) return select_row_key(*row);
            return accessibility::Key{};
        };
        cb.focus = [this]() { return select_focus_key(); };
        cb.selection = [this](const accessibility::Key& key) {
            std::vector<accessibility::Key> out;
            if (key.kind == 0u && simple_select && window && list && ::IsWindowVisible(list)
                && highlight && *highlight < visible.size()) {
                out.push_back(select_row_key(*highlight));
            }
            return out;
        };
        cb.act = [this](const accessibility::Key& key, const accessibility::Action& action) {
            if (!simple_select || !window || !list || !::IsWindowVisible(list) || !::IsWindowEnabled(list)) return;
            if (key.kind == 0u) {
                if (action.command == accessibility::Command::Focus) {
                    const auto previous_focus = select_focus_key();
                    const auto previous_target = accessibility_focus;
                    accessibility_focus.reset();
                    if (::GetFocus() != list) {
                        ::SetFocus(list);
                        if (!list || ::GetFocus() != list) accessibility_focus = previous_target;
                    } else if (select_focus_key() != previous_focus) {
                        notify_select_focus();
                    }
                } else if (action.command == accessibility::Command::ScrollBy
                           || action.command == accessibility::Command::ScrollTo) {
                    scroll_select(action);
                }
                return;
            }
            const auto row = select_row_index(key);
            if (!row || !enabled(*row)) return;
            switch (action.command) {
                case accessibility::Command::Focus: {
                    const auto previous_focus = select_focus_key();
                    const auto previous_target = accessibility_focus;
                    accessibility_focus = *row;
                    if (::GetFocus() != list) {
                        ::SetFocus(list);
                        if (!list || ::GetFocus() != list) {
                            accessibility_focus = previous_target;
                            break;
                        }
                    }
                    ensure_select_row_visible(*row);
                    if (previous_focus && select_focus_key() != previous_focus) notify_select_focus();
                    break;
                }
                case accessibility::Command::Select:
                case accessibility::Command::AddToSelection:
                    if (highlight != *row) select_from_keyboard(*row);
                    break;
                case accessibility::Command::RemoveFromSelection:
                    if (highlight == *row) set_highlight(std::nullopt);
                    break;
                default:
                    break;
            }
        };
        list_accessibility.bind(list, std::move(cb));
    }
    void close_select_accessibility() noexcept {
        list_accessibility.close();
        if (std::exchange(list_subclassed, false) && list && ::IsWindow(list)) {
            ::RemoveWindowSubclass(list, select_list_proc, kSelectAccessibilitySubclass);
        }
    }
    void filter(std::wstring_view text) {
        const auto query = lowercase(text);
        const auto terms = split_terms(query);
        resting_row_ends.clear();
        gutter_row_ends.clear();
        list_scroll_css = 0.0;
        visible.clear();
        std::optional<size_t> group;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& item = items[i];
            if (terms.empty()) {
                visible.push_back(i);
            } else if (item.is_group) {
                group = i;
            } else if (std::ranges::all_of(terms, [&](auto term) { return item.search.find(term) != std::wstring::npos; })) {
                if (group && (!items[*group].label.empty() || !visible.empty())) visible.push_back(*group);
                group.reset();
                visible.push_back(i);
            }
        }
    }
    void rebuild(bool initial) {
        hide_hint();
        hover.reset();
        pressed.reset();
        if (!initial) {
            wchar_t query[256]{};
            ::GetWindowTextW(search, query, static_cast<int>(std::size(query)));
            filter(query);
        }
        const auto bounds = layout();
        if (!bounds) {
            destroy();
            return;
        }
        if (!simple_select) update_displayed_rows(false);
        ::SendMessageW(list, WM_SETREDRAW, FALSE, 0);
        ::SendMessageW(list, LB_RESETCONTENT, 0, 0);
        std::optional<size_t> selection;
        std::optional<size_t> first;
        for (size_t i = 0; i < row_ends.size(); ++i) {
            const auto& label = visible.empty() ? no_matching_options
                : simple_select ? select_row_label(items[visible[i]]) : items[visible[i]].label;
            if (::SendMessageW(list, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str())) < 0) {
                destroy();
                return;
            }
            const bool available = enabled(i);
            if (available && !first) first = i;
            if (!visible.empty() && items[visible[i]].selected && (simple_select || available)) selection = i;
        }
        arrange(*bounds, 0);
        if (initial && unavailable_registry_method) first.reset();
        set_highlight(initial && selection ? selection : first);
        ::SendMessageW(list, WM_SETREDRAW, TRUE, 0);
        ::InvalidateRect(list, nullptr, TRUE);
    }
    void pick(std::optional<size_t> row) {
        if (closing() || !row || !enabled(*row)) return;
        const auto& item = items[visible[*row]];
        if (!simple_select || !item.selected) chosen = item.value;
        close();
    }
    void select_from_keyboard(size_t row) {
        if (highlight == row) return;
        keyboard_selection = row;
        set_highlight(row);
        notify_select(window, &items[visible[row]].value);
    }
    void select_from_pointer(std::optional<size_t> row) {
        if (!row || !enabled(*row) || highlight == row) return;
        // Chromium keeps scrollTop stable when a partially visible option gets hovered.
        const LRESULT top = ::SendMessageW(list, LB_GETTOPINDEX, 0, 0);
        set_highlight(row);
        if (top >= 0 && ::SendMessageW(list, LB_GETTOPINDEX, 0, 0) != top) {
            ::SendMessageW(list, LB_SETTOPINDEX, static_cast<WPARAM>(top), 0);
        }
    }
    bool select_key(const MSG& msg) {
        if (msg.message == WM_CHAR || msg.message == WM_SYSCHAR) {
            const auto ch = static_cast<wchar_t>(msg.wParam);
            const auto modifiers = query_key_modifiers();
            const bool altgr = modifiers.ctrl && modifiers.alt;
            const bool meta = (::GetKeyState(VK_LWIN) & 0x8000) || (::GetKeyState(VK_RWIN) & 0x8000);
            if (!meta && (modifiers.unmodified_or_shift() || altgr) && SimpleSelectTypeAhead::accepts_character(ch)) {
                if (const auto row = select_type_ahead.match(ch, ::GetTickCount64(), highlight, visible.size(),
                    [&](size_t index) -> std::wstring_view {
                        return enabled(index) ? std::wstring_view(items[visible[index]].label) : std::wstring_view{};
                    })) select_from_keyboard(*row);
            }
            return true;
        }
        if (msg.message != WM_KEYDOWN && msg.message != WM_SYSKEYDOWN) return false;
        const auto key = msg.wParam;
        const auto modifiers = query_key_modifiers();
        if (key == VK_ESCAPE || (modifiers.alt && !modifiers.altgr && (key == VK_DOWN || key == VK_UP))) {
            cancel();
            return true;
        }
        if (!modifiers.unmodified_or_shift()) return false;
        if (key == VK_RETURN || key == VK_TAB) {
            pick(highlight);
            close();
            return true;
        }
        if (key != VK_UP && key != VK_DOWN && key != VK_HOME && key != VK_END
            && key != VK_PRIOR && key != VK_NEXT) return false;

        const int count = static_cast<int>(visible.size());
        const int step = key == VK_UP || key == VK_END || key == VK_PRIOR ? -1 : 1;
        const int edge = step > 0 ? -1 : count;
        int next = highlight ? static_cast<int>(*highlight) + step : edge + step;
        if (key == VK_HOME || key == VK_END) next = edge + step;
        const bool paging = highlight && count > 0 && (key == VK_PRIOR || key == VK_NEXT);
        if (paging) {
            next = std::clamp(static_cast<int>(*highlight) + step * (kSelectVisibleRows - 1), 0, count - 1);
        }
        for (int at = next; at >= 0 && at < count; at += step) {
            const auto row = static_cast<size_t>(at);
            if (!enabled(row)) continue;
            select_from_keyboard(row);
            return true;
        }
        if (paging) {
            const int initial = static_cast<int>(*highlight);
            for (int at = next - step; step > 0 ? at > initial : at < initial; at -= step) {
                const auto row = static_cast<size_t>(at);
                if (!enabled(row)) continue;
                select_from_keyboard(row);
                break;
            }
        }
        return true;
    }
    bool key(const MSG& msg, std::optional<InlineDropdownTabExit>* tab_exit) {
        if (simple_select) return select_key(msg);
        if (msg.message != WM_KEYDOWN || (::GetKeyState(VK_MENU) & 0x8000) != 0) return false;
        const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
        if (ctrl && msg.wParam == 'A' && msg.hwnd == search) {
            ::SendMessageW(search, EM_SETSEL, 0, -1);
            return true;
        }
        if (ctrl) return false;
        if (msg.wParam == VK_ESCAPE) { close(); return true; }
        if (msg.wParam == VK_RETURN) { pick(highlight); return true; }
        if (msg.wParam == VK_TAB) {
            if (searchable && close_search_on_tab) {
                if (tab_exit) {
                    *tab_exit = (::GetKeyState(VK_SHIFT) & 0x8000) != 0
                        ? InlineDropdownTabExit::Backward : InlineDropdownTabExit::Forward;
                }
                close();
            } else if (search) {
                ::SetFocus(msg.hwnd == search ? list : search);
            }
            return true;
        }
        const bool list_has_focus = msg.hwnd == list;
        const bool first = list_has_focus && msg.wParam == VK_HOME;
        const bool last = list_has_focus && msg.wParam == VK_END;
        const bool page_back = list_has_focus && msg.wParam == VK_PRIOR;
        const bool page_forward = list_has_focus && msg.wParam == VK_NEXT;
        if (msg.wParam != VK_DOWN && msg.wParam != VK_UP && !first && !last
            && !page_back && !page_forward) return false;
        if (visible.empty()) return true;
        const int count = static_cast<int>(visible.size());
        int step = msg.wParam == VK_DOWN || first || page_forward ? 1 : -1;
        int at = highlight ? static_cast<int>(*highlight) : (step > 0 ? count - 1 : 0);
        if (first || last) at = first ? count - 1 : 0;
        if (page_back || page_forward) {
            const int from = row_start(static_cast<size_t>(at));
            const int offset = std::clamp(from + step * list_view_height(), 0, row_ends.back() - 1);
            int wanted = static_cast<int>(row_at_offset(offset));
            if (wanted == at) wanted = std::clamp(at + step, 0, count - 1);
            if (wanted == 0) step = 1;
            else if (wanted == count - 1) step = -1;
            at = wanted - step;
        }
        for (int tried = 0; tried < count; ++tried) {
            at = (at + step + count) % count;
            if (enabled(static_cast<size_t>(at))) {
                hover.reset();
                set_highlight(static_cast<size_t>(at));
                if (msg.wParam == VK_UP || msg.wParam == VK_DOWN) {
                    show_hint(highlight);
                    POINT cursor{};
                    if (::GetCursorPos(&cursor)) keyboard_hint_pointer = cursor;
                } else {
                    hide_hint();
                }
                break;
            }
        }
        return true;
    }
    void track_pointer(LPARAM position) {
        TRACKMOUSEEVENT track{sizeof(track), TME_LEAVE, list, 0};
        ::TrackMouseEvent(&track);
        const auto next = row_at(position);
        if (next == hover) return;
        hover = next;
        hide_hint();
        if (hover && !items[visible[*hover]].hint.empty()) {
            const auto deadline = ::GetTickCount64() + kInputHintDelayMs;
            if (::SetTimer(window, kHintTimer, kInputHintDelayMs, nullptr)) hint_deadline = deadline;
        }
        ::InvalidateRect(list, nullptr, FALSE);
    }
    void paint_search(HDC dc, const RECT& content, int radius) const {
        if (!search) return;
        if (::GetFocus() == search) {
            const auto fill_search = [&](RECT bounds, int top_radius, COLORREF color) {
                fill_rounded(dc, bounds, top_radius, color);
                bounds.top += top_radius;
                fill_rounded(dc, bounds, 0, color);
            };
            RECT bounds{content.left, content.top, content.right, content.top + scale(kSearchHeightDip)};
            const int stroke = displayed_list_border(2.0f);
            fill_search(bounds, radius, shell ? shell->theme().accent : style.focus_border);
            ::InflateRect(&bounds, -stroke, -stroke);
            fill_search(bounds, std::max(0, radius - stroke), background_color);
        }
        const int cx = content.left + scale(15);
        const int cy = content.top + scale(15);
        const int icon_radius = scale(4);
        if (const auto pen = ::CreatePen(PS_SOLID, std::max(1, scale(1)), foreground)) {
            const auto old_pen = ::SelectObject(dc, pen);
            const auto old_brush = ::SelectObject(dc, ::GetStockObject(HOLLOW_BRUSH));
            ::Ellipse(dc, cx - icon_radius, cy - icon_radius, cx + icon_radius, cy + icon_radius);
            ::MoveToEx(dc, cx + scale(3), cy + scale(3), nullptr);
            ::LineTo(dc, cx + scale(7), cy + scale(7));
            ::SelectObject(dc, old_brush);
            ::SelectObject(dc, old_pen);
            ::DeleteObject(pen);
        }
    }
    void paint(const DRAWITEMSTRUCT& draw) const {
        if (simple_select) {
            paint_select(draw);
            return;
        }
        ::FillRect(draw.hDC, &draw.rcItem, background);
        if (draw.itemID == static_cast<UINT>(-1)) return;
        const size_t row = draw.itemID;
        RECT text = draw.rcItem;
        text.left += scale(kListPaddingDip);
        text.right -= scale(kListPaddingDip);
        if (text.right <= text.left) return;
        const Item* item = row < visible.size() ? &items[visible[row]] : nullptr;
        const bool heading = item && item->is_group;
        if (heading && item->label.empty()) {
            const int inset = scale(kDividerMarginsDip / 2);
            const RECT line{text.left, text.top + inset, text.right, text.bottom - inset};
            ::FillRect(draw.hDC, &line, focus_background);
            return;
        }
        if (enabled(row) && (hover == row || highlight == row)) {
            const auto old_brush = ::SelectObject(draw.hDC, focus_background);
            const auto old_pen = ::SelectObject(draw.hDC, ::GetStockObject(NULL_PEN));
            const int diameter = scale(12);
            ::RoundRect(draw.hDC, text.left, text.top, text.right, text.bottom, diameter, diameter);
            ::SelectObject(draw.hDC, old_pen);
            ::SelectObject(draw.hDC, old_brush);
        }
        text.left += scale(kListTextPaddingDip);
        text.right -= scale(kListTextPaddingDip);
        text.top += scale(heading ? 4 : 2);
        if (!heading) text.bottom -= scale(2);
        if (::IsRectEmpty(&text)) return;
        const float opacity = heading ? 0.7f : enabled(row) ? 1.0f : 0.5f;
        ::SetTextColor(draw.hDC, blend(background_color, foreground, opacity));
        ::SetBkMode(draw.hDC, TRANSPARENT);
        const auto previous = ::SelectObject(draw.hDC, heading ? group_font : item && item->selected ? bold : font);
        const auto& label = item ? item->label : no_matching_options;
        RECT measured = text;
        const int height = ::DrawTextW(draw.hDC, label.c_str(), -1, &measured, kListTextFormat | DT_CALCRECT);
        text.top += std::max(0L, text.bottom - text.top - height) / 2;
        ::DrawTextW(draw.hDC, label.c_str(), -1, &text, kListTextFormat);
        ::SelectObject(draw.hDC, previous);
    }
    void paint_select(const DRAWITEMSTRUCT& draw) const {
        const size_t row = draw.itemID;
        if (row >= visible.size()) {
            ::FillRect(draw.hDC, &draw.rcItem, white_select_list()
                ? reinterpret_cast<HBRUSH>(::GetStockObject(WHITE_BRUSH)) : background);
            return;
        }
        const bool selected = highlight == row;
        ::FillRect(draw.hDC, &draw.rcItem, selected ? focus_background : background);
        const auto& item = items[visible[row]];
        const bool divider = item.is_group && item.label.empty();
        const bool light = is_light();
        const auto color = divider ? blend(background_color, RGB(128, 128, 128), 0.7f)
            : selected ? (light ? RGB(255, 255, 255) : RGB(59, 59, 59))
            : enabled(row) ? foreground : (light ? ::GetSysColor(COLOR_GRAYTEXT) : RGB(170, 170, 170));
        ::SetTextColor(draw.hDC, color);
        ::SetBkMode(draw.hDC, TRANSPARENT);
        auto text = draw.rcItem;
        text.left += select_leading_padding;
        text.right -= kSelectTrailingPadding;
        const auto previous = ::SelectObject(draw.hDC, select_row_font(item));
        ::DrawTextW(draw.hDC, select_row_label(item).c_str(), -1, &text,
            DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX | (item.is_group && !divider ? DT_CENTER : DT_LEFT));
        ::SelectObject(draw.hDC, previous);
    }
};

Popup* detached_list_popup(HWND owner, HWND window) noexcept {
    if (!window || ::GetPropW(owner, kClosingListProperty) != window || ::GetWindow(window, GW_OWNER) != owner)
        return nullptr;
    auto* popup = reinterpret_cast<Popup*>(::GetWindowLongPtrW(window, GWLP_USERDATA));
    return popup && popup->lifetime == Popup::Lifetime::Detached ? popup : nullptr;
}

void release_outgoing_list_row(Popup& popup, LPARAM position) {
    const auto down = std::exchange(popup.pressed, std::nullopt);
    const HWND owner = popup.owner;
    const HWND window = popup.window;
    const HWND list = popup.list;
    const Popup* expected = &popup;
    if (::GetCapture() == list) ::ReleaseCapture();
    auto* current = detached_list_popup(owner, window);
    if (!down || current != expected || !current->can_pick_outgoing()
        || current->row_at(position) != down || !current->enabled(*down)) return;
    current->outgoing_row = down;
    const bool accepted = ::SendMessageW(owner, kWmOutgoingListChoice, reinterpret_cast<WPARAM>(window), 0) != 0;
    current = detached_list_popup(owner, window);
    if (current != expected) return; // Applying a choice may close the owner or destroy this popup.
    current->outgoing_row.reset();
    if (!accepted) return;
    current->outgoing_choice_applied = true;
    current->set_highlight(down);
    if (::GetActiveWindow() == owner && ::IsWindowEnabled(owner)) {
        ::SetActiveWindow(window);
        if (::GetActiveWindow() == window && ::GetParent(list) == window) ::SetFocus(list);
    }
}

LRESULT CALLBACK list_motion_child_proc(
    HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR context
) {
    auto& popup = *reinterpret_cast<Popup*>(context);
    if (message == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, list_motion_child_proc, id);
    if (message == WM_SETCURSOR && hwnd == popup.list && LOWORD(lparam) == HTCLIENT && !popup.closing()) {
        // The old interface's option rows: the pointer, "not allowed" on an unavailable option, the arrow on a
        // group label.
        POINT point{};
        if (::GetCursorPos(&point) && ::ScreenToClient(hwnd, &point)) {
            if (const auto row = popup.row_at(point); row && !popup.items[popup.visible[*row]].is_group) {
                ::SetCursor(::LoadCursorW(nullptr, popup.enabled(*row) ? IDC_HAND : IDC_NO));
                return TRUE;
            }
        }
    }
    if (popup.closing()) {
        const bool outgoing_list = hwnd == popup.list && popup.can_pick_outgoing();
        if (message == WM_NCHITTEST && !outgoing_list) return HTTRANSPARENT;
        if (message == WM_MOUSEACTIVATE) return popup.outgoing_mouse_activation(lparam);
        if (message == WM_GETOBJECT && (hwnd != popup.list || ::GetFocus() != hwnd)) return 0;
        if (hwnd == popup.list) {
            switch (message) {
                case WM_LBUTTONDOWN:
                case WM_LBUTTONDBLCLK:
                    popup.pressed.reset();
                    if (outgoing_list) {
                        if (const auto row = popup.row_at(lparam); row && popup.enabled(*row)) {
                            popup.pressed = row;
                            ::SetCapture(hwnd);
                        }
                    }
                    return 0;
                case WM_LBUTTONUP:
                    release_outgoing_list_row(popup, lparam);
                    return 0;
                case WM_CAPTURECHANGED:
                    popup.pressed.reset();
                    break;
                default: break;
            }
        }
    }
    return ::DefSubclassProc(hwnd, message, wparam, lparam);
}

LRESULT CALLBACK popup_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
    if (message == WM_NCCREATE) {
        const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        auto* popup = static_cast<Popup*>(create->lpCreateParams);
        popup->window = hwnd;
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(popup));
    }
    auto* popup = reinterpret_cast<Popup*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (!popup) return ::DefWindowProcW(hwnd, message, wparam, lparam);
    switch (message) {
        case kWmSelectAnchorChanged:
            popup->reflow_placement(0);
            return 0;
        case kWmListLostActivation:
            if (::GetActiveWindow() != hwnd) popup->close();
            return 0;
        case WM_MOUSEACTIVATE:
            if (popup->closing()) return popup->outgoing_mouse_activation(lparam);
            break;
        case WM_COMMAND:
            if (reinterpret_cast<HWND>(lparam) == popup->search) {
                if (HIWORD(wparam) == EN_CHANGE) {
                    if (popup->lifetime == Popup::Lifetime::Open) popup->rebuild(false);
                    return 0;
                }
                if (HIWORD(wparam) == EN_SETFOCUS || HIWORD(wparam) == EN_KILLFOCUS) {
                    // The popup does not clip its children, so the search field's ring is repainted without
                    // erasing the option list, and a closing popup keeps its frame.
                    if (!popup->closing()) popup->invalidate_frame();
                    return 0;
                }
            }
            break;
        case WM_LBUTTONDOWN:
            if (!popup->closing()) {
                if (popup->begin_list_scrollbar(POINT{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)})) return 0;
                if (popup->search && GET_Y_LPARAM(lparam) < popup->list_viewport.top) {
                    ::SetFocus(popup->search);
                    return 0;
                }
            }
            break;
        case WM_SETCURSOR: {
            // The search field's whole box above the list is a text input, as the click above treats it.
            POINT point{};
            if (reinterpret_cast<HWND>(wparam) == hwnd && LOWORD(lparam) == HTCLIENT && popup->search
                && !popup->closing() && ::GetCursorPos(&point) && ::ScreenToClient(hwnd, &point)
                && point.y < popup->list_viewport.top) {
                ::SetCursor(::LoadCursorW(nullptr, IDC_IBEAM));
                return TRUE;
            }
            break;
        }
        case WM_MOUSEMOVE:
            if (popup->scrollbar_grab && !popup->closing()) {
                popup->drag_list_scrollbar(POINT{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)});
                return 0;
            }
            break;
        case WM_LBUTTONUP:
            if (popup->scrollbar_grab) {
                popup->end_scrollbar_drag();
                return 0;
            }
            break;
        case WM_CAPTURECHANGED:
            popup->scrollbar_grab.reset();
            break;
        case WM_MEASUREITEM: {
            auto& item = *reinterpret_cast<MEASUREITEMSTRUCT*>(lparam);
            item.itemHeight = static_cast<UINT>(popup->row_height(item.itemID));
            return TRUE;
        }
        case WM_DRAWITEM:
            popup->paint(*reinterpret_cast<const DRAWITEMSTRUCT*>(lparam));
            return TRUE;
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLOREDIT:
            ::SetTextColor(reinterpret_cast<HDC>(wparam), popup->foreground);
            if (popup->white_select_list()) {
                ::SetBkColor(reinterpret_cast<HDC>(wparam), RGB(255, 255, 255));
                return reinterpret_cast<LRESULT>(::GetStockObject(WHITE_BRUSH));
            }
            ::SetBkColor(reinterpret_cast<HDC>(wparam), popup->background_color);
            return reinterpret_cast<LRESULT>(popup->background);
        case WM_ERASEBKGND: {
            RECT client{};
            ::GetClientRect(hwnd, &client);
            const auto dc = reinterpret_cast<HDC>(wparam);
            const auto background = popup->white_select_list()
                ? reinterpret_cast<HBRUSH>(::GetStockObject(WHITE_BRUSH)) : popup->background;
            ::FillRect(dc, &client, background);
            if (popup->simple_select) {
                if (const auto border = ::CreateSolidBrush(popup->is_light()
                    ? RGB(118, 118, 118) : RGB(133, 133, 133))) {
                    ::FrameRect(dc, &client, border);
                    ::DeleteObject(border);
                }
            } else {
                const int radius = popup->scale(kListCornerRadiusDip);
                const int border = popup->displayed_list_border();
                fill_rounded(dc, client, radius, popup->list_border_color);
                ::InflateRect(&client, -border, -border);
                const int inner_radius = std::max(0, radius - border);
                fill_rounded(dc, client, inner_radius, popup->background_color);
                popup->paint_search(dc, client, inner_radius);
                popup->paint_list_scrollbar(dc);
            }
            return TRUE;
        }
        case WM_TIMER:
            if (wparam == kHintTimer) popup->on_hint_timer();
            if (wparam == kListMotionTimer) popup->on_motion_timer();
            return 0;
        case WM_ACTIVATE:
            if (LOWORD(wparam) == WA_INACTIVE && !popup->closing()) {
                ::PostMessageW(hwnd, popup->simple_select ? WM_CLOSE : kWmListLostActivation, 0, 0);
            }
            break;
        case WM_CANCELMODE:
            if (popup->simple_select) ::PostMessageW(hwnd, WM_CLOSE, 0, 0);
            else popup->end_scrollbar_drag();
            break;
        case WM_CLOSE:
            popup->cancel();
            return 0;
        case WM_NCDESTROY: {
            popup->motion_tick.stop();
            popup->hide_hint();
            if (::GetPropW(popup->owner, kClosingListProperty) == hwnd) ::RemovePropW(popup->owner, kClosingListProperty);
            popup->window = nullptr;
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            const LRESULT result = ::DefWindowProcW(hwnd, message, wparam, lparam);
            if (popup->lifetime == Popup::Lifetime::Detached) delete popup;
            return result;
        }
        default:
            break;
    }
    return ::DefWindowProcW(hwnd, message, wparam, lparam);
}

bool owner_action(UINT msg) noexcept {
    return msg == WM_LBUTTONDOWN || msg == WM_RBUTTONDOWN || msg == WM_MBUTTONDOWN
        || msg == WM_NCLBUTTONDOWN || msg == WM_CLOSE || msg == WM_SYSCOMMAND;
}

std::optional<MSG> run_popup(Popup& popup, std::optional<InlineDropdownTabExit>* tab_exit) {
    const auto is_owner_target = [&popup](HWND target) {
        return target == popup.owner || ::IsChild(popup.owner, target)
            || (popup.extra_owner_target && popup.extra_owner_target(target));
    };
    MSG msg{};
    while (popup.window && !popup.closing()) {
        const BOOL queued = ::GetMessageW(&msg, nullptr, 0, 0);
        if (queued <= 0) {
            if (queued == 0) ::PostQuitMessage(static_cast<int>(msg.wParam));
            popup.destroy();
            break;
        }
        const bool inside = popup.window && (msg.hwnd == popup.window || ::IsChild(popup.window, msg.hwnd));
        if (!inside && (popup.simple_select || popup.extra_owner_target) && is_owner_target(msg.hwnd)
            && (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK)) {
            popup.cancel();
            return msg;
        }
        if (popup.simple_select) {
            if (msg.message == WM_MOUSEWHEEL || msg.message == WM_MOUSEHWHEEL) {
                RECT bounds{};
                if (::GetWindowRect(popup.window, &bounds) && !::PtInRect(&bounds, msg.pt)) {
                    const HWND target = ::WindowFromPoint(msg.pt);
                    popup.cancel();
                    if (!is_owner_target(target)) return std::nullopt;
                    msg.hwnd = target; // A focused popup may have received the wheel over its owner.
                    return msg;
                }
            }
        }
        if (!inside && owner_action(msg.message)) {
            const bool owner_window_action = msg.message == WM_CLOSE || msg.message == WM_SYSCOMMAND
                || msg.message == WM_NCLBUTTONDOWN;
            if (popup.simple_select && msg.message != WM_CLOSE && msg.message != WM_SYSCOMMAND) popup.cancel();
            else if (owner_window_action) popup.destroy();
            else popup.close();
            if (owner_window_action) {
                ::PostMessageW(msg.hwnd, msg.message, msg.wParam, msg.lParam);
            }
            break;
        }
        if (inside && msg.message == WM_KEYDOWN) {
            if (const UINT zoom = match_editor_zoom_accelerator(msg.wParam, query_key_modifiers())) {
                popup.reflow_for_zoom(zoom);
                continue;
            }
        }
        if (inside && popup.key(msg, tab_exit)) continue;
        // The owner-painted list tracks one highlighted row for arrows, Enter and hints.
        // Prevent the native list's independent character selection from scrolling away from it.
        if (inside && msg.hwnd == popup.list && msg.message == WM_CHAR) continue;
        if (inside && msg.message == WM_MOUSEMOVE && popup.keyboard_hint_pointer) {
            const POINT origin = *popup.keyboard_hint_pointer;
            if (msg.pt.x == origin.x && msg.pt.y == origin.y) continue;
            popup.hide_hint();
        }
        if (inside && (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK || msg.message == WM_RBUTTONDOWN
            || msg.message == WM_MBUTTONDOWN || msg.message == WM_NCLBUTTONDOWN)) {
            popup.hide_hint();
        }
        if (inside && msg.hwnd == popup.list) {
            if (msg.message == WM_MOUSEMOVE) {
                if (popup.simple_select) popup.select_from_pointer(popup.row_at(msg.lParam));
                else popup.track_pointer(msg.lParam);
            } else if (msg.message == WM_MOUSELEAVE) {
                popup.hover.reset();
                popup.pressed.reset();
                popup.hide_hint();
                ::InvalidateRect(popup.list, nullptr, FALSE);
            } else if (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK) {
                if (!popup.simple_select) popup.pressed = popup.row_at(msg.lParam);
                continue;
            } else if (msg.message == WM_LBUTTONUP) {
                const auto row = popup.row_at(msg.lParam);
                if (popup.simple_select || row == std::exchange(popup.pressed, std::nullopt)) popup.pick(row);
                continue;
            }
        }
        if (inside && msg.message == WM_MOUSEWHEEL) {
            popup.hide_hint();
            popup.hover.reset();
            if (!popup.simple_select) {
                popup.wheel_list(msg.wParam);
                ::InvalidateRect(popup.list, nullptr, FALSE);
                continue;
            }
            msg.hwnd = popup.list;
        }
        ::TranslateMessage(&msg);
        ::DispatchMessageW(&msg);
    }
    return std::nullopt;
}

void create_popup(Popup& popup, HINSTANCE instance, const std::wstring& field_label, const RECT& bounds) {
    WNDCLASSEXW cls{};
    cls.cbSize = sizeof(cls);
    cls.hInstance = instance;
    cls.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    cls.lpfnWndProc = popup_proc;
    cls.lpszClassName = kWindowClass;
    if (!::RegisterClassExW(&cls) && ::GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return;
    popup.background_color = popup.style.background;
    popup.foreground = popup.style.foreground;
    popup.scroll_color = popup.is_light()
        ? (popup.shell ? popup.shell->theme().neutral_300 : RGB(203, 213, 224))
        : (popup.shell ? popup.shell->theme().bg_700 : RGB(45, 55, 72));
    popup.list_border_color = popup.is_light()
        ? (popup.shell ? popup.shell->theme().neutral_200 : RGB(226, 232, 240))
        : blend(popup.background_color, RGB(255, 255, 255), 0.16f);
    popup.background = ::CreateSolidBrush(popup.background_color);
    popup.focus_background = ::CreateSolidBrush(popup.simple_select
        ? (popup.is_light() ? RGB(25, 103, 210) : RGB(153, 200, 255))
        : popup.is_light() ? (popup.shell ? popup.shell->theme().neutral_100 : RGB(237, 242, 247))
                           : blend(popup.background_color, RGB(255, 255, 255), 0.08f));
    const HWND window = ::CreateWindowExW(WS_EX_TOOLWINDOW, kWindowClass, popup.simple_select ? field_label.c_str() : L"Options",
        WS_POPUP, bounds.left, bounds.top, bounds.right - bounds.left,
        bounds.bottom - bounds.top, popup.owner, nullptr, instance, &popup);
    if (!window) return;
    if (popup.search_height) {
        popup.search = ::CreateWindowExW(0, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
            0, 0, 0, 0, window, nullptr, instance, nullptr);
        if (popup.search) {
            ::SendMessageW(popup.search, EM_SETLIMITTEXT, 255, 0);
            // Chakra's placeholder colour over the menu, not the system grey of a cue banner.
            const auto ink = inline_text_ink(popup.is_light(), true);
            if (!attach_edit_cue(popup.search, popup.search_placeholder,
                    blend(popup.background_color, RGB(ink.r8(), ink.g8(), ink.b8()), ink.a))) {
                ::DestroyWindow(std::exchange(popup.search, nullptr));
            }
        }
    }
    popup.list = ::CreateWindowExW(0, L"LISTBOX", field_label.c_str(), WS_CHILD | WS_VISIBLE
        | (popup.simple_select ? WS_VSCROLL : 0u)
        | LBS_HASSTRINGS | LBS_OWNERDRAWVARIABLE | LBS_NOINTEGRALHEIGHT,
        0, 0, 0, 0, window, nullptr, instance, nullptr);
    if (!popup.list || (popup.search_height && !popup.search)) {
        popup.destroy();
        return;
    }
    if (popup.simple_select && popup.font) {
        ::SendMessageW(popup.list, WM_SETFONT, reinterpret_cast<WPARAM>(popup.font), FALSE);
    } else {
        popup.recreate_fonts();
        const auto subclass = [&popup](HWND child) {
            return ::SetWindowSubclass(child, list_motion_child_proc, kListMotionSubclass,
                reinterpret_cast<DWORD_PTR>(&popup)) != FALSE;
        };
        popup.motion_allowed = !popup.simple_select && subclass(popup.list) && (!popup.search || subclass(popup.search));
    }
}

std::unique_ptr<Popup> resume_list_popup(Popup& request) {
    if (request.simple_select || !request.identity) return {};
    const HWND window = static_cast<HWND>(::GetPropW(request.owner, kClosingListProperty));
    auto* previous = detached_list_popup(request.owner, window);
    if (!previous || previous->identity != request.identity
        || previous->searchable != request.searchable || previous->font_face != request.font_face
        || previous->style.is_light != request.style.is_light
        || previous->style.background != request.style.background || previous->style.foreground != request.style.foreground
        || previous->style.focus_border != request.style.focus_border
        || !std::ranges::equal(previous->items, request.items, [](const Item& a, const Item& b) {
            return a.label == b.label && a.value == b.value && a.is_group == b.is_group;
        })) return {};

    ::RemovePropW(request.owner, kClosingListProperty);
    std::unique_ptr<Popup> popup(previous);
    popup->lifetime = Popup::Lifetime::Preparing;
    popup->outgoing_row.reset();
    popup->outgoing_choice_applied = false;
    if (::GetCapture() == popup->list) ::ReleaseCapture();
    popup->motion_tick.stop();
    popup->fade.reset();
    popup->placement = request.placement;
    popup->select_update = request.select_update;
    popup->close_search_on_tab = request.close_search_on_tab;
    popup->extra_owner_target = std::move(request.extra_owner_target);
    popup->shell = request.shell;
    popup->catalog = request.catalog;
    popup->items = std::move(request.items);
    wchar_t query[256]{};
    if (popup->search) ::GetWindowTextW(popup->search, query, static_cast<int>(std::size(query)));
    popup->filter(query);
    return popup;
}

std::optional<JsonValue> show_popup(
    std::unique_ptr<Popup> state, HINSTANCE instance, const std::wstring& field_label,
    std::optional<MSG>& owner_input, std::optional<InlineDropdownTabExit>* tab_exit = nullptr
) {
    state->filter({});
    const auto bounds = state->layout();
    if (!bounds) return std::nullopt;
    const HWND previous_focus = ::GetFocus();
    auto prior = resume_list_popup(*state);
    const bool resume = prior != nullptr;
    if (prior) state = std::move(prior);
    auto& popup = *state;
    const HWND owner = popup.owner;
    if (!resume) create_popup(popup, instance, field_label, *bounds);
    if (popup.window) {
        popup.rebuild(true);
        if (popup.window && !popup.simple_select && !popup.begin_fade(false, resume ? popup.opacity : 0.0f))
            popup.settle_open();
        if (popup.window) {
            if (popup.simple_select) popup.bind_select_accessibility(field_label);
            popup.notify_select(popup.window);
            if (popup.window) {
                popup.lifetime = Popup::Lifetime::Open;
                ::ShowWindow(popup.window, SW_SHOW);
                if (popup.fade && !popup.fade->exiting) {
                    motion::present_first_frame(popup.window);
                    popup.fade->started = motion::Clock::now();
                }
                ::SetFocus(popup.search ? popup.search : popup.list);
                if (const auto outside = run_popup(popup, tab_exit)) owner_input = *outside;
            }
            popup.notify_select(nullptr);
        }
    }
    if (!popup.simple_select && popup.window && ::GetActiveWindow() == popup.window && ::IsWindow(owner))
        ::SetActiveWindow(owner);
    if (::GetActiveWindow() == owner && previous_focus && ::IsWindow(previous_focus)
        && (::GetFocus() == nullptr || ::GetFocus() == owner)) {
        ::SetFocus(previous_focus);
    }
    auto chosen = std::exchange(popup.chosen, std::nullopt);
    // The synchronous caller can commit and leave as soon as the list stops taking choices.
    if (popup.detach(chosen.has_value())) state.release();
    return chosen;
}

void set_schema_popup_options(Popup& popup, const InputSchema& input, const std::vector<bool>& option_active,
                              const JsonValue* selected) {
    const auto* displayed = inline_dropdown_display_option(input, selected);
    popup.unavailable_registry_method = is_unavailable_registry_method(input, selected);
    for (size_t i = 0; i < input.options.size(); ++i) {
        const auto& option = input.options[i];
        const auto group = std::ranges::find_if(input.dropdown_groups,
            [&](const auto& candidate) { return candidate.start_at == option.value; });
        if (group != input.dropdown_groups.end()) {
            Item heading{};
            heading.label = to_wide(group->label);
            heading.is_group = true;
            heading.enabled = false;
            popup.items.push_back(std::move(heading));
        }
        auto label = to_wide(option.label);
        auto folded = lowercase(label);
        popup.items.push_back({std::move(label), std::move(folded), option.description,
            option.value, false, i >= option_active.size() || option_active[i], &option == displayed});
    }
    popup.searchable = inline_dropdown_searchable(input);
}

} // namespace

std::optional<OutgoingListChoice> take_outgoing_list_choice(HWND owner, HWND window) {
    auto* popup = detached_list_popup(owner, window);
    if (!popup || !popup->can_pick_outgoing() || !::IsWindowVisible(window)) return std::nullopt;
    const auto row = std::exchange(popup->outgoing_row, std::nullopt);
    if (!row || !popup->enabled(*row)) return std::nullopt;
    return OutgoingListChoice{*popup->identity, popup->items[popup->visible[*row]].value};
}

void reposition_inline_dropdown_popup(HWND popup) noexcept {
    if (popup) ::SendMessageW(popup, kWmSelectAnchorChanged, 0, 0);
}

std::optional<JsonValue> show_plain_select_popup(
    HWND owner, HINSTANCE instance, std::span<const std::pair<std::string, std::string>> options,
    std::string_view field_label, std::string_view selected, const QueryInlinePopupPlacement& placement,
    PlainSelectPopupStyle style, const InlineSelectUpdate& select_update, std::optional<MSG>& owner_input,
    const std::function<bool(HWND)>& extra_owner_target
) {
    auto popup = std::make_unique<Popup>(owner, placement, true, select_update, style,
        nullptr, nullptr, nullptr, extra_owner_target);
    popup->items.reserve(options.size());
    for (const auto& [value, label] : options) {
        popup->items.push_back({to_wide(label), {}, {}, JsonValue(value), false, true, value == selected});
    }
    return show_popup(std::move(popup), instance, to_wide(field_label), owner_input);
}

std::optional<JsonValue> show_schema_dropdown_popup(
    HWND owner, HINSTANCE instance, const InputSchema& input, const std::vector<bool>& option_active,
    const JsonValue* selected, const QueryInlinePopupPlacement& placement, PlainSelectPopupStyle style,
    const InlineSelectUpdate& select_update, std::optional<MSG>& owner_input,
    const std::function<bool(HWND)>& extra_owner_target, std::optional<ListDropdownIdentity> identity
) {
    const bool simple = !inline_dropdown_use_list(input);
    auto popup = std::make_unique<Popup>(owner, placement, simple, select_update, style,
        nullptr, nullptr, nullptr, extra_owner_target);
    if (!simple) popup->identity = std::move(identity);
    popup->close_search_on_tab = true;
    set_schema_popup_options(*popup, input, option_active, selected);
    return show_popup(std::move(popup), instance, simple ? to_wide(input.label) : std::wstring{}, owner_input);
}

std::optional<JsonValue> show_inline_dropdown_popup(
    HWND owner, HINSTANCE instance, const InputSchema& input, const NodeSelectedInputState& state,
    const JsonValue* selected, const QueryInlinePopupPlacement& placement, EditorShell& shell,
    const SchemaCatalog& catalog, const I18nTranslator& translator, const InlineSelectUpdate& select_update,
    std::optional<MSG>& owner_input, std::optional<ListDropdownIdentity> identity,
    std::optional<InlineDropdownTabExit>* tab_exit
) {
    const bool simple = !inline_dropdown_use_list(input);
    const auto& theme = shell.theme();
    const PlainSelectPopupStyle style{shell.body_font_face(), theme.menu_bg,
        theme.is_light ? theme.body_ink : blend(theme.menu_bg, theme.body_ink, 0.92f), theme.is_light, 16.8f, 12};
    const InlineSelectUpdate no_update;
    auto popup = std::make_unique<Popup>(owner, placement, simple, simple ? select_update : no_update, style,
        &shell, &catalog, &translator);
    if (!simple) popup->identity = std::move(identity);
    popup->close_search_on_tab = tab_exit != nullptr;
    set_schema_popup_options(*popup, input, state.option_active, selected);
    return show_popup(std::move(popup), instance, simple ? to_wide(input.label) : std::wstring{}, owner_input, tab_exit);
}

} // namespace cn::app
