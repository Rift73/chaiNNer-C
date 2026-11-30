#include "platform/inline_color_dialog.hpp"

#include "authoring/number_draft.hpp"
#include "core/i18n.hpp"
#include "core/settings.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/editor_shell.hpp"
#include "platform/pane_scroll_tick.hpp"
#include "platform/stock_commands.hpp"

#include <commctrl.h>
#include <windowsx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

namespace motion = editor_modal_motion;

constexpr wchar_t kWindowClass[] = L"ChaiNNerCInlineColor";
constexpr int kColorMode = 200;
constexpr int kOld = 203;
constexpr int kNew = 204;
constexpr int kHex = 205;
constexpr int kChannel = 206;
constexpr int kBodyWidth = 464;
constexpr int kRgbBodyHeight = 256;
constexpr int kGrayBodyHeight = 104;
constexpr int kBorderPixels = 1;
constexpr int kPopoverGutter = 8;
constexpr int kPopperPadding = 8;
constexpr int kArrowSize = 8;
constexpr UINT_PTR kCompareTipTimer = 1u;
constexpr UINT_PTR kMotionTimer = 2u;
constexpr UINT kCompareTipDelayMs = 1000u;
constexpr UINT_PTR kColorControlSubclass = 1u;
constexpr UINT kReflowMessage = WM_APP + 1u;
constexpr UINT kDeactivateMessage = WM_APP + 2u;

enum Channel : size_t { Red, Green, Blue, Alpha, Hue, Saturation, Value, Gray, ChannelCount };
constexpr std::array<int, ChannelCount> kRowY = {52, 78, 104, 130, 162, 188, 214, 70};
constexpr std::array<double, ChannelCount> kMaximum = {255, 255, 255, 100, 360, 100, 100, 255};
constexpr std::array<double, ChannelCount> kDefault = {128, 128, 128, 100, 0, 0, 50, 128};
// Stock ColorSlider.tsx / ColorInput.tsx / ColorKindSelector.tsx keep channel symbols and
// Gray/RGB/RGBA unlocalized; localized keys are resolved via PopupStrings below.
constexpr std::array<const wchar_t*, ChannelCount> kLabels = {L"R", L"G", L"B", L"A", L"H", L"S", L"V", L"L"};
constexpr std::array<const wchar_t*, 3> kModeLabels = {L"Gray", L"RGB", L"RGBA"};
constexpr std::array<int, 3> kModeChannels = {1, 3, 4};

struct Hsv { double hue = 0, saturation = 0, value = 0; };

struct PickerColors {
    COLORREF surface;
    COLORREF ink;
    COLORREF outline;
    COLORREF selected;
    COLORREF selected_ink;
    COLORREF focus;
};

COLORREF to_colorref(RgbaColor color) noexcept {
    return RGB(color.r8(), color.g8(), color.b8());
}

COLORREF white_over(RgbaColor surface, double opacity) noexcept {
    const auto channel = [opacity](uint8_t base) {
        return static_cast<uint8_t>(std::lround(std::lerp(static_cast<double>(base), 255.0, opacity)));
    };
    return RGB(channel(surface.r8()), channel(surface.g8()), channel(surface.b8()));
}

PickerColors resolve_picker_colors(const ThemePalette& theme) noexcept {
    const auto focus = to_colorref(theme.accent);
    if (theme.is_light) {
        const auto ink = to_colorref(theme.shade_800);
        return {to_colorref(theme.shade_000), ink, to_colorref(theme.shade_200),
            to_colorref(theme.shade_100), ink, focus};
    }
    // Chakra's dark PopoverContent uses gray.700. Composite its whiteAlpha
    // text, outline, and solid mode button on that surface for opaque GDI paint.
    const auto surface = theme.shade_700;
    const auto ink = white_over(surface, 0.92);
    return {to_colorref(surface), ink, white_over(surface, 0.16), white_over(surface, 0.08),
        white_over(surface, 0.08 + 0.92 * (1.0 - 0.08)), focus};
}

void round_box(HDC dc, const RECT& box, int radius, COLORREF fill, COLORREF outline) {
    const HGDIOBJ old_brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const HGDIOBJ old_pen = ::SelectObject(dc, ::GetStockObject(DC_PEN));
    ::SetDCBrushColor(dc, fill);
    ::SetDCPenColor(dc, outline);
    ::RoundRect(dc, box.left, box.top, box.right, box.bottom, radius * 2, radius * 2);
    ::SelectObject(dc, old_pen);
    ::SelectObject(dc, old_brush);
}

void clip_rounded_box(HDC dc, RECT bounds, int radius, bool square_left = false, bool square_right = false) {
    ::IntersectClipRect(dc, bounds.left, bounds.top, bounds.right, bounds.bottom);
    if (square_left) bounds.left -= radius;
    if (square_right) bounds.right += radius;
    if (const HRGN region = ::CreateRoundRectRgn(bounds.left, bounds.top, bounds.right, bounds.bottom,
            radius * 2, radius * 2)) {
        ::ExtSelectClipRgn(dc, region, RGN_AND);
        ::DeleteObject(region);
    }
}

struct PopoverPosition {
    LONG x;
    LONG y;
    bool above;
    bool end_aligned;
};

PopoverPosition place_popover(const RECT& swatch, const RECT& viewport, LONG width, LONG height,
                              LONG gutter, LONG padding) {
    const LONG start = swatch.left;
    const LONG end = swatch.right - width;
    const LONG below = swatch.bottom + gutter;
    const LONG above = swatch.top - height - gutter;
    // Chakra Popper tries bottom-start, bottom-end, top-start, then top-end.
    const std::array candidates{
        PopoverPosition{start, below, false, false}, PopoverPosition{end, below, false, true},
        PopoverPosition{start, above, true, false}, PopoverPosition{end, above, true, true},
    };
    PopoverPosition chosen = candidates.front();
    int best = 0;
    for (const auto& candidate : candidates) {
        const bool fits_y = candidate.above ? candidate.y >= viewport.top + padding
                                            : candidate.y + height <= viewport.bottom - padding;
        if (!fits_y) continue;
        const bool fits_left = candidate.x >= viewport.left + padding;
        const bool fits_right = candidate.x + width <= viewport.right - padding;
        // When full placement is impossible, keep Popper's preference for this
        // variation's primary cross-axis edge, then for any fit on the main axis.
        const bool checks_left_first = candidate.end_aligned != (swatch.right - swatch.left > width);
        const bool fits_preferred_edge = checks_left_first ? fits_left : fits_right;
        const int score = fits_left && fits_right ? 3 : (fits_preferred_edge ? 2 : 1);
        if (score > best) {
            chosen = candidate;
            best = score;
            if (score == 3) break;
        }
    }
    chosen.x = std::clamp(chosen.x, viewport.left, std::max(viewport.left, viewport.right - width));
    chosen.y = std::clamp(chosen.y, viewport.top, std::max(viewport.top, viewport.bottom - height));
    return chosen;
}

using ArrowDiamond = std::array<POINT, 4>;

ArrowDiamond arrow_diamond(double x, double y, double radius) {
    return {{{std::lround(x), std::lround(y - radius)}, {std::lround(x + radius), std::lround(y)},
        {std::lround(x), std::lround(y + radius)}, {std::lround(x - radius), std::lround(y)}}};
}

struct PopoverArrow {
    ArrowDiamond fill;
    ArrowDiamond outline;
};

void fill_arrow(HDC dc, const ArrowDiamond& arrow, COLORREF fill) {
    const HGDIOBJ brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const HGDIOBJ pen = ::SelectObject(dc, ::GetStockObject(NULL_PEN));
    ::SetDCBrushColor(dc, fill);
    ::Polygon(dc, arrow.data(), static_cast<int>(arrow.size()));
    ::SelectObject(dc, pen);
    ::SelectObject(dc, brush);
}

bool shape_popover_window(HWND window, const RECT& body, int radius, const std::optional<PopoverArrow>& arrow) {
    const HRGN region = ::CreateRoundRectRgn(body.left, body.top, body.right, body.bottom, radius * 2, radius * 2);
    if (!region) return false;
    const auto attach = [&](const ArrowDiamond& diamond) {
        const HRGN part = ::CreatePolygonRgn(diamond.data(), static_cast<int>(diamond.size()), WINDING);
        if (!part) return false;
        const bool ok = ::CombineRgn(region, region, part, RGN_OR) != ERROR;
        ::DeleteObject(part);
        return ok;
    };
    if ((!arrow || (attach(arrow->fill) && attach(arrow->outline))) && ::SetWindowRgn(window, region, TRUE)) {
        return true; // Windows owns the region after a successful call.
    }
    ::DeleteObject(region);
    return false;
}

enum PopupFont : size_t { BodyFont, FieldFont, ModeFont, SampleFont, FontCount };

struct PopupStrings {
    std::wstring old_label;
    std::wstring new_label;
    std::wstring hex_label;
    std::string reset_to_old_utf8;
    std::string accept_new_utf8;
};

std::wstring to_wide(std::string_view value) {
    if (value.empty() || value.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return {};
    const int count = static_cast<int>(value.size());
    const int length = ::MultiByteToWideChar(CP_UTF8, 0, value.data(), count, nullptr, 0);
    if (length <= 0) return {};
    std::wstring result(static_cast<size_t>(length), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, value.data(), count, result.data(), length);
    return result;
}

PopupStrings resolve_strings(const I18nTranslator& translator) {
    PopupStrings out{};
    out.old_label = to_wide(translator.translate("inputs.colorCompare.old", "old"));
    out.new_label = to_wide(translator.translate("inputs.colorCompare.new", "new"));
    out.hex_label = to_wide(translator.translate("inputs.rgbHex.hex", "Hex"));
    out.reset_to_old_utf8 = translator.translate("color.resetToOld", "Reset to old color");
    out.accept_new_utf8 = translator.translate("color.acceptNew", "Accept new color");
    return out;
}

int byte(double v) noexcept {
    return static_cast<int>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0));
}

std::array<double, 3> rgb_for(Hsv hsv) noexcept {
    auto component = [&](double offset) {
        const double k = std::fmod(offset + hsv.hue / 60.0, 6.0);
        return hsv.value * (1.0 - hsv.saturation * std::max(0.0, std::min({k, 4.0 - k, 1.0})));
    };
    return {component(5.0), component(3.0), component(1.0)};
}

bool same_rgb_bytes(const std::array<double, 3>& a, const std::array<int, 3>& b) noexcept {
    return byte(a[0]) == b[0] && byte(a[1]) == b[1] && byte(a[2]) == b[2];
}

// Mirrors stock Color.hsv() + useColorModels.ts updateHsvFromRgbX().
Hsv hsv_for(const ColorValue& value, std::optional<Hsv> previous = std::nullopt) noexcept {
    const auto rgb = value.converted_to(ColorKind::Rgb);
    const std::array<int, 3> target{byte(rgb.values[0]), byte(rgb.values[1]), byte(rgb.values[2])};
    if (previous && same_rgb_bytes(rgb_for(*previous), target)) {
        return *previous;
    }
    const double r = static_cast<double>(target[0]);
    const double g = static_cast<double>(target[1]);
    const double b = static_cast<double>(target[2]);
    const double high = std::max({r, g, b});
    const double low = std::min({r, g, b});
    const double difference = high - low;
    double hue = 0.0;
    if (difference > 0.0) {
        const double sector = high == r ? (g - b) / difference + 6.0
            : high == g ? (b - r) / difference + 2.0 : (r - g) / difference + 4.0;
        hue = std::fmod(std::round(sector * 60.0), 360.0);
    }
    Hsv next{
        hue,
        high > 0.0 ? std::round(difference * 100.0 / high) / 100.0 : 0.0,
        std::round(high * 100.0 / 255.0) / 100.0
    };
    if (previous) {
        if (same_rgb_bytes(rgb_for({previous->hue, next.saturation, next.value}), target)) {
            next.hue = previous->hue;
        }
        if (same_rgb_bytes(rgb_for({next.hue, previous->saturation, next.value}), target)) {
            next.saturation = previous->saturation;
        }
    }
    return next;
}

// Matches stock Color.hex(): always `#rrggbb` lowercase, reusing ColorValue::to_hex_string().
std::string format_rgb_hex_lower(const ColorValue& value) {
    std::string hex = value.converted_to(ColorKind::Rgb).to_hex_string();
    for (char& ch : hex) {
        if (ch >= 'A' && ch <= 'F') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return hex;
}

// Reuses ColorValue::from_hex_string() for 6-digit hex (and expanded 3-digit shorthand) while
// preserving stock Color.fromHex() strictness (optional single leading '#', no whitespace).
std::optional<ColorValue> parse_hex(std::string_view text) {
    if (!text.empty() && text.front() == '#') text.remove_prefix(1);
    if (text.size() != 3u && text.size() != 6u) return std::nullopt;
    if (text.front() == '#' || static_cast<unsigned char>(text.front()) <= ' '
        || static_cast<unsigned char>(text.back()) <= ' ') {
        return std::nullopt;
    }
    if (text.size() == 3u) {
        const char expanded[6] = {text[0], text[0], text[1], text[1], text[2], text[2]};
        return ColorValue::from_hex_string({expanded, 6u}, ColorKind::Rgb);
    }
    return ColorValue::from_hex_string(text, ColorKind::Rgb);
}

// Matches stock color-json-util.ts getTextColor() WCAG contrast over [0.9, 0.9, 0.9].
COLORREF contrast_text_for(const ColorValue& rgba) noexcept {
    auto linearize = [](double c) noexcept {
        c = std::clamp(c, 0.0, 1.0);
        return c <= 0.03928 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    };
    const double a = std::clamp(rgba.values[3], 0.0, 1.0);
    const double r = rgba.values[0] * a + 0.9 * (1.0 - a);
    const double g = rgba.values[1] * a + 0.9 * (1.0 - a);
    const double b = rgba.values[2] * a + 0.9 * (1.0 - a);
    const double lum = 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b);
    const double contrast_black = (lum + 0.05) / 0.05;
    const double contrast_white = 1.05 / (lum + 0.05);
    return contrast_black > contrast_white ? RGB(0, 0, 0) : RGB(255, 255, 255);
}

uint32_t pack_rgb(double r, double g, double b) noexcept {
    return (static_cast<uint32_t>(byte(r)) << 16u) | (static_cast<uint32_t>(byte(g)) << 8u)
        | static_cast<uint32_t>(byte(b));
}

void blit(HDC dc, const RECT& bounds, const uint32_t* pixels, int width, int height) {
    BITMAPINFO bitmap{};
    auto& header = bitmap.bmiHeader;
    header.biSize = sizeof(header);
    header.biWidth = width;
    header.biHeight = -height;
    header.biPlanes = 1;
    header.biBitCount = 32;
    header.biCompression = BI_RGB;
    ::StretchDIBits(dc, bounds.left, bounds.top, bounds.right - bounds.left, bounds.bottom - bounds.top,
        0, 0, width, height, pixels, &bitmap, DIB_RGB_COLORS, SRCCOPY);
}

std::string edit_utf8(HWND edit) {
    const int length = ::GetWindowTextLengthW(edit);
    if (length <= 0) return {};
    std::wstring wide(static_cast<size_t>(length) + 1u, L'\0');
    const int count = ::GetWindowTextW(edit, wide.data(), length + 1);
    if (count <= 0) return {};
    const int size = ::WideCharToMultiByte(CP_UTF8, 0, wide.data(), count, nullptr, 0, nullptr, nullptr);
    if (size <= 0) return {};
    std::string result(static_cast<size_t>(size), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, wide.data(), count, result.data(), size, nullptr, nullptr);
    return result;
}

void set_ascii(HWND edit, const std::string& text) {
    const std::wstring wide(text.begin(), text.end());
    ::SetWindowTextW(edit, wide.c_str());
}

struct Popup {
    ColorValue original;
    ColorValue draft;
    Hsv hsv;
    HWND owner = nullptr;
    uint64_t document = 0;
    std::string node;
    int input_id = -1;
    const QueryInlinePopupPlacement* query_placement = nullptr;
    const std::function<bool(const ColorValue&)>* commit = nullptr;
    EditorShell* shell = nullptr;
    PopupStrings strings;
    PickerColors colors{};
    std::wstring font_family;
    RECT trigger{};
    RECT viewport{};
    RECT resting_window{};
    RECT body{};
    std::optional<PopoverArrow> arrow;
    float scale = 1.0f;
    float opacity = 1.0f;
    std::optional<motion::Fade> fade;
    PaneScrollTick motion_tick;
    HWND window = nullptr;
    HWND input_window = nullptr; // Only the interactive phase owns the nested pump.
    HWND hex = nullptr;
    std::array<HWND, ChannelCount> edits{};
    std::array<HWND, 3> modes{};
    std::array<HWND, 2> samples{};
    std::array<bool, 3> allowed{};
    std::string synced_hex;
    std::array<std::optional<double>, ChannelCount> synced_values{};
    std::array<HFONT, FontCount> fonts{};
    std::array<int, FontCount> font_pixels{};
    HBRUSH background = nullptr;
    std::vector<uint32_t> surface_pixels;
    double surface_hue = -1.0;
    int drag = -1;
    int hovered_sample = -1;
    int tip_target = -1;
    bool tip_keyboard = false;
    bool tip_suppressed = false;
    bool tip_visible = false;
    uint64_t tip_deadline = 0;
    std::optional<POINT> keyboard_tip_pointer;
    bool reflow_posted = false;
    bool updating = false;
    bool closing = false;
    bool controls_subclassed = true;
    bool detached = false;

    ~Popup() {
        if (window) ::DestroyWindow(window);
        for (const auto font : fonts) if (font) ::DeleteObject(font);
        if (background) ::DeleteObject(background);
    }

    bool gray() const noexcept { return draft.kind == ColorKind::Grayscale; }
    int px(int dip) const { return static_cast<int>(std::lround(dip * scale)); }
    bool update_fonts() {
        // Chakra's body, xs inputs, small mode buttons, and compare buttons.
        constexpr std::array<int, FontCount> sizes{16, 12, 14, 16};
        constexpr std::array<int, FontCount> weights{FW_NORMAL, FW_NORMAL, FW_SEMIBOLD, FW_SEMIBOLD};
        std::array<int, FontCount> next_pixels{};
        for (size_t i = 0; i < next_pixels.size(); ++i) next_pixels[i] = std::max(1, px(sizes[i]));
        if (next_pixels == font_pixels) return true;
        std::array<HFONT, FontCount> next{};
        for (size_t i = 0; i < next.size(); ++i) {
            next[i] = ::CreateFontW(-next_pixels[i], 0, 0, 0, weights[i], FALSE, FALSE, FALSE,
                DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH,
                font_family.c_str());
            if (!next[i]) {
                for (const auto font : next) if (font) ::DeleteObject(font);
                return false;
            }
        }
        const auto old = std::exchange(fonts, next);
        font_pixels = next_pixels;
        const auto set = [&](HWND child, PopupFont role) {
            if (!child) return;
            ::SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(fonts[role]), FALSE);
            ::InvalidateRect(child, nullptr, FALSE);
        };
        for (const HWND child : modes) set(child, ModeFont);
        for (const HWND child : samples) set(child, SampleFont);
        for (const HWND child : edits) set(child, FieldFont);
        if (hex) {
            set(hex, FieldFont);
            ::SendMessageW(hex, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
        }
        for (const auto font : old) if (font) ::DeleteObject(font);
        return true;
    }
    bool update_placement(HWND owner_hwnd, const InlinePopupPlacement& placement) {
        const RECT anchor = inline_popup_screen_rect(owner_hwnd, placement.field);
        const auto area = inline_popup_work_area(owner_hwnd, anchor);
        if (!area) return false;
        const int height = allowed[1] || allowed[2] ? kRgbBodyHeight : kGrayBodyHeight;
        const float next = std::min({placement.scale,
            static_cast<float>(area->right - area->left - 2 * kBorderPixels) / kBodyWidth,
            static_cast<float>(area->bottom - area->top - 2 * kBorderPixels) / static_cast<float>(height)});
        if (next * 16.0f < 1.0f) return false;
        trigger = anchor;
        viewport = *area;
        if (next != scale) {
            scale = next;
            surface_hue = -1.0;
            if (window && ::GetCapture() == window) ::ReleaseCapture();
        }
        return true;
    }
    void hide_compare_tip() noexcept {
        if (window) ::KillTimer(window, kCompareTipTimer);
        tip_target = -1;
        tip_keyboard = false;
        tip_deadline = 0;
        keyboard_tip_pointer.reset();
        if (tip_visible) {
            tip_visible = false;
            if (shell) shell->hide_input_hint();
        }
    }
    void clear_compare_tip_hover() noexcept {
        hovered_sample = -1;
        tip_suppressed = false;
        hide_compare_tip();
    }
    void arm_compare_tip(int index, bool keyboard) noexcept {
        if (!window || index < 0 || index > 1 || closing || drag >= 0) return;
        hide_compare_tip();
        tip_target = index;
        tip_keyboard = keyboard;
        if (keyboard) {
            POINT cursor{};
            if (::GetCursorPos(&cursor)) keyboard_tip_pointer = cursor;
        }
        tip_deadline = ::GetTickCount64() + kCompareTipDelayMs;
        if (!::SetTimer(window, kCompareTipTimer, kCompareTipDelayMs, nullptr)) {
            tip_target = -1;
            tip_keyboard = false;
            tip_deadline = 0;
            keyboard_tip_pointer.reset();
        }
    }
    void on_sample_hover(int index, HWND sample_hwnd) noexcept {
        TRACKMOUSEEVENT track{sizeof(track), TME_LEAVE, sample_hwnd, 0};
        ::TrackMouseEvent(&track);
        if (hovered_sample == index) return;
        hide_compare_tip();
        hovered_sample = index;
        tip_suppressed = false;
        arm_compare_tip(index, false);
    }
    void on_sample_leave(int index) noexcept {
        if (hovered_sample != index) return;
        hovered_sample = -1;
        tip_suppressed = false;
        if (!tip_keyboard) hide_compare_tip();
    }
    void on_compare_tip_timer() {
        if (window) ::KillTimer(window, kCompareTipTimer);
        if (tip_target < 0 || tip_target > 1 || tip_deadline == 0 || closing || drag >= 0) return;
        const uint64_t now = ::GetTickCount64();
        if (now < tip_deadline) {
            if (!::SetTimer(window, kCompareTipTimer, static_cast<UINT>(tip_deadline - now), nullptr)) {
                hide_compare_tip();
            }
            return;
        }
        const HWND button = samples[static_cast<size_t>(tip_target)];
        if (!button || !::IsWindowVisible(button)) {
            hide_compare_tip();
            return;
        }
        bool still_valid = false;
        if (tip_keyboard) {
            still_valid = (::GetFocus() == button);
        } else if (hovered_sample == tip_target && !tip_suppressed) {
            POINT cursor{};
            still_valid = ::GetCursorPos(&cursor) != FALSE && ::WindowFromPoint(cursor) == button;
        }
        if (!still_valid) {
            hide_compare_tip();
            return;
        }
        RECT anchor{};
        if (::GetWindowRect(button, &anchor) && shell) {
            shell->show_output_tag_hint(
                anchor,
                tip_target == 0 ? strings.reset_to_old_utf8 : strings.accept_new_utf8
            );
            tip_visible = true;
        }
        tip_deadline = 0;
    }
    void reflow_from_owner(UINT zoom_command = 0) {
        if (!owner || !query_placement || !window || closing) return;
        clear_compare_tip_hover();
        if (!update_placement(owner, (*query_placement)(zoom_command)) || !arrange(::GetFocus())) {
            close();
        }
    }
    RECT rect(int x, int y, int w, int h) const {
        const LONG top = body.top + kBorderPixels;
        return {kBorderPixels + px(x), top + px(y), kBorderPixels + px(x + w), top + px(y + h)};
    }
    RECT hex_box() const { return rect(384, 16, 72, 24); }
    RECT surface() const { return rect(8, 104, 192, 144); }
    RECT track(Channel channel) const { return rect(250, kRowY[channel], 126, 16); }
    RECT stepper(Channel channel) const { return rect(438, kRowY[channel] - 4, 18, 24); }
    bool shows(Channel channel) const {
        return gray() ? channel == Gray : channel != Gray && (channel != Alpha || draft.kind == ColorKind::Rgba);
    }
    double read(Channel channel) const noexcept {
        switch (channel) {
            case Red: case Green: case Blue: return byte(draft.values[channel]);
            case Alpha: return std::round(draft.values[3] * 1000.0) / 10.0;
            case Hue: return hsv.hue;
            case Saturation: return std::round(hsv.saturation * 100.0);
            case Value: return std::round(hsv.value * 100.0);
            case Gray: return byte(draft.values[0]);
            default: return 0;
        }
    }
    void set_hsv(Hsv next) {
        hsv = next;
        const auto rgb = rgb_for(hsv);
        for (size_t i = 0; i < rgb.size(); ++i) draft.values[i] = static_cast<double>(byte(rgb[i])) / 255.0;
    }
    void set_channel(Channel channel, double next) {
        if (next == read(channel)) return;
        switch (channel) {
            case Red: case Green: case Blue:
                for (size_t i = 0; i < 3u; ++i) draft.values[i] = static_cast<double>(byte(draft.values[i])) / 255.0;
                draft.values[channel] = next / 255.0;
                hsv = hsv_for(draft, hsv);
                break;
            case Gray: draft.values[0] = next / 255.0; break;
            case Alpha: draft.values[3] = next / 100.0; break;
            case Hue: set_hsv({next, hsv.saturation, hsv.value}); break;
            case Saturation: set_hsv({hsv.hue, next / 100.0, hsv.value}); break;
            case Value: set_hsv({hsv.hue, hsv.saturation, next / 100.0}); break;
            default: break;
        }
    }
    void sync_hex() {
        if (gray()) {
            synced_hex.clear();
            return;
        }
        const std::string current_hex = format_rgb_hex_lower(draft);
        if (synced_hex.empty()) {
            synced_hex = current_hex;
            set_ascii(hex, current_hex);
            return;
        }
        if (current_hex == synced_hex) return;
        synced_hex = current_hex;
        const std::string existing = edit_utf8(hex);
        if (const auto parsed = parse_hex(existing); parsed && format_rgb_hex_lower(*parsed) == current_hex) {
            return;
        }
        set_ascii(hex, current_hex);
    }
    void sync_edits(HWND except = nullptr) {
        updating = true;
        if (hex != except) sync_hex();
        else if (!gray()) synced_hex = format_rgb_hex_lower(draft);
        for (size_t i = 0; i < edits.size(); ++i) {
            const auto channel = static_cast<Channel>(i);
            if (!shows(channel)) {
                synced_values[i].reset();
                continue;
            }
            const double current = read(channel);
            if (edits[i] != except && (!synced_values[i] || *synced_values[i] != current)) {
                set_ascii(edits[i], format_js_number(current));
            }
            synced_values[i] = current;
        }
        updating = false;
        ::InvalidateRect(window, nullptr, FALSE);
        for (const auto sample : samples) ::InvalidateRect(sample, nullptr, FALSE);
        for (const auto mode : modes) if (mode) ::InvalidateRect(mode, nullptr, FALSE);
    }
    void step_channel(Channel channel, double delta) {
        const int precision = channel == Alpha ? 1 : 0;
        const double next = round_half_up_to_precision(
            std::clamp(read(channel) + delta, 0.0, kMaximum[channel]),
            precision
        );
        set_channel(channel, next);
        const std::string formatted = format_js_number(next);
        updating = true;
        set_ascii(edits[channel], formatted);
        const auto end = static_cast<WPARAM>(formatted.size());
        ::SendMessageW(edits[channel], EM_SETSEL, end, static_cast<LPARAM>(end));
        synced_values[channel] = next;
        updating = false;
        sync_edits(edits[channel]);
    }
    void commit_channel_edit(Channel channel, HWND source) {
        if (updating || !source || !shows(channel)) return;
        const std::string text = edit_utf8(source);
        InputSchema number;
        number.min_value = 0.0;
        number.max_value = kMaximum[channel];
        number.precision = channel == Alpha ? 1 : 0;
        const std::optional<double> result = is_blank_number_draft(text)
            ? std::optional<double>{kDefault[channel]}
            : parse_number_draft(number, text);
        if (!result) return;
        set_channel(channel, *result);
        const std::string formatted = format_js_number(*result);
        updating = true;
        set_ascii(source, formatted);
        const auto end = static_cast<WPARAM>(formatted.size());
        ::SendMessageW(source, EM_SETSEL, end, static_cast<LPARAM>(end));
        synced_values[channel] = *result;
        updating = false;
        sync_edits(source);
    }
    void typed(int id, HWND source) {
        if (updating || !source) return;
        const std::string text = edit_utf8(source);
        if (id == kHex && !gray()) {
            if (const auto rgb = parse_hex(text)) {
                bool changed = false;
                for (size_t i = 0; i < 3u; ++i) changed |= byte(rgb->values[i]) != byte(draft.values[i]);
                if (changed) {
                    std::copy_n(rgb->values, 3, draft.values);
                    hsv = hsv_for(draft, hsv);
                    sync_edits(source);
                }
            }
        } else if (id >= kChannel && id < kChannel + static_cast<int>(ChannelCount)) {
            const auto channel = static_cast<Channel>(id - kChannel);
            if (!shows(channel)) return;
            const int precision = channel == Alpha ? 1 : 0;
            auto result = parse_number_prefix(text);
            if (!result || *result < 0.0 || *result > kMaximum[channel]) return;
            result = round_half_up_to_precision(*result, precision);
            if (*result != read(channel)) {
                set_channel(channel, *result);
                sync_edits(source);
            }
        }
    }
    void apply() {
        if (!commit || draft == original || !(*commit)(draft)) return;
        original = draft;
        if (window) ::InvalidateRect(samples[0], nullptr, FALSE);
    }

    bool restore_opacity() {
        fade.reset();
        motion_tick.stop();
        opacity = 1.0f;
        return motion::restore_opacity(window);
    }

    bool begin_fade(bool exiting, float initial) {
        if (!motion::enabled() || !motion::set_layered(window, true) || !motion::apply_opacity(window, initial)
            || (!motion_tick.active() && !motion_tick.start(window, kMotionTimer))) return false;
        opacity = initial;
        fade = motion::Fade{motion::Clock::now(), initial, exiting};
        return true;
    }

    void advance_fade() {
        if (!fade || !motion_tick.consume()) return;
        const auto next = motion::sample(*fade, motion::Clock::now(), 150.0f);
        if (!next.finished && motion_tick.request() && motion::apply_opacity(window, next.opacity)) {
            opacity = next.opacity;
            return;
        }
        if (!closing && restore_opacity()) return;
        const HWND retiring = window;
        if (!retiring) return;
        motion_tick.stop();
        if (detached && ::GetFocus() == retiring && ::GetForegroundWindow() == retiring
            && ::IsWindowVisible(owner) && ::IsWindowEnabled(owner)) {
            const auto state = reinterpret_cast<LONG_PTR>(this);
            const auto started = fade->started;
            // Pass the old focus HWND to the editor while the fading window is still alive.
            ::SetFocus(owner);
            if (::GetWindowLongPtrW(retiring, GWLP_USERDATA) != state) return;
            const auto& current = *reinterpret_cast<const Popup*>(state);
            if (!current.detached || !current.fade || current.fade->started != started) return;
        }
        ::DestroyWindow(retiring);
    }

    bool consume_closing_input(UINT message) const noexcept {
        if (detached && (message == WM_LBUTTONDOWN || message == WM_LBUTTONDBLCLK)
            && ::GetFocus() == owner && ::GetForegroundWindow() == owner) {
            INPUT_MESSAGE_SOURCE source{};
            if (::GetCurrentInputMessageSource(&source)
                && (source.deviceType == IMDT_MOUSE || source.deviceType == IMDT_TOUCH || source.deviceType == IMDT_PEN)) {
                ::SetFocus(window);
            }
        }
        return (message >= WM_MOUSEFIRST && message <= WM_MOUSELAST)
            || (message >= WM_KEYFIRST && message <= WM_KEYLAST) || message == WM_CONTEXTMENU;
    }

    void close() {
        if (closing || !window) return;
        closing = true;
        input_window = nullptr;
        clear_compare_tip_hover();
        // Stock ColorSlider passes noRepeatOnBlur and Popover onClose commits internalColor.current.
        apply();
        commit = nullptr;
        query_placement = nullptr;
        shell = nullptr;
        if (!window) return;

        const HWND capture = ::GetCapture();
        if (capture == window || (capture && ::IsChild(window, capture))) ::ReleaseCapture();
        if (::GetActiveWindow() == window && ::IsWindowVisible(owner) && ::IsWindowEnabled(owner)) {
            ::SetActiveWindow(owner);
            const HWND focus = ::GetFocus();
            if (::GetActiveWindow() == owner && (!focus || focus == window || ::IsChild(window, focus))) {
                ::SetFocus(owner);
            }
        }
        if (window && (!controls_subclassed || !begin_fade(true, opacity))) ::DestroyWindow(window);
    }

    bool arrange(HWND keep_text = nullptr) {
        hide_compare_tip();
        const auto full_px = [this](int dip) { return std::lround(dip * scale); };
        // The CSS content measures 464×256 for RGB(A), with one device pixel of outline per side.
        const LONG width = full_px(kBodyWidth) + 2 * kBorderPixels;
        const LONG height = full_px(gray() ? kGrayBodyHeight : kRgbBodyHeight) + 2 * kBorderPixels;
        const auto pos = place_popover(trigger, viewport, width, height, full_px(kPopoverGutter), full_px(kPopperPadding));
        constexpr double sqrt_two = std::numbers::sqrt2_v<double>;
        // The 8px square is rotated 45 degrees. Chakra puts its center 1px
        // inside the content edge in addition to the physical body border.
        const double radius = scale * (kArrowSize / 2.0) * sqrt_two;
        const double inset = scale + kBorderPixels;
        const double outline_shift = scale * sqrt_two;
        const LONG extent = static_cast<LONG>(std::ceil(radius + outline_shift - inset));
        const LONG gap = pos.above ? std::min(trigger.top, viewport.bottom) - (pos.y + height)
                                   : pos.y - std::max(trigger.bottom, viewport.top);
        const bool show_arrow = extent > 0 && gap >= extent;
        const LONG body_top = show_arrow && !pos.above ? extent : 0;
        body = {0, body_top, width, body_top + height};
        arrow.reset();
        if (show_arrow) {
            const double center = (static_cast<double>(trigger.left) + trigger.right) / 2.0 - pos.x;
            const double margin = scale * (kPopperPadding + kArrowSize / 2.0) + kBorderPixels;
            const double x = std::clamp(center, margin, width - margin);
            const double y = pos.above ? body.bottom - inset : body.top + inset;
            arrow = PopoverArrow{arrow_diamond(x, y, radius),
                arrow_diamond(x, y + (pos.above ? outline_shift : -outline_shift), radius)};
        }
        const LONG top = pos.y - body_top;
        resting_window = {pos.x, top, pos.x + width, top + height + (show_arrow ? extent : 0)};
        // Switching modes reuses the hidden edits. Fill them before their next show.
        sync_edits(keep_text);
        return present_pose();
    }

    bool present_pose() {
        const RECT& bounds = resting_window;
        (void)update_fonts();
        auto place = [](HWND child, const RECT& to, bool is_visible = true) {
            if (!child) return;
            ::SetWindowPos(child, nullptr, to.left, to.top, to.right - to.left, to.bottom - to.top,
                SWP_NOACTIVATE | SWP_NOZORDER | (is_visible ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));
        };
        const int count = static_cast<int>(std::ranges::count(allowed, true));
        int tab = 0;
        for (const auto mode : modes) {
            if (mode) {
                const int start = 192 * tab / count;
                const int end = 192 * ++tab / count;
                place(mode, rect(8 + start, 8, end - start, 32));
            }
        }
        const int sample_top = count > 1 ? 48 : 8;
        place(samples[0], rect(8, sample_top, 96, 48));
        place(samples[1], rect(104, sample_top, 96, 48));
        // Stock RgbHexInput: 72x24 rounded box with 4px horizontal padding and 18px line-height.
        const RECT box = hex_box();
        const int pad_x = std::max(1, px(4));
        const int pad_y = std::max(1, px(3));
        place(hex, {box.left + pad_x, box.top + pad_y,
            std::max(box.left + pad_x + 1, box.right - pad_x),
            std::max(box.top + pad_y + 1, box.bottom - pad_y)}, !gray());
        for (size_t i = 0; i < edits.size(); ++i) {
            place(edits[i], rect(385, kRowY[i] - 1, 49, 18), shows(static_cast<Channel>(i)));
        }
        // Use the same polygons for paint and input so the unused corners and gutter pass through.
        const int corner = std::max(1, px(6));
        if (!shape_popover_window(window, body, corner, arrow)) {
            arrow.reset();
            if (!shape_popover_window(window, body, corner, arrow)) ::SetWindowRgn(window, nullptr, TRUE);
        }
        if (!::SetWindowPos(window, nullptr, bounds.left, bounds.top, bounds.right - bounds.left,
            bounds.bottom - bounds.top, SWP_NOACTIVATE | SWP_NOZORDER)) return false;
        if (const HWND focused = ::GetFocus();
            !closing && focused && ::IsChild(window, focused) && !::IsWindowVisible(focused)) {
            ::SetFocus(window);
        }
        ::InvalidateRect(window, nullptr, FALSE);
        return true;
    }
    void double_click(int x, int y) {
        const POINT point{x, y};
        for (size_t i = 0; i < edits.size(); ++i) {
            const auto channel = static_cast<Channel>(i);
            if (!shows(channel)) continue;
            const RECT slider = track(channel);
            if (::PtInRect(&slider, point)) {
                set_channel(channel, kDefault[channel]);
                sync_edits();
                return;
            }
        }
        pointer(x, y, true);
    }
    void pointer(int x, int y, bool down) {
        const POINT point{x, y};
        if (down) {
            const RECT sv = surface();
            if (!gray() && ::PtInRect(&sv, point)) {
                drag = static_cast<int>(ChannelCount);
            } else {
                for (size_t i = 0; i < edits.size(); ++i) {
                    const auto channel = static_cast<Channel>(i);
                    if (!shows(channel)) continue;
                    const RECT arrows = stepper(channel);
                    if (::PtInRect(&arrows, point)) {
                        const double amount = y < (arrows.top + arrows.bottom) / 2 ? 1.0 : -1.0;
                        step_channel(channel, amount);
                        return;
                    }
                    const RECT slider = track(channel);
                    if (::PtInRect(&slider, point)) {
                        drag = static_cast<int>(i);
                        break;
                    }
                }
            }
            if (drag >= 0) ::SetCapture(window);
        }
        if (drag < 0) return;
        const auto proportion = [](int at, LONG from, LONG to) {
            return std::clamp(static_cast<double>(at - from) / static_cast<double>(std::max<LONG>(to - from, 1)), 0.0, 1.0);
        };
        if (drag == static_cast<int>(ChannelCount)) {
            const RECT bounds = surface();
            const double sat = std::round(proportion(x, bounds.left, bounds.right) * 100.0) / 100.0;
            const double val = std::round((1.0 - proportion(y, bounds.top, bounds.bottom)) * 100.0) / 100.0;
            set_hsv({hsv.hue, sat, val});
        } else {
            const auto channel = static_cast<Channel>(drag);
            const RECT bounds = track(channel);
            set_channel(channel, std::round(proportion(x, bounds.left, bounds.right) * kMaximum[channel]));
        }
        sync_edits();
    }
    void paint_surface(HDC dc) {
        constexpr int width = 192, height = 144;
        if (hsv.hue != surface_hue) {
            surface_hue = hsv.hue;
            const auto hue = rgb_for({hsv.hue, 1.0, 1.0});
            surface_pixels.resize(static_cast<size_t>(width) * height);
            for (int y = 0; y < height; ++y) {
                const double value = 1.0 - static_cast<double>(y) / (height - 1);
                for (int x = 0; x < width; ++x) {
                    const double sat = static_cast<double>(x) / (width - 1);
                    surface_pixels[static_cast<size_t>(y * width + x)] = pack_rgb(
                        std::lerp(1.0, hue[0], sat) * value, std::lerp(1.0, hue[1], sat) * value,
                        std::lerp(1.0, hue[2], sat) * value);
                }
            }
        }
        const RECT bounds = surface();
        const int saved = ::SaveDC(dc);
        if (saved) clip_rounded_box(dc, bounds, px(8));
        blit(dc, bounds, surface_pixels.data(), width, height);
        const int center_x = bounds.left + static_cast<int>(std::lround((bounds.right - bounds.left) * hsv.saturation));
        const int center_y = bounds.top + static_cast<int>(std::lround((bounds.bottom - bounds.top) * (1.0 - hsv.value)));
        const int radius = px(14);
        const HPEN outline = ::CreatePen(PS_SOLID, std::max(1, px(2)), RGB(255, 255, 255));
        if (outline && saved) {
            const auto color = rgb_for(hsv);
            ::SelectObject(dc, outline);
            ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
            ::SetDCBrushColor(dc, RGB(byte(color[0]), byte(color[1]), byte(color[2])));
            ::Ellipse(dc, center_x - radius, center_y - radius, center_x + radius, center_y + radius);
        }
        if (saved) ::RestoreDC(dc, saved);
        if (outline) ::DeleteObject(outline);
    }
    void paint_track(HDC dc, Channel channel, bool focused) {
        constexpr int width = 126, height = 16;
        std::array<uint32_t, width * height> pixels{};
        const auto rgb = draft.converted_to(ColorKind::Rgb);
        for (int x = 0; x < width; ++x) {
            const double t = static_cast<double>(x) / (width - 1);
            std::array<double, 3> color{rgb.values[0], rgb.values[1], rgb.values[2]};
            switch (channel) {
                case Red: case Green: case Blue: color[channel] = t; break;
                case Gray: color = {t, t, t}; break;
                case Hue: color = rgb_for({t * 360.0, 1.0, 1.0}); break;
                case Saturation: color = rgb_for({hsv.hue, t, hsv.value}); break;
                case Value: color = rgb_for({hsv.hue, hsv.saturation, t}); break;
                default: break;
            }
            const uint32_t packed = pack_rgb(color[0], color[1], color[2]);
            for (int y = 0; y < height; ++y) {
                const double grid = ((x / 10 + y / 10) % 2 == 0) ? (170.0 / 255.0) : 1.0;
                pixels[static_cast<size_t>(y * width + x)] = channel == Alpha
                    ? pack_rgb(std::lerp(grid, color[0], t), std::lerp(grid, color[1], t), std::lerp(grid, color[2], t))
                    : packed;
            }
        }
        const RECT bounds = track(channel);
        const int saved = ::SaveDC(dc);
        if (saved) clip_rounded_box(dc, bounds, px(6));
        blit(dc, bounds, pixels.data(), width, height);
        if (saved) ::RestoreDC(dc, saved);
        const int thumb_width = std::max(2, px(8));
        const LONG left = bounds.left + static_cast<LONG>(std::lround(
            (bounds.right - bounds.left - thumb_width) * read(channel) / kMaximum[channel]));
        const RECT thumb{left, bounds.top, left + thumb_width, bounds.bottom};
        round_box(dc, thumb, px(2), RGB(255, 255, 255), RGB(255, 255, 255));
        RECT label = rect(216, kRowY[channel] - 3, 32, 22);
        ::DrawTextW(dc, kLabels[channel], -1, &label, DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX);
        const RECT number = rect(382, kRowY[channel] - 4, 74, 24);
        round_box(dc, number, px(6), colors.surface, focused ? colors.focus : colors.outline);
        const RECT arrows = stepper(channel);
        const LONG mid = (arrows.top + arrows.bottom) / 2;
        const LONG center = (arrows.left + arrows.right) / 2;
        const LONG r = std::max(2, px(3));
        const POINT up[] = {{center - r, mid - r}, {center + r, mid - r}, {center, mid - r * 2}};
        const POINT down[] = {{center - r, mid + r}, {center + r, mid + r}, {center, mid + r * 2}};
        const auto old = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
        ::SetDCBrushColor(dc, colors.ink);
        const auto pen = ::SelectObject(dc, ::GetStockObject(NULL_PEN));
        ::Polygon(dc, up, 3);
        ::Polygon(dc, down, 3);
        ::SelectObject(dc, pen);
        ::SelectObject(dc, old);
    }
    void paint(HDC dc) {
        if (arrow) fill_arrow(dc, arrow->outline, colors.outline);
        ::FillRect(dc, &body, background);
        round_box(dc, body, px(6), colors.surface, colors.outline);
        // Cover the body border at the arrow's base so the fill is continuous.
        if (arrow) fill_arrow(dc, arrow->fill, colors.surface);
        ::SelectObject(dc, fonts[BodyFont]);
        ::SetBkMode(dc, TRANSPARENT);
        ::SetTextColor(dc, colors.ink);
        const HWND focused = ::GetFocus();
        if (!gray()) {
            RECT label = rect(216, 16, 164, 24);
            ::DrawTextW(dc, strings.hex_label.c_str(), static_cast<int>(strings.hex_label.size()), &label,
                DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX);
            round_box(dc, hex_box(), px(6), colors.surface, focused == hex ? colors.focus : colors.outline);
            paint_surface(dc);
        }
        for (size_t i = 0; i < edits.size(); ++i) {
            if (shows(static_cast<Channel>(i))) paint_track(dc, static_cast<Channel>(i), focused == edits[i]);
        }
    }
    void paint_button(const DRAWITEMSTRUCT& draw) {
        RECT area = draw.rcItem;
        const auto id = static_cast<int>(draw.CtlID);
        const bool sample = id == kOld || id == kNew;
        const auto kind = static_cast<size_t>(id - kColorMode);
        if (!sample && kind >= modes.size()) return;

        const auto is_visible = [](HWND mode) { return mode != nullptr; };
        const bool square_left = sample ? id == kNew
            : std::any_of(modes.begin(), modes.begin() + static_cast<std::ptrdiff_t>(kind), is_visible);
        const bool square_right = sample ? id == kOld
            : std::any_of(modes.begin() + static_cast<std::ptrdiff_t>(kind + 1), modes.end(), is_visible);
        ::FillRect(draw.hDC, &area, background);
        const int saved = ::SaveDC(draw.hDC);
        if (saved) clip_rounded_box(draw.hDC, area, px(8), square_left, square_right);
        const wchar_t* title = nullptr;
        COLORREF text = colors.ink;
        if (sample) {
            const auto color = (id == kOld ? original : draft).converted_to(ColorKind::Rgba);
            constexpr int width = 96, height = 48;
            std::array<uint32_t, width * height> pixels{};
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const double t = ((x / 10 + y / 10) % 2 == 0) ? 0.8 : 1.0;
                    pixels[static_cast<size_t>(y * width + x)] = pack_rgb(
                        std::lerp(t, color.values[0], color.values[3]),
                        std::lerp(t, color.values[1], color.values[3]),
                        std::lerp(t, color.values[2], color.values[3]));
                }
            }
            blit(draw.hDC, area, pixels.data(), width, height);
            text = contrast_text_for(color);
            title = id == kOld ? strings.old_label.c_str() : strings.new_label.c_str();
        } else {
            if (static_cast<size_t>(draft.kind) == kind) {
                ::SetDCBrushColor(draw.hDC, colors.selected);
                ::FillRect(draw.hDC, &area, static_cast<HBRUSH>(::GetStockObject(DC_BRUSH)));
                text = colors.selected_ink;
            }
            title = kModeLabels[kind];
        }
        ::SelectObject(draw.hDC, fonts[sample ? SampleFont : ModeFont]);
        ::SetBkMode(draw.hDC, TRANSPARENT);
        ::SetTextColor(draw.hDC, text);
        RECT text_rect = area;
        ::InflateRect(&text_rect, -std::max(1, px(4)), 0);
        ::DrawTextW(draw.hDC, title, -1, &text_rect,
            DT_SINGLELINE | DT_CENTER | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX);
        if ((draw.itemState & ODS_FOCUS) != 0) {
            ::InflateRect(&area, -2, -2);
            ::DrawFocusRect(draw.hDC, &area);
        }
        if (saved) ::RestoreDC(draw.hDC, saved);
    }
};

// Displays the hex field uppercase when unfocused (matching CSS `text-transform: uppercase`)
// while keeping the underlying EDIT buffer, UIA value, clipboard, IME, caret, and selection
// 100% native Open Sans when focused for editing.
void paint_hex_unfocused(HWND hwnd, HDC dc, const Popup& popup) {
    RECT client{};
    ::GetClientRect(hwnd, &client);
    ::FillRect(dc, &client, popup.background);

    const int length = ::GetWindowTextLengthW(hwnd);
    if (length <= 0) return;

    std::wstring text(static_cast<size_t>(length) + 1u, L'\0');
    const int count = ::GetWindowTextW(hwnd, text.data(), length + 1);
    if (count <= 0) return;
    text.resize(static_cast<size_t>(count));
    ::CharUpperBuffW(text.data(), static_cast<DWORD>(text.size()));

    const HGDIOBJ old_font = ::SelectObject(dc, popup.fonts[FieldFont]);
    ::SetBkMode(dc, TRANSPARENT);
    ::SetTextColor(dc, popup.colors.ink);
    ::DrawTextW(dc, text.c_str(), static_cast<int>(text.size()), &client,
        DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX);
    ::SelectObject(dc, old_font);
}

LRESULT CALLBACK color_control_proc(
    HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR context
) {
    if (message == WM_NCDESTROY) {
        ::RemoveWindowSubclass(hwnd, color_control_proc, id);
        return ::DefSubclassProc(hwnd, message, wparam, lparam);
    }
    const auto* popup = reinterpret_cast<const Popup*>(context);
    if (popup->closing) {
        if (message == WM_MOUSEACTIVATE) return MA_NOACTIVATE;
        if (popup->consume_closing_input(message)) return 0;
    }
    // The colour-kind buttons and the Old / New swatches are buttons in the old interface: the pointer.
    if (message == WM_SETCURSOR && !popup->closing && LOWORD(lparam) == HTCLIENT
        && (std::ranges::find(popup->modes, hwnd) != popup->modes.end()
            || std::ranges::find(popup->samples, hwnd) != popup->samples.end())) {
        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
        return TRUE;
    }
    if (hwnd != popup->hex) return ::DefSubclassProc(hwnd, message, wparam, lparam);

    if (::GetFocus() != hwnd) {
        if (message == WM_PAINT) {
            PAINTSTRUCT ps{};
            const HDC dc = ::BeginPaint(hwnd, &ps);
            paint_hex_unfocused(hwnd, dc, *popup);
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        if (message == WM_PRINTCLIENT) {
            paint_hex_unfocused(hwnd, reinterpret_cast<HDC>(wparam), *popup);
            return 0;
        }
    }

    const LRESULT result = ::DefSubclassProc(hwnd, message, wparam, lparam);
    if (message == WM_SETFOCUS) {
        ::InvalidateRect(hwnd, nullptr, FALSE);
    } else if (message == WM_KILLFOCUS
        || (message == WM_SETTEXT && ::GetFocus() != hwnd)) {
        if (::IsWindowVisible(hwnd)) {
            ::InvalidateRect(hwnd, nullptr, FALSE);
            ::UpdateWindow(hwnd);
        }
    }
    return result;
}

LRESULT CALLBACK color_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
    if (message == WM_NCCREATE) {
        const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        auto* color = static_cast<Popup*>(create->lpCreateParams);
        color->window = hwnd;
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(color));
    }
    auto* color = reinterpret_cast<Popup*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (!color) return ::DefWindowProcW(hwnd, message, wparam, lparam);
    if (color->closing) {
        if (message == WM_MOUSEACTIVATE) return MA_NOACTIVATE;
        if (message == WM_COMMAND || color->consume_closing_input(message)) return 0;
    }
    switch (message) {
        case WM_PAINT: {
            PAINTSTRUCT state{};
            const HDC dc = ::BeginPaint(hwnd, &state);
            color->paint(dc);
            ::EndPaint(hwnd, &state);
            return 0;
        }
        case WM_ERASEBKGND: return 1;
        case WM_COMMAND: {
            const int id = LOWORD(wparam);
            if (id >= kHex) {
                const UINT notice = HIWORD(wparam);
                if (notice == EN_CHANGE) color->typed(id, reinterpret_cast<HWND>(lparam));
                else if (notice == EN_SETFOCUS || notice == EN_KILLFOCUS) ::InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            if (HIWORD(wparam) != BN_CLICKED) break;
            if (id == kOld) {
                color->hide_compare_tip();
                if (color->hovered_sample == 0) color->tip_suppressed = true;
                const bool was_gray = color->gray();
                color->draft = color->original;
                color->hsv = was_gray ? hsv_for(color->draft) : hsv_for(color->draft, color->hsv);
                if (!color->arrange()) color->close();
            } else if (id == kNew) {
                color->hide_compare_tip();
                if (color->hovered_sample == 1) color->tip_suppressed = true;
                color->apply();
            } else if (id >= kColorMode && id < kOld) {
                color->hide_compare_tip();
                const bool was_gray = color->gray();
                color->draft = color->draft.converted_to(static_cast<ColorKind>(id - kColorMode));
                color->hsv = was_gray ? hsv_for(color->draft) : hsv_for(color->draft, color->hsv);
                if (!color->arrange()) color->close();
            }
            return 0;
        }
        case WM_DRAWITEM:
            color->paint_button(*reinterpret_cast<const DRAWITEMSTRUCT*>(lparam));
            return TRUE;
        case WM_CTLCOLOREDIT:
            ::SetTextColor(reinterpret_cast<HDC>(wparam), color->colors.ink);
            ::SetBkColor(reinterpret_cast<HDC>(wparam), color->colors.surface);
            return reinterpret_cast<LRESULT>(color->background);
        case WM_LBUTTONDOWN: {
            color->hide_compare_tip();
            const int x = GET_X_LPARAM(lparam);
            const int y = GET_Y_LPARAM(lparam);
            const RECT box = color->hex_box();
            if (!color->gray() && color->hex && ::PtInRect(&box, POINT{x, y})) {
                ::SetFocus(color->hex);
                return 0;
            }
            ::SetFocus(hwnd);
            color->pointer(x, y, true);
            return 0;
        }
        case WM_SETCURSOR: {
            // A channel slider's track is a pointer target in the old interface.
            POINT point{};
            if (reinterpret_cast<HWND>(wparam) != hwnd || LOWORD(lparam) != HTCLIENT || color->closing
                || !::GetCursorPos(&point) || !::ScreenToClient(hwnd, &point)) break;
            for (size_t i = 0; i < color->edits.size(); ++i) {
                const auto channel = static_cast<Channel>(i);
                const RECT slider = color->track(channel);
                if (color->shows(channel) && ::PtInRect(&slider, point)) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                    return TRUE;
                }
            }
            break;
        }
        case WM_LBUTTONDBLCLK:
            color->hide_compare_tip();
            ::SetFocus(hwnd);
            color->double_click(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam));
            return 0;
        case WM_MOUSEMOVE:
            if (color->drag >= 0) color->pointer(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam), false);
            return 0;
        case WM_LBUTTONUP:
            if (color->drag >= 0) color->pointer(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam), false);
            color->drag = -1;
            if (::GetCapture() == hwnd) ::ReleaseCapture();
            return 0;
        case WM_CAPTURECHANGED:
            color->drag = -1;
            return 0;
        case WM_TIMER:
            if (wparam == kMotionTimer) {
                color->advance_fade();
                return 0;
            }
            if (wparam == kCompareTipTimer) {
                color->on_compare_tip_timer();
                return 0;
            }
            break;
        case WM_DPICHANGED:
            if (!color->closing && !color->reflow_posted) {
                color->reflow_posted = ::PostMessageW(hwnd, kReflowMessage, 0, 0) != FALSE;
            }
            return 0;
        case kReflowMessage:
            color->reflow_posted = false;
            color->reflow_from_owner(0);
            return 0;
        case WM_ACTIVATE:
            if (LOWORD(wparam) == WA_INACTIVE && !color->closing) {
                color->clear_compare_tip_hover();
                ::PostMessageW(hwnd, kDeactivateMessage, 0, 0);
            }
            break;
        case kDeactivateMessage:
            if (::GetActiveWindow() != hwnd) color->close();
            return 0;
        case WM_CLOSE: color->close(); return 0;
        case WM_DESTROY:
            color->motion_tick.stop();
            color->clear_compare_tip_hover();
            if (color->hex && ::IsWindow(color->hex)) accessibility::set_native_name(color->hex, nullptr);
            for (const HWND edit : color->edits) {
                if (edit && ::IsWindow(edit)) accessibility::set_native_name(edit, nullptr);
            }
            break;
        case WM_NCDESTROY: {
            // While closing, the window owns the visual state after the nested pump returns.
            const std::unique_ptr<Popup> cleanup(color->detached ? color : nullptr);
            color->window = nullptr;
            color->input_window = nullptr;
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            return ::DefWindowProcW(hwnd, message, wparam, lparam);
        }
        default: break;
    }
    return ::DefWindowProcW(hwnd, message, wparam, lparam);
}

bool create_popup(Popup& popup, HINSTANCE instance) {
    WNDCLASSEXW cls{};
    cls.cbSize = sizeof(cls);
    cls.style = CS_DBLCLKS;
    cls.hInstance = instance;
    cls.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    cls.lpfnWndProc = color_proc;
    cls.lpszClassName = kWindowClass;
    if (!::RegisterClassExW(&cls) && ::GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return false;
    if (!popup.update_fonts()) return false;
    const HWND window = ::CreateWindowExW(WS_EX_TOOLWINDOW, kWindowClass, L"Color",
        WS_POPUP | WS_CLIPCHILDREN, 0, 0, 0, 0, popup.owner, nullptr, instance, &popup);
    if (!window) return false;
    const auto make = [&](const wchar_t* kind, const wchar_t* title, DWORD style, int id, HFONT child_font) {
        const auto child = ::CreateWindowExW(0, kind, title, WS_CHILD | WS_TABSTOP | style,
            0, 0, 0, 0, window, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), instance, nullptr);
        if (child) {
            ::SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(child_font), FALSE);
            popup.controls_subclassed &= ::SetWindowSubclass(child, color_control_proc, kColorControlSubclass,
                reinterpret_cast<DWORD_PTR>(&popup)) != FALSE;
        }
        return child;
    };
    if (std::ranges::count(popup.allowed, true) > 1) {
        for (size_t i = 0; i < popup.modes.size(); ++i) {
            if (!popup.allowed[i]) continue;
            popup.modes[i] = make(L"BUTTON", kModeLabels[i], BS_OWNERDRAW, kColorMode + static_cast<int>(i),
                popup.fonts[ModeFont]);
            if (!popup.modes[i]) return false;
        }
    }
    popup.samples[0] = make(L"BUTTON", popup.strings.old_label.c_str(), BS_OWNERDRAW, kOld, popup.fonts[SampleFont]);
    popup.samples[1] = make(L"BUTTON", popup.strings.new_label.c_str(), BS_OWNERDRAW, kNew, popup.fonts[SampleFont]);
    popup.hex = make(L"EDIT", L"", ES_AUTOHSCROLL, kHex, popup.fonts[FieldFont]);
    if (!popup.samples[0] || !popup.samples[1] || !popup.hex) return false;
    ::SendMessageW(popup.hex, EM_SETLIMITTEXT, 12, 0);
    ::SendMessageW(popup.hex, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
    accessibility::set_native_name(popup.hex, popup.strings.hex_label.c_str());
    for (size_t i = 0; i < popup.edits.size(); ++i) {
        popup.edits[i] = make(L"EDIT", L"", ES_AUTOHSCROLL, kChannel + static_cast<int>(i), popup.fonts[FieldFont]);
        if (!popup.edits[i]) return false;
        ::SendMessageW(popup.edits[i], EM_SETLIMITTEXT, 24, 0);
        accessibility::set_native_name(popup.edits[i], kLabels[i]);
    }
    return true;
}

struct FadingPopupSearch {
    HWND owner;
    uint64_t document;
    std::string_view node;
    int input_id;
    const std::array<bool, 3>& allowed;
    Popup* match = nullptr;
};

Popup* detached_popup(HWND owner, HWND window) noexcept {
    if (!window || ::GetWindow(window, GW_OWNER) != owner) return nullptr;
    wchar_t name[256]{};
    if (!::GetClassNameW(window, name, static_cast<int>(std::size(name))) || std::wstring_view(name) != kWindowClass) {
        return nullptr;
    }
    auto* popup = reinterpret_cast<Popup*>(::GetWindowLongPtrW(window, GWLP_USERDATA));
    return popup && popup->detached ? popup : nullptr;
}

BOOL CALLBACK find_fading_popup(HWND window, LPARAM parameter) {
    auto& search = *reinterpret_cast<FadingPopupSearch*>(parameter);
    auto* popup = detached_popup(search.owner, window);
    if (!popup || popup->document != search.document || popup->node != search.node
        || popup->input_id != search.input_id || popup->allowed != search.allowed) return TRUE;
    search.match = popup;
    return FALSE;
}

} // namespace

bool is_inline_color_fade_window(HWND owner, HWND window) noexcept {
    return detached_popup(owner, window) != nullptr;
}

std::optional<MSG> edit_inline_color(
    HWND owner, HINSTANCE instance, uint64_t document, std::string_view node,
    const InputSchema& input, ColorValue initial,
    const QueryInlinePopupPlacement& placement, const std::function<bool(const ColorValue&)>& apply,
    EditorShell& shell, const I18nTranslator& translator, const ThemePalette& theme
) {
    std::array<bool, 3> allowed{};
    for (size_t i = 0; i < allowed.size(); ++i) allowed[i] = is_color_channel_count_allowed(input, kModeChannels[i]);
    const auto first_kind = std::ranges::find(allowed, true);
    if (first_kind == allowed.end()) return std::nullopt;

    FadingPopupSearch search{owner, document, node, input.id, allowed};
    ::EnumThreadWindows(::GetCurrentThreadId(), find_fading_popup, reinterpret_cast<LPARAM>(&search));
    auto state = search.match ? std::unique_ptr<Popup>(search.match) : std::make_unique<Popup>();
    auto& popup = *state;
    popup.detached = false;
    popup.fade.reset();
    popup.motion_tick.stop();
    const float initial_opacity = popup.window ? popup.opacity : 0.0f;
    popup.original = initial;
    popup.draft = allowed[static_cast<size_t>(initial.kind)] ? initial
        : initial.converted_to(static_cast<ColorKind>(first_kind - allowed.begin()));
    popup.hsv = hsv_for(popup.draft);
    popup.owner = owner;
    popup.document = document;
    popup.node = node;
    popup.input_id = input.id;
    popup.query_placement = &placement;
    popup.commit = &apply;
    popup.shell = &shell;
    popup.allowed = allowed;
    popup.synced_values.fill(std::nullopt);
    popup.synced_hex.clear();
    if (popup.font_family != shell.body_font_face()) {
        popup.font_family = shell.body_font_face();
        popup.font_pixels.fill(0);
    }
    const auto colors = resolve_picker_colors(theme);
    if (!popup.background || popup.colors.surface != colors.surface) {
        const HBRUSH brush = ::CreateSolidBrush(colors.surface);
        if (!brush) return std::nullopt;
        if (const auto old = std::exchange(popup.background, brush)) ::DeleteObject(old);
    }
    popup.colors = colors;
    const auto previous_strings = std::exchange(popup.strings, resolve_strings(translator));
    if (popup.window) {
        if (popup.strings.old_label != previous_strings.old_label) {
            ::SetWindowTextW(popup.samples[0], popup.strings.old_label.c_str());
        }
        if (popup.strings.new_label != previous_strings.new_label) {
            ::SetWindowTextW(popup.samples[1], popup.strings.new_label.c_str());
        }
        if (popup.strings.hex_label != previous_strings.hex_label) {
            accessibility::set_native_name(popup.hex, popup.strings.hex_label.c_str());
        }
    }
    if (!popup.update_placement(owner, placement(0)) || (!popup.window && !create_popup(popup, instance))) {
        return std::nullopt;
    }
    popup.closing = false;
    if ((!popup.begin_fade(false, initial_opacity) && !popup.restore_opacity()) || !popup.arrange()) {
        return std::nullopt;
    }
    const HWND window = popup.window;
    popup.input_window = window;
    if (popup.fade) {
        motion::present_first_frame(window);
        popup.fade->started = motion::Clock::now();
    }
    ::ShowWindow(window, SW_SHOW);
    if (popup.input_window) ::SetFocus(window);
    auto outside_press = pump_inline_popup(popup.input_window, popup.trigger, [&](MSG& msg) {
        if (msg.message == WM_MOUSEMOVE) {
            if (popup.keyboard_tip_pointer
                && msg.pt.x == popup.keyboard_tip_pointer->x
                && msg.pt.y == popup.keyboard_tip_pointer->y) {
                dispatch_popup_message(msg);
                return;
            }
            if (msg.hwnd == popup.samples[0]) popup.on_sample_hover(0, msg.hwnd);
            else if (msg.hwnd == popup.samples[1]) popup.on_sample_hover(1, msg.hwnd);
            else if (popup.hovered_sample >= 0 || popup.tip_visible || popup.tip_target >= 0) {
                popup.clear_compare_tip_hover();
            }
        } else if (msg.message == WM_MOUSELEAVE) {
            if (msg.hwnd == popup.samples[0]) popup.on_sample_leave(0);
            else if (msg.hwnd == popup.samples[1]) popup.on_sample_leave(1);
        } else if (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK
            || msg.message == WM_RBUTTONDOWN || msg.message == WM_MBUTTONDOWN
            || msg.message == WM_NCLBUTTONDOWN) {
            popup.hide_compare_tip();
            if (msg.hwnd == popup.samples[0] || msg.hwnd == popup.samples[1]) {
                popup.tip_suppressed = true;
            }
        } else if (msg.message == WM_MOUSEWHEEL) {
            popup.hide_compare_tip();
        } else if (msg.message == WM_KEYDOWN && (::GetKeyState(VK_MENU) & 0x8000) == 0
            && !accessibility::native_text_composing(msg.hwnd)) {
            const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
            const int id = msg.hwnd == window ? 0 : ::GetDlgCtrlID(msg.hwnd);
            if (const UINT zoom = match_editor_zoom_accelerator(msg.wParam, query_key_modifiers())) {
                popup.reflow_from_owner(zoom);
                return;
            }
            if (ctrl && (::GetKeyState(VK_SHIFT) & 0x8000) == 0 && msg.wParam == 'A' && id >= kHex) {
                ::SendMessageW(msg.hwnd, EM_SETSEL, 0, -1);
                return;
            }
            if (!ctrl && msg.wParam == VK_ESCAPE) {
                popup.close();
                return;
            }
            if (!ctrl && msg.wParam == VK_TAB) {
                popup.hide_compare_tip();
                const BOOL back = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
                const HWND child = msg.hwnd == window ? nullptr : msg.hwnd;
                if (const HWND next = ::GetNextDlgTabItem(window, child, back)) {
                    ::SetFocus(next);
                    if (next == popup.samples[0]) popup.arm_compare_tip(0, true);
                    else if (next == popup.samples[1]) popup.arm_compare_tip(1, true);
                }
                return;
            }
            if (!ctrl && msg.wParam == VK_RETURN) {
                popup.hide_compare_tip();
                if (id >= kColorMode && id <= kNew) {
                    ::SendMessageW(msg.hwnd, BM_CLICK, 0, 0);
                    return;
                }
                if (id >= kChannel && id < kChannel + static_cast<int>(ChannelCount)) {
                    popup.commit_channel_edit(static_cast<Channel>(id - kChannel), msg.hwnd);
                    return;
                }
                if (id == kHex) return;
            }
            if (!ctrl && (msg.wParam == VK_UP || msg.wParam == VK_DOWN)
                && id >= kChannel && id < kChannel + static_cast<int>(ChannelCount)) {
                popup.hide_compare_tip();
                popup.step_channel(
                    static_cast<Channel>(id - kChannel),
                    msg.wParam == VK_UP ? 1.0 : -1.0
                );
                return;
            }
            if (msg.wParam == VK_SPACE && (msg.hwnd == popup.samples[0] || msg.hwnd == popup.samples[1])) {
                popup.hide_compare_tip();
            }
        }
        dispatch_popup_message(msg);
    });
    if (popup.window && popup.closing && popup.fade) {
        popup.detached = true;
        (void)state.release();
    }
    return outside_press;
}

} // namespace cn::app
