#include "platform/filter_library_dialog.hpp"

#include "platform/edit_cue.hpp"
#include "platform/editor_scale.hpp"
#include "platform/inline_dropdown_popup.hpp"
#include "platform/modal_paint_buffer.hpp"
#include "render/inline_node_fields.hpp"

#include <commctrl.h>
#include <windowsx.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <string_view>
#include <utility>

namespace cn::app {
namespace {

constexpr wchar_t kFilterModalClassName[] = L"ChaiNNerCFilterLibraryModalWnd";
constexpr wchar_t kFilterRowsClassName[] = L"ChaiNNerCFilterLibraryRowsWnd";
constexpr UINT kWmFilterRefreshState = WM_APP + 40;
constexpr UINT kWmFilterRefreshLocale = WM_APP + 41;
constexpr UINT_PTR kCardsSubclass = 1;
constexpr UINT_PTR kButtonSubclass = 2;
constexpr UINT_PTR kListSubclass = 3;
constexpr UINT kRowNameFormat = DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS;
constexpr UINT kRowCountFormat = DT_RIGHT | DT_VCENTER | DT_SINGLELINE;

constexpr int kCtrlSearch = 8501;
constexpr int kCtrlViewLibrary = 8502;
constexpr int kCtrlViewAddFile = 8503;
constexpr int kCtrlShelves = 8504;
constexpr int kCtrlCards = 8505;
constexpr int kCtrlAction = 8506;
constexpr int kCtrlFavourite = 8507;
constexpr int kCtrlWebsite = 8508;
constexpr int kCtrlPick = 8509;
constexpr int kCtrlPlaceCancel = 8510;
constexpr int kCtrlPlaceInstall = 8511;
constexpr int kCtrlJobCancel = 8512;
constexpr int kCtrlClose = 8513;
constexpr int kCtrlRetry = 8514;
constexpr int kCtrlRemove = 8515;
constexpr int kCtrlRemoveDeps = 8516;
constexpr int kCtrlRemoveConfirm = 8517;
constexpr int kCtrlRemoveCancel = 8518;
constexpr int kCtrlPickFolder = 8519;
constexpr int kCtrlViewManage = 8520;
constexpr int kCtrlManageSearch = 8521;
constexpr int kCtrlManageNodes = 8522;
constexpr int kCtrlManageEntries = 8523;
constexpr int kCtrlMove = 8524;
constexpr int kCtrlRenameEntry = 8525;
constexpr int kCtrlHide = 8526;
constexpr int kCtrlRemoveFilter = 8527;
constexpr int kCtrlRenameNode = 8528;
constexpr int kCtrlDeleteNode = 8529;
constexpr int kCtrlPanelEdit = 8530;
constexpr int kCtrlPanelOk = 8531;
constexpr int kCtrlPanelAlt = 8532;
constexpr int kCtrlPanelCancel = 8533;
// A placement row's controls: kCtrlRowBase + row * kRowStride + part.
constexpr int kCtrlRowBase = 9000;
constexpr int kRowStride = 8;
constexpr int kRowNode = 1;
constexpr int kRowNewName = 2;
constexpr int kRowLabel = 3;
constexpr int kRowHide = 4;

// DependencyDialog's modal geometry (CSS px): header 62, footer 72, body padding 24.
constexpr int kModalPreferredWidthCss = 1000;
constexpr int kModalHeaderHeightCss = 62;
constexpr int kModalFooterHeightCss = 72;
constexpr int kModalBodyPadXCss = 24;
constexpr int kControlHeightCss = 32;
constexpr int kGapCss = 12;
constexpr int kShelvesWidthCss = 200;
constexpr int kDetailsWidthCss = 280;
constexpr int kCardHeightCss = 56;
constexpr int kShelfHeightCss = 28;
constexpr int kEntryHeightCss = 48;
constexpr int kRowHeightCss = 60;
constexpr int kLineHeightCss = 22;
constexpr int kDetailsNameHeightCss = 34;
constexpr int kShelfSeparator = 4;   // the list's separator row between Recent and the categories
constexpr float kGreyedOpacity = 0.45f;

struct ScopedFlag {
    bool& flag;
    bool prev;
    explicit ScopedFlag(bool& f, bool val = true) noexcept : flag(f), prev(f) { flag = val; }
    ~ScopedFlag() { flag = prev; }
    ScopedFlag(const ScopedFlag&) = delete;
    ScopedFlag& operator=(const ScopedFlag&) = delete;
};

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string wide_to_utf8(std::wstring_view s) {
    if (s.empty()) return {};
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::string window_text_utf8(HWND control) {
    const int length = ::GetWindowTextLengthW(control);
    if (length <= 0) return {};
    std::wstring text(static_cast<size_t>(length) + 1u, L'\0');
    const int copied = ::GetWindowTextW(control, text.data(), length + 1);
    text.resize(static_cast<size_t>(std::max(0, copied)));
    return wide_to_utf8(text);
}

void set_window_text_utf8(HWND control, std::string_view text) {
    ::SetWindowTextW(control, utf8_to_wide(text).c_str());
}

UINT query_dpi(HWND hwnd) noexcept {
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    static const GetDpiForWindowFn fn = []() noexcept -> GetDpiForWindowFn {
        if (HMODULE user32 = ::GetModuleHandleW(L"user32.dll")) {
            return reinterpret_cast<GetDpiForWindowFn>(
                reinterpret_cast<uintptr_t>(::GetProcAddress(user32, "GetDpiForWindow"))
            );
        }
        return nullptr;
    }();
    if (fn && hwnd) {
        const UINT d = fn(hwnd);
        if (d >= 48u && d <= 480u) return d;
    }
    if (HDC hdc = ::GetDC(hwnd)) {
        const int px = ::GetDeviceCaps(hdc, LOGPIXELSX);
        ::ReleaseDC(hwnd, hdc);
        if (px >= 48 && px <= 480) return static_cast<UINT>(px);
    }
    return 96u;
}

int dp(int css_px, UINT dpi) noexcept {
    return ::MulDiv(css_px, static_cast<int>(dpi), 96);
}

COLORREF to_colorref(RgbaColor c) noexcept {
    return RGB(c.r8(), c.g8(), c.b8());
}

COLORREF blend_rgb(COLORREF a, COLORREF b, float t) noexcept {
    const float u = 1.0f - t;
    const int r = std::clamp(static_cast<int>(std::lround(GetRValue(a) * u + GetRValue(b) * t)), 0, 255);
    const int g = std::clamp(static_cast<int>(std::lround(GetGValue(a) * u + GetGValue(b) * t)), 0, 255);
    const int bl = std::clamp(static_cast<int>(std::lround(GetBValue(a) * u + GetBValue(b) * t)), 0, 255);
    return RGB(r, g, bl);
}

HFONT create_ui_font(UINT dpi, int css_px, int weight, const wchar_t* face, DWORD pitch = DEFAULT_PITCH | FF_SWISS) noexcept {
    return ::CreateFontW(-dp(css_px, dpi), 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, pitch, face);
}

void fill_rect_solid(HDC hdc, const RECT& rc, COLORREF col) noexcept {
    HBRUSH br = ::CreateSolidBrush(col);
    ::FillRect(hdc, &rc, br);
    ::DeleteObject(br);
}

void draw_round_box(HDC hdc, const RECT& rc, int radius, COLORREF fill, std::optional<COLORREF> border = std::nullopt,
    int border_w = 1) noexcept {
    HBRUSH br = ::CreateSolidBrush(fill);
    HPEN pen = border ? ::CreatePen(PS_SOLID, border_w, *border) : nullptr;
    HGDIOBJ old_br = ::SelectObject(hdc, br);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen ? static_cast<HGDIOBJ>(pen) : ::GetStockObject(NULL_PEN));
    ::RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, radius * 2, radius * 2);
    ::SelectObject(hdc, old_br);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(br);
    if (pen) ::DeleteObject(pen);
}

// SettingsDialog's apply_window_theme: uxtheme's SetWindowTheme, looked up at run time.
void apply_window_theme(HWND hwnd, const wchar_t* sub_app_name) noexcept {
    if (!hwnd || !::IsWindow(hwnd)) return;
    using SetWindowThemeFn = HRESULT(WINAPI*)(HWND, LPCWSTR, LPCWSTR);
    static const SetWindowThemeFn fn = []() noexcept -> SetWindowThemeFn {
        HMODULE mod = ::GetModuleHandleW(L"uxtheme.dll");
        if (!mod) mod = ::LoadLibraryW(L"uxtheme.dll");
        if (!mod) return nullptr;
        return reinterpret_cast<SetWindowThemeFn>(reinterpret_cast<uintptr_t>(::GetProcAddress(mod, "SetWindowTheme")));
    }();
    if (fn) (void)fn(hwnd, sub_app_name, nullptr);
}

// DependencyDialog's draw_chevron (pointing down).
void draw_chevron_down(HDC hdc, const RECT& rc, COLORREF col, UINT dpi) noexcept {
    const int cx = (rc.left + rc.right) / 2;
    const int cy = (rc.top + rc.bottom) / 2;
    const int dx = std::max(3, ::MulDiv(4, static_cast<int>(dpi), 96));
    const int dy = std::max(2, ::MulDiv(3, static_cast<int>(dpi), 96));
    HPEN pen = ::CreatePen(PS_SOLID, std::max(1, ::MulDiv(2, static_cast<int>(dpi), 96)), col);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    ::MoveToEx(hdc, cx - dx, cy - dy / 2, nullptr);
    ::LineTo(hdc, cx, cy + dy);
    ::LineTo(hdc, cx + dx, cy - dy / 2);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(pen);
}

void draw_text(HDC hdc, std::string_view text, RECT rc, UINT format) {
    const std::wstring w = utf8_to_wide(text);
    ::DrawTextW(hdc, w.c_str(), static_cast<int>(w.size()), &rc, format | DT_NOPREFIX);
}

// The box one line of draw_text occupies inside rc: the text's own width (cut to rc) and the font's line height,
// placed by the format's horizontal alignment and centred vertically (DT_VCENTER).
RECT drawn_text_box(HDC hdc, HFONT font, std::string_view text, const RECT& rc, UINT format) {
    const std::wstring w = utf8_to_wide(text);
    RECT calc{};
    const HGDIOBJ old = ::SelectObject(hdc, font);
    ::DrawTextW(hdc, w.c_str(), static_cast<int>(w.size()), &calc, DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX);
    ::SelectObject(hdc, old);
    const LONG width = std::min(calc.right - calc.left, rc.right - rc.left);
    const LONG height = calc.bottom - calc.top;
    const LONG left = (format & DT_RIGHT) != 0 ? rc.right - width : rc.left;
    const LONG top = rc.top + (rc.bottom - rc.top - height) / 2;
    return {left, top, left + width, top + height};
}

std::string join(const std::vector<std::string>& items, std::string_view separator) {
    std::string out;
    for (const std::string& item : items) {
        if (!out.empty()) out += separator;
        out += item;
    }
    return out;
}

std::string path_utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

HWND create_child(HWND parent, HINSTANCE instance, const wchar_t* cls, DWORD style, DWORD ex_style, int id) {
    return ::CreateWindowExW(ex_style, cls, L"", WS_CHILD | style, 0, 0, 10, 10, parent,
        reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), instance, nullptr);
}

void move_child(HWND child, int x, int y, int w, int h, bool visible) {
    if (!child) return;
    ::SetWindowPos(child, nullptr, x, y, std::max(1, w), std::max(1, h), SWP_NOZORDER | SWP_NOACTIVATE);
    ::ShowWindow(child, visible ? SW_SHOWNA : SW_HIDE);
}

// The Manage view's Remove filter asks filter_remove_offer about a package it knows by identifier only.
FilterCatalogEntry installed_package(const std::string& identifier) {
    FilterCatalogEntry entry;
    entry.identifier = identifier;
    entry.status = FilterStatus::Installed;
    return entry;
}

FilterJobKind kind_of_last(const FilterJobSnapshot& snapshot) noexcept {
    return snapshot.last ? snapshot.last->kind : FilterJobKind::Catalog;
}

FilterText job_text(FilterJobKind kind) noexcept {
    switch (kind) {
        case FilterJobKind::Catalog: return {"filterLibrary.job.catalog", "Loading the catalog..."};
        case FilterJobKind::Layout: return {"filterLibrary.job.layout", "Loading the node layout..."};
        case FilterJobKind::Stage: return {"filterLibrary.job.stage", "Downloading, checking and test-loading..."};
        case FilterJobKind::Update: return {"filterLibrary.job.update", "Downloading, checking and test-loading the update..."};
        case FilterJobKind::Commit: return {"filterLibrary.job.commit", "Installing; the node list reloads..."};
        case FilterJobKind::Discard: return {"filterLibrary.job.discard", "Discarding the download..."};
        case FilterJobKind::Remove: return {"filterLibrary.job.remove", "Removing..."};
        case FilterJobKind::SetLayout: return {"filterLibrary.job.setLayout", "Saving the node layout..."};
        case FilterJobKind::Cancel: return {"filterLibrary.job.cancel", "Cancelling..."};
    }
    return {"filterLibrary.job.catalog", "Loading the catalog..."};
}

// Chakra's placeholder colour over a text field, not the system grey of a cue banner.
COLORREF field_placeholder_ink(const ThemePalette& theme) {
    const auto ink = inline_text_ink(theme.is_light, true);
    return blend_rgb(to_colorref(filter_control_paint(theme, FilterControlKind::Field, {}).fill), to_colorref(ink), ink.a);
}

FilterError placeholder_error() {
    FilterError error;
    error.message = "Could not show a text field's placeholder.";
    return error;
}

} // namespace

FilterLibraryDialog::~FilterLibraryDialog() {
    destroy_placement_rows();
    if (modal_hwnd_) {
        ::DestroyWindow(modal_hwnd_);
        modal_hwnd_ = nullptr;
    }
    destroy_theme_resources();
}

std::string FilterLibraryDialog::tr(FilterText text) const {
    return translator_.translate(text.key, text.english);
}

std::string FilterLibraryDialog::tr(std::string_view key, std::string_view fallback) const {
    return translator_.translate(key, fallback);
}

std::string FilterLibraryDialog::tr_format(std::string_view key, std::string_view fallback,
    std::initializer_list<std::pair<std::string_view, std::string_view>> vars) const {
    return translator_.translate_format(key, fallback, vars);
}

std::string FilterLibraryDialog::shelf_label(const FilterShelfRow& row) const {
    switch (row.shelf) {
        case FilterShelf::All: return tr("filterLibrary.shelves.all", "All");
        case FilterShelf::Installed: return tr("filterLibrary.shelves.installed", "Installed");
        case FilterShelf::Favourites: return tr("filterLibrary.shelves.favourites", "Favourites");
        case FilterShelf::Recent: return tr("filterLibrary.shelves.recent", "Recent");
        case FilterShelf::Category:
            return row.category.empty() ? tr("filterLibrary.shelves.uncategorised", "Other") : row.category;
    }
    return {};
}

void FilterLibraryDialog::request_close() noexcept {
    close_requested_ = true;
    if (modal_hwnd_) ::PostMessageW(modal_hwnd_, WM_NULL, 0, 0);
}

bool FilterLibraryDialog::close_blocked() const noexcept {
    // A commit, removal or layout change restarts the worker: the dialog waits for it (DependencyDialog's
    // mutation_blocks_close). A stage or update is cancelled instead (close_from_user).
    return snapshot_.in_progress && filter_job_restarts_worker(snapshot_.kind);
}

void FilterLibraryDialog::close_from_user() {
    if (close_requested_ || close_blocked() || close_pending_) return;
    if (snapshot_.in_progress && (snapshot_.kind == FilterJobKind::Stage || snapshot_.kind == FilterJobKind::Update)) {
        // The update dialog's rule: closing during the download cancels it; the dialog closes once it ended,
        // and a stage that finished before the cancel reached it is discarded first.
        close_pending_ = true;
        (void)callbacks_.request_job(make_filter_cancel_job());
        return;
    }
    // A catalog, layout or discard job goes on without the dialog; its result is not needed.
    if (!snapshot_.in_progress && page_ == Page::Placement && stage_) {
        // A staged download is never left behind: Close discards it, as Cancel does.
        close_pending_ = true;
        discard_placement();
        return;
    }
    request_close();
}

void FilterLibraryDialog::notify_backend_updated(uint64_t revision, bool backend_ready) {
    if (!modal_hwnd_ || close_requested_ || (revision == seen_revision_ && backend_ready == backend_ready_)) return;
    seen_revision_ = revision;
    backend_ready_ = backend_ready;
    ::PostMessageW(modal_hwnd_, kWmFilterRefreshState, 0, 0);
}

void FilterLibraryDialog::notify_theme_updated(const ThemePalette& theme) {
    if (theme_ == theme) return;
    theme_ = theme;
    rebuild_theme_resources();
    (void)backdrop_.set_shadow({theme_.is_light, dpi_});
    // The controls held the fonts just replaced.
    apply_control_texts();
    if (modal_hwnd_) ::RedrawWindow(modal_hwnd_, nullptr, nullptr, RDW_ERASE | RDW_INVALIDATE | RDW_ALLCHILDREN);
}

void FilterLibraryDialog::notify_editor_zoom(float editor_zoom) {
    if (!modal_hwnd_ || editor_zoom == editor_zoom_) return;
    editor_zoom_ = editor_zoom;
    sync_owner_bounds();
}

void FilterLibraryDialog::notify_translator_updated(I18nTranslator translator) {
    translator_ = std::move(translator);
    if (modal_hwnd_) ::PostMessageW(modal_hwnd_, kWmFilterRefreshLocale, 0, 0);
}

void FilterLibraryDialog::show_modal(
    HINSTANCE hinstance,
    HWND owner_hwnd,
    const ThemePalette& initial_theme,
    I18nTranslator initial_translator,
    const FilterLibraryHostCallbacks& callbacks,
    const wchar_t* body_font_face,
    float editor_zoom,
    std::string initial_identifier
) {
    if (modal_hwnd_ || !editor_renderer_screen_rect(owner_hwnd)) return;

    hinstance_ = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    owner_hwnd_ = owner_hwnd;
    body_font_face_ = body_font_face;
    theme_ = initial_theme;
    translator_ = std::move(initial_translator);
    callbacks_ = callbacks;
    editor_zoom_ = editor_zoom;
    dpi_ = editor_css_dpi(query_dpi(owner_hwnd_), editor_zoom_);

    page_ = Page::Library;
    snapshot_ = callbacks_.snapshot();
    seen_seq_ = snapshot_.seq;
    seen_cancel_seq_ = snapshot_.cancel_seq;
    seen_revision_ = snapshot_.revision;
    catalog_ = snapshot_.catalog;
    layout_ = snapshot_.layout;
    favourites_ = callbacks_.read_list(kFilterFavouritesStorageKey);
    recent_ = callbacks_.read_list(kFilterRecentStorageKey);
    shelf_index_ = 0;
    selected_id_.clear();
    pending_selection_ = std::move(initial_identifier);
    backend_ready_ = callbacks_.backend_ready();
    catalog_failed_ = false;
    remove_confirming_ = false;
    remove_unused_dependencies_ = true;
    hovered_button_ = nullptr;
    node_choice_open_ = nullptr;
    manage_node_name_.clear();
    manage_entry_id_.clear();
    manage_panel_ = ManagePanel::None;
    stage_.reset();
    placement_.reset();
    placement_problems_.clear();
    placement_wanted_ = false;
    close_pending_ = false;
    close_requested_ = false;
    clear_message();

    WNDCLASSEXW existing{};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kFilterModalClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &FilterLibraryDialog::modal_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = kFilterModalClassName;
        if (!::RegisterClassExW(&wc)) return;
    }
    existing = {};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kFilterRowsClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &FilterLibraryDialog::rows_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = kFilterRowsClassName;
        if (!::RegisterClassExW(&wc)) return;
    }

    rebuild_theme_resources();
    const std::wstring wtitle = utf8_to_wide(tr("filterLibrary.title", "Filter Library"));
    modal_hwnd_ = ::CreateWindowExW(WS_EX_CONTROLPARENT | WS_EX_ACCEPTFILES, kFilterModalClassName, wtitle.c_str(),
        WS_POPUP | WS_CLIPCHILDREN, 0, 0, 1, 1, owner_hwnd_, nullptr, hinstance_, this);
    if (!modal_hwnd_) {
        destroy_theme_resources();
        return;
    }
    create_controls();
    apply_control_texts();
    place_modal_bounds();
    refresh_shelves();
    refresh_cards(true);

    const BOOL owner_was_enabled = ::IsWindowEnabled(owner_hwnd_);
    const bool have_backdrop = owner_was_enabled
        && backdrop_.open(owner_hwnd_, modal_hwnd_, hinstance_, {theme_.is_light, dpi_});
    const bool owner_disabled = owner_was_enabled && !have_backdrop;
    if (owner_disabled) ::EnableWindow(owner_hwnd_, FALSE);

    ::ShowWindow(modal_hwnd_, SW_SHOW);
    ::SetForegroundWindow(modal_hwnd_);
    ::SetFocus(search_hwnd_);

    // The catalog first, then the layout, once the backend is ready (filter_next_load_step).
    apply_job_state();

    MSG msg{};
    bool saw_quit = false;
    WPARAM quit_code = 0;
    while (!close_requested_ && modal_hwnd_ != nullptr && ::IsWindow(modal_hwnd_)) {
        const BOOL gm = ::GetMessageW(&msg, nullptr, 0, 0);
        if (gm <= 0) {
            if (gm == 0) {
                saw_quit = true;
                quit_code = msg.wParam;
            }
            break;
        }
        if (translate_editor_menu(owner_hwnd_, msg) || handle_modal_key_down(msg)) continue;
        if (::IsDialogMessageW(modal_hwnd_, &msg)) continue;
        ::TranslateMessage(&msg);
        ::DispatchMessageW(&msg);
    }

    backdrop_.close();
    if (owner_hwnd_ && ::IsWindow(owner_hwnd_) && owner_was_enabled) {
        if (owner_disabled) ::EnableWindow(owner_hwnd_, TRUE);
        ::SetActiveWindow(owner_hwnd_);
        ::SetFocus(owner_hwnd_);
    }
    destroy_placement_rows();
    if (modal_hwnd_ && ::IsWindow(modal_hwnd_)) ::DestroyWindow(modal_hwnd_);
    modal_hwnd_ = nullptr;
    search_hwnd_ = view_library_hwnd_ = view_add_file_hwnd_ = shelves_hwnd_ = cards_hwnd_ = nullptr;
    action_hwnd_ = favourite_hwnd_ = website_hwnd_ = pick_hwnd_ = rows_hwnd_ = nullptr;
    place_cancel_hwnd_ = place_install_hwnd_ = job_cancel_hwnd_ = close_hwnd_ = retry_hwnd_ = nullptr;
    remove_hwnd_ = remove_confirm_hwnd_ = remove_cancel_hwnd_ = remove_deps_hwnd_ = nullptr;
    hovered_button_ = node_choice_open_ = nullptr;
    view_manage_hwnd_ = manage_search_hwnd_ = manage_nodes_hwnd_ = manage_entries_hwnd_ = nullptr;
    move_hwnd_ = rename_entry_hwnd_ = hide_hwnd_ = remove_filter_hwnd_ = rename_node_hwnd_ = delete_node_hwnd_ = nullptr;
    panel_edit_hwnd_ = panel_ok_hwnd_ = panel_alt_hwnd_ = panel_cancel_hwnd_ = nullptr;
    manage_nodes_.clear();
    manage_entries_.clear();
    cards_.clear();
    catalog_.reset();
    layout_.reset();
    snapshot_ = {};
    destroy_theme_resources();

    if (saw_quit) ::PostQuitMessage(static_cast<int>(quit_code));
}

void FilterLibraryDialog::sync_owner_bounds() {
    if (!modal_hwnd_ || close_requested_) return;
    const UINT next = editor_css_dpi(query_dpi(owner_hwnd_), editor_zoom_);
    if (next != dpi_) {
        dpi_ = next;
        rebuild_theme_resources();
        apply_control_texts();
    }
    place_modal_bounds();
    (void)backdrop_.set_shadow({theme_.is_light, dpi_});
    backdrop_.sync_bounds(owner_hwnd_, modal_hwnd_);
}

void FilterLibraryDialog::restore_focus() {
    if (!modal_hwnd_ || close_requested_ || ::GetActiveWindow() != owner_hwnd_) return;
    ::SetActiveWindow(modal_hwnd_);
    ::SetFocus(search_hwnd_ && ::IsWindowVisible(search_hwnd_) ? search_hwnd_ : modal_hwnd_);
}

void FilterLibraryDialog::rebuild_theme_resources() {
    destroy_theme_resources();
    title_font_ = create_ui_font(dpi_, 20, FW_SEMIBOLD, body_font_face_);
    body_font_ = create_ui_font(dpi_, 14, FW_NORMAL, body_font_face_);
    bold_font_ = create_ui_font(dpi_, 14, FW_SEMIBOLD, body_font_face_);
    small_font_ = create_ui_font(dpi_, 13, FW_NORMAL, body_font_face_);
    mono_font_ = create_ui_font(dpi_, 13, FW_NORMAL, L"Consolas", FIXED_PITCH | FF_MODERN);
    bg_brush_ = ::CreateSolidBrush(to_colorref(theme_.chain_editor_bg));
    card_height_ = dp(kCardHeightCss, dpi_);
    shelf_height_ = dp(kShelfHeightCss, dpi_);
    entry_height_ = dp(kEntryHeightCss, dpi_);
}

void FilterLibraryDialog::destroy_theme_resources() noexcept {
    auto del = [](auto& obj) noexcept {
        if (obj) {
            ::DeleteObject(obj);
            obj = nullptr;
        }
    };
    del(title_font_);
    del(body_font_);
    del(bold_font_);
    del(small_font_);
    del(mono_font_);
    del(bg_brush_);
}

void FilterLibraryDialog::create_controls() {
    const HWND m = modal_hwnd_;
    // SettingsDialog's text fields: a borderless EDIT on the editor surface, its frame drawn by the parent.
    search_hwnd_ = create_child(m, hinstance_, L"EDIT", WS_TABSTOP | ES_AUTOHSCROLL, 0, kCtrlSearch);
    // Buttons, switches and boxes are owner-drawn (DependencyDialog's and SettingsDialog's drawn buttons).
    const auto button = [&](int id, DWORD extra = 0) {
        HWND hwnd = create_child(m, hinstance_, L"BUTTON", WS_TABSTOP | BS_OWNERDRAW | BS_NOTIFY | extra, 0, id);
        if (hwnd) ::SetWindowSubclass(hwnd, button_proc, kButtonSubclass, reinterpret_cast<DWORD_PTR>(this));
        return hwnd;
    };
    view_library_hwnd_ = button(kCtrlViewLibrary, WS_GROUP);
    view_add_file_hwnd_ = button(kCtrlViewAddFile);
    view_manage_hwnd_ = button(kCtrlViewManage);
    manage_search_hwnd_ = create_child(m, hinstance_, L"EDIT", WS_TABSTOP | ES_AUTOHSCROLL, 0, kCtrlManageSearch);
    manage_nodes_hwnd_ = create_child(m, hinstance_, L"LISTBOX",
        WS_TABSTOP | WS_GROUP | WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_NOINTEGRALHEIGHT, 0, kCtrlManageNodes);
    manage_entries_hwnd_ = create_child(m, hinstance_, L"LISTBOX",
        WS_TABSTOP | WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_NOINTEGRALHEIGHT, 0, kCtrlManageEntries);
    rename_node_hwnd_ = button(kCtrlRenameNode);
    delete_node_hwnd_ = button(kCtrlDeleteNode);
    move_hwnd_ = button(kCtrlMove);
    rename_entry_hwnd_ = button(kCtrlRenameEntry);
    hide_hwnd_ = button(kCtrlHide);
    remove_filter_hwnd_ = button(kCtrlRemoveFilter);
    panel_edit_hwnd_ = create_child(m, hinstance_, L"EDIT", WS_TABSTOP | ES_AUTOHSCROLL, 0, kCtrlPanelEdit);
    panel_alt_hwnd_ = button(kCtrlPanelAlt);
    panel_ok_hwnd_ = button(kCtrlPanelOk);
    panel_cancel_hwnd_ = button(kCtrlPanelCancel);
    shelves_hwnd_ = create_child(m, hinstance_, L"LISTBOX",
        WS_TABSTOP | WS_GROUP | WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_NOINTEGRALHEIGHT, 0, kCtrlShelves);
    cards_hwnd_ = create_child(m, hinstance_, L"LISTBOX",
        WS_TABSTOP | WS_VSCROLL | LBS_NOTIFY | LBS_OWNERDRAWFIXED | LBS_NOINTEGRALHEIGHT, 0, kCtrlCards);
    if (cards_hwnd_) ::SetWindowSubclass(cards_hwnd_, cards_proc, kCardsSubclass, reinterpret_cast<DWORD_PTR>(this));
    for (HWND list : {shelves_hwnd_, manage_nodes_hwnd_}) {
        if (list) ::SetWindowSubclass(list, list_proc, kListSubclass, reinterpret_cast<DWORD_PTR>(this));
    }
    action_hwnd_ = button(kCtrlAction);
    favourite_hwnd_ = button(kCtrlFavourite);
    remove_hwnd_ = button(kCtrlRemove);
    remove_deps_hwnd_ = button(kCtrlRemoveDeps);
    remove_confirm_hwnd_ = button(kCtrlRemoveConfirm);
    remove_cancel_hwnd_ = button(kCtrlRemoveCancel);
    website_hwnd_ = button(kCtrlWebsite);
    pick_hwnd_ = button(kCtrlPick);
    pick_folder_hwnd_ = button(kCtrlPickFolder);
    rows_hwnd_ = ::CreateWindowExW(WS_EX_CONTROLPARENT, kFilterRowsClassName, L"", WS_CHILD | WS_VSCROLL | WS_CLIPCHILDREN,
        0, 0, 10, 10, m, nullptr, hinstance_, this);
    place_cancel_hwnd_ = button(kCtrlPlaceCancel);
    place_install_hwnd_ = button(kCtrlPlaceInstall);
    retry_hwnd_ = button(kCtrlRetry);
    job_cancel_hwnd_ = button(kCtrlJobCancel);
    close_hwnd_ = button(kCtrlClose);
}

void FilterLibraryDialog::theme_scrollbars() const {
    // SettingsDialog::apply_control_theme: the scrollbars follow the theme through the Explorer themes.
    for (HWND control : {shelves_hwnd_, cards_hwnd_, rows_hwnd_, manage_nodes_hwnd_, manage_entries_hwnd_}) {
        apply_window_theme(control, theme_.is_light ? L"Explorer" : L"DarkMode_Explorer");
        if (control) ::RedrawWindow(control, nullptr, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_FRAME);
    }
}

void FilterLibraryDialog::apply_control_texts() {
    if (!modal_hwnd_) return;
    const ScopedFlag guard(suppress_control_events_);
    const std::wstring cue = utf8_to_wide(tr("filterLibrary.search", "Search by name, category or what it does"));
    const COLORREF cue_ink = field_placeholder_ink(theme_);
    if (!attach_edit_cue(search_hwnd_, cue, cue_ink)) show_error(placeholder_error());
    set_window_text_utf8(view_library_hwnd_, tr("filterLibrary.views.library", "Library"));
    set_window_text_utf8(view_add_file_hwnd_, tr("filterLibrary.views.addFile", "Add file"));
    set_window_text_utf8(view_manage_hwnd_, tr("filterLibrary.views.manage", "Manage"));
    const std::wstring manage_cue = utf8_to_wide(tr("filterLibrary.manage.search", "Search entries by name or function id"));
    if (!attach_edit_cue(manage_search_hwnd_, manage_cue, cue_ink)) {
        show_error(placeholder_error());
    }
    set_window_text_utf8(move_hwnd_, tr("filterLibrary.manage.moveTo", "Move to..."));
    set_window_text_utf8(rename_entry_hwnd_, tr("filterLibrary.manage.renameEntry", "Rename entry"));
    set_window_text_utf8(remove_filter_hwnd_, tr("filterLibrary.manage.removeFilter", "Remove filter"));
    set_window_text_utf8(rename_node_hwnd_, tr("filterLibrary.manage.renameNode", "Rename node"));
    set_window_text_utf8(delete_node_hwnd_, tr("filterLibrary.manage.deleteNode", "Delete node"));
    set_window_text_utf8(panel_alt_hwnd_, tr("filterLibrary.manage.toAnyFunction", "Filters to Any Function"));
    set_window_text_utf8(panel_cancel_hwnd_, tr("common.cancel", "Cancel"));
    for (HWND edit : {manage_search_hwnd_, panel_edit_hwnd_}) {
        ::SendMessageW(edit, WM_SETFONT, reinterpret_cast<WPARAM>(body_font_), FALSE);
    }
    ::SendMessageW(manage_nodes_hwnd_, LB_SETITEMHEIGHT, 0, shelf_height_);
    ::SendMessageW(manage_entries_hwnd_, LB_SETITEMHEIGHT, 0, entry_height_);
    set_window_text_utf8(favourite_hwnd_, tr("filterLibrary.details.favourite", "Favourite"));
    set_window_text_utf8(remove_hwnd_, tr("filterLibrary.remove.button", "Remove"));
    set_window_text_utf8(remove_confirm_hwnd_, tr("filterLibrary.remove.confirm", "Remove"));
    set_window_text_utf8(remove_cancel_hwnd_, tr("common.cancel", "Cancel"));
    set_window_text_utf8(website_hwnd_, tr("filterLibrary.details.website", "Open website"));
    set_window_text_utf8(pick_hwnd_, tr("filterLibrary.addFile.pick", "Choose a file..."));
    set_window_text_utf8(pick_folder_hwnd_, tr("filterLibrary.addFile.pickFolder", "Add folder..."));
    set_window_text_utf8(place_cancel_hwnd_, tr("common.cancel", "Cancel"));
    set_window_text_utf8(place_install_hwnd_, tr("filterLibrary.place.install", "Install"));
    set_window_text_utf8(retry_hwnd_, tr("filterLibrary.retry", "Retry"));
    set_window_text_utf8(job_cancel_hwnd_, tr("common.cancel", "Cancel"));
    set_window_text_utf8(close_hwnd_, tr("common.close", "Close"));
    const std::wstring wtitle = utf8_to_wide(tr("filterLibrary.title", "Filter Library"));
    ::SetWindowTextW(modal_hwnd_, wtitle.c_str());
    ::SendMessageW(search_hwnd_, WM_SETFONT, reinterpret_cast<WPARAM>(body_font_), FALSE);
    ::SendMessageW(shelves_hwnd_, LB_SETITEMHEIGHT, 0, shelf_height_);
    ::SendMessageW(cards_hwnd_, LB_SETITEMHEIGHT, 0, card_height_);
    theme_scrollbars();
    if (page_ == Page::Placement) build_placement_rows();
    refresh_shelves();
    refresh_details();
}

void FilterLibraryDialog::place_modal_bounds() {
    const auto bounds = settings_modal_bounds(owner_hwnd_, dpi_, dp(kModalPreferredWidthCss, dpi_));
    if (!bounds) return;
    ::SetWindowPos(modal_hwnd_, nullptr, bounds->left, bounds->top, bounds->right - bounds->left,
        bounds->bottom - bounds->top, SWP_NOZORDER | SWP_NOACTIVATE);
    round_editor_modal_window(modal_hwnd_, dpi_);
    layout_controls();
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
}

void FilterLibraryDialog::layout_controls() {
    RECT client{};
    ::GetClientRect(modal_hwnd_, &client);
    const int cw = client.right;
    const int ch = client.bottom;
    const int pad = dp(kModalBodyPadXCss, dpi_);
    const int gap = dp(kGapCss, dpi_);
    const int control_h = dp(kControlHeightCss, dpi_);
    const int button_w = dp(110, dpi_);

    header_rect_ = {0, 0, cw, dp(kModalHeaderHeightCss, dpi_)};
    const int x_size = dp(32, dpi_);
    close_x_rect_ = {cw - pad - x_size, (header_rect_.bottom - x_size) / 2, cw - pad, (header_rect_.bottom + x_size) / 2};
    footer_rect_ = {0, ch - dp(kModalFooterHeightCss, dpi_), cw, ch};
    int top = header_rect_.bottom;
    message_rect_ = {};
    if (!message_title_.empty()) {
        message_rect_ = {pad, top, cw - pad, top + dp(48, dpi_)};
        top = message_rect_.bottom + gap;
    }
    const bool shows_retry = ((catalog_failed_ && !catalog_) || retry_job_) && !snapshot_.in_progress
        && message_rect_.bottom != 0;
    move_child(retry_hwnd_, message_rect_.right - dp(12, dpi_) - button_w, message_rect_.top + dp(8, dpi_), button_w,
        dp(32, dpi_), shows_retry);
    const int bottom = footer_rect_.top - dp(8, dpi_);

    const bool library = page_ == Page::Library;
    const bool add_file = page_ == Page::AddFile;
    const bool placement = page_ == Page::Placement;
    const int switches_w = 3 * button_w + 2 * dp(4, dpi_);
    search_rect_ = library ? RECT{pad, top, cw - pad - switches_w - gap, top + control_h} : RECT{};
    const int field_inset = dp(10, dpi_);
    const int edit_h = dp(20, dpi_);
    move_child(search_hwnd_, pad + field_inset, top + (control_h - edit_h) / 2,
        cw - 2 * pad - switches_w - gap - 2 * field_inset, edit_h, library);
    move_child(view_library_hwnd_, cw - pad - switches_w, top, button_w, control_h, !placement);
    move_child(view_add_file_hwnd_, cw - pad - switches_w + button_w + dp(4, dpi_), top, button_w, control_h, !placement);
    move_child(view_manage_hwnd_, cw - pad - button_w, top, button_w, control_h, !placement);
    const bool manage = page_ == Page::Manage;
    manage_search_rect_ = manage ? RECT{pad, top, cw - pad - switches_w - gap, top + control_h} : RECT{};
    move_child(manage_search_hwnd_, pad + field_inset, top + (control_h - edit_h) / 2,
        cw - 2 * pad - switches_w - gap - 2 * field_inset, edit_h, manage);
    const int columns_top = top + control_h + gap;
    layout_manage(columns_top, bottom, pad, gap, control_h);

    const int shelves_w = dp(kShelvesWidthCss, dpi_);
    const int details_w = dp(kDetailsWidthCss, dpi_);
    move_child(shelves_hwnd_, pad, columns_top, shelves_w, bottom - columns_top, library);
    const int cards_x = pad + shelves_w + gap;
    const int details_x = cw - pad - details_w;
    move_child(cards_hwnd_, cards_x, columns_top, details_x - gap - cards_x, bottom - columns_top, library);
    // Details: the name, then Install / Update beside the favourite toggle, the fields, and the website at the foot.
    const int website_y = bottom - control_h;
    details_rect_ = library ? RECT{details_x, columns_top, cw - pad, website_y - gap} : RECT{};
    const int half_w = (details_w - dp(8, dpi_)) / 2;
    const int details_buttons_y = columns_top + dp(kDetailsNameHeightCss, dpi_);
    const FilterCatalogEntry* entry = selected_entry();
    const FilterRemoveOffer offer = entry ? filter_remove_offer(*entry, layout_.get()) : FilterRemoveOffer{};
    const bool confirming = library && remove_confirming_ && offer.offered;
    move_child(action_hwnd_, details_x, details_buttons_y, half_w, control_h, library && entry && !confirming);
    move_child(favourite_hwnd_, details_x + half_w + dp(8, dpi_), details_buttons_y, half_w, control_h,
        library && entry && !confirming);
    // Remove sits under the action; its confirmation replaces the fields: what goes, the dependencies box, the buttons.
    const int remove_y = details_buttons_y + control_h + dp(8, dpi_);
    move_child(remove_hwnd_, details_x, remove_y, half_w, control_h, library && offer.offered && !confirming);
    remove_text_top_ = confirming ? details_buttons_y : 0;
    const int confirm_buttons_y = website_y - control_h - gap;
    move_child(remove_deps_hwnd_, details_x, confirm_buttons_y - control_h - dp(8, dpi_), details_w, control_h,
        confirming && !offer.unused_dependencies.empty());
    move_child(remove_confirm_hwnd_, details_x, confirm_buttons_y, half_w, control_h, confirming);
    move_child(remove_cancel_hwnd_, details_x + half_w + dp(8, dpi_), confirm_buttons_y, half_w, control_h, confirming);
    move_child(website_hwnd_, details_x, website_y, details_w, control_h, library && entry && !confirming);

    add_file_text_rect_ = add_file ? RECT{pad, columns_top, cw - pad, columns_top + dp(5 * kLineHeightCss, dpi_)} : RECT{};
    move_child(pick_hwnd_, pad, add_file_text_rect_.bottom + gap, dp(200, dpi_), control_h, add_file);
    move_child(pick_folder_hwnd_, pad + dp(200, dpi_) + gap, add_file_text_rect_.bottom + gap, dp(200, dpi_), control_h,
        add_file);

    int notices = 0;
    if (placement && stage_) notices = static_cast<int>(filter_stage_summary(*stage_).notices.size());
    placement_header_rect_ = placement
        ? RECT{pad, top, cw - pad, top + dp(kLineHeightCss, dpi_) * (2 + notices) + dp(8, dpi_)} : RECT{};
    RECT rows_before{};
    if (rows_hwnd_) ::GetClientRect(rows_hwnd_, &rows_before);
    move_child(rows_hwnd_, pad, placement_header_rect_.bottom + gap, cw - 2 * pad,
        bottom - placement_header_rect_.bottom - gap, placement);
    RECT rows_after{};
    if (rows_hwnd_) ::GetClientRect(rows_hwnd_, &rows_after);

    const int footer_y = footer_rect_.top + (footer_rect_.bottom - footer_rect_.top - control_h) / 2;
    move_child(close_hwnd_, cw - pad - button_w, footer_y, button_w, control_h, !placement);
    move_child(place_install_hwnd_, cw - pad - button_w, footer_y, button_w, control_h, placement);
    move_child(place_cancel_hwnd_, cw - pad - 2 * button_w - gap, footer_y, button_w, control_h, placement);
    const int right_buttons = placement ? 2 * button_w + 2 * gap : button_w + gap;
    const bool cancellable = snapshot_.in_progress
        && (snapshot_.kind == FilterJobKind::Stage || snapshot_.kind == FilterJobKind::Update);
    move_child(job_cancel_hwnd_, cw - pad - right_buttons - button_w, footer_y, button_w, control_h, cancellable);
    const int status_right = cw - pad - right_buttons - (cancellable ? button_w + gap : 0);
    const bool shows_bar = snapshot_.in_progress && filter_job_reports_progress(snapshot_.kind);
    // DependencyDialog draws its progress bars: a track and an accent fill, painted in paint_modal.
    progress_rect_ = shows_bar ? RECT{pad, footer_y + control_h - dp(6, dpi_), std::max(pad + 1, status_right), footer_y + control_h}
                               : RECT{};
    status_rect_ = {pad, footer_rect_.top, status_right, footer_y + control_h - dp(8, dpi_)};
    // Progress events lay the window out often: the rows move only when their area changed.
    if (placement && !::EqualRect(&rows_before, &rows_after)) layout_placement_rows();
}

bool FilterLibraryDialog::start_job(FilterJob job) {
    last_job_ = job;
    retry_job_.reset();
    if (!callbacks_.request_job(std::move(job))) {
        FilterError error;
        error.code = FilterErrorCode::Transport;
        error.code_text = "transport";
        error.message = tr("filterLibrary.errors.notReady", "The backend is not ready, or another job is running.");
        show_error(error);
        return false;
    }
    clear_message();
    apply_job_state();
    return true;
}

void FilterLibraryDialog::apply_job_state() {
    if (!modal_hwnd_) return;
    const bool was_running = snapshot_.in_progress;
    snapshot_ = callbacks_.snapshot();
    if (was_running != snapshot_.in_progress && cards_hwnd_) ::InvalidateRect(cards_hwnd_, nullptr, FALSE);
    bool lists_changed = false;
    // cards_ points into the catalog it replaces: that one lives until the cards are rebuilt below.
    const std::shared_ptr<const FilterCatalog> previous_catalog = catalog_;
    if (snapshot_.catalog && snapshot_.catalog != catalog_) {
        catalog_ = snapshot_.catalog;
        for (const std::string& refused : catalog_->refused) callbacks_.log("Filter library catalog: " + refused);
        lists_changed = true;
    }
    if (snapshot_.layout && snapshot_.layout != layout_) {
        layout_ = snapshot_.layout;
        lists_changed = true;
    }
    if (lists_changed) {
        refresh_shelves();
        refresh_cards(true);
    }
    // Progress events do not rebuild the lists (their scroll position stays); a new layout or a job's end does.
    if (page_ == Page::Manage && (lists_changed || was_running != snapshot_.in_progress)) refresh_manage();
    if (snapshot_.cancel_seq != seen_cancel_seq_) {
        seen_cancel_seq_ = snapshot_.cancel_seq;
        // An idle cancel ({"cancelled": null}) is no error; a refused one is.
        if (snapshot_.last_cancel && !snapshot_.last_cancel->ok) show_error(snapshot_.last_cancel->error);
    }
    if (snapshot_.seq != seen_seq_) {
        seen_seq_ = snapshot_.seq;
        // A finished job can start the next one, which replaces snapshot_: the reply is held here.
        const std::shared_ptr<const FilterJobReply> last = snapshot_.last;
        if (last) on_job_finished(*last);
        // The refresh after a commit failed (the node list, layout or catalog): that outranks a success notice.
        if (!snapshot_.refresh_errors.empty()) show_error(snapshot_.refresh_errors.front());
    }
    const bool idle = !snapshot_.in_progress;
    ::EnableWindow(action_hwnd_, idle && selected_entry()
        && (filter_card(*selected_entry()).action == FilterCardAction::Install
            || filter_card(*selected_entry()).action == FilterCardAction::Update));
    ::EnableWindow(pick_hwnd_, idle);
    ::EnableWindow(pick_folder_hwnd_, idle);
    ::EnableWindow(place_cancel_hwnd_, idle);
    ::EnableWindow(place_install_hwnd_, idle && placement_ && placement_problems_.empty());
    ::EnableWindow(close_hwnd_, !close_blocked());
    ::EnableWindow(remove_hwnd_, idle && selected_entry()
        && filter_remove_offer(*selected_entry(), layout_.get()).required_by.empty());
    ::EnableWindow(remove_confirm_hwnd_, idle);
    if (!close_pending_ && page_ != Page::Placement) advance_loading();
    layout_controls();
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
}

void FilterLibraryDialog::on_job_finished(const FilterJobReply& reply) {
    if (close_pending_) {
        if ((reply.kind == FilterJobKind::Stage || reply.kind == FilterJobKind::Update) && reply.ok) {
            stage_ = std::get<FilterStage>(reply.value);
            discard_placement();
        } else {
            request_close();
        }
        return;
    }
    switch (reply.kind) {
        case FilterJobKind::Catalog:
        case FilterJobKind::Layout:
            if (!reply.ok) show_error(reply.error);
            // A failed catalog waits for Retry (advance_loading), and its error stays shown.
            if (reply.kind == FilterJobKind::Catalog) catalog_failed_ = !reply.ok;
            if (placement_wanted_ && layout_ && stage_) {
                placement_wanted_ = false;
                show_page(Page::Placement);
            }
            break;
        case FilterJobKind::Stage:
        case FilterJobKind::Update:
            if (!reply.ok) {
                if (reply.error.code == FilterErrorCode::Cancelled) show_info(tr(filter_error_text(reply.error.code)));
                else show_error(reply.error);
                break;
            }
            stage_ = std::get<FilterStage>(reply.value);
            if (layout_) {
                show_page(Page::Placement);
            } else {
                placement_wanted_ = true;
                advance_loading();
            }
            break;
        case FilterJobKind::Commit:
            if (reply.ok) {
                const FilterCommitResult& result = std::get<FilterCommitResult>(reply.value);
                stage_.reset();
                placement_.reset();
                show_page(Page::Library);
                std::string text = tr_format("filterLibrary.place.done", "Installed: {{packages}}.",
                    {{"packages", join(result.installed, ", ")}});
                if (!result.warnings.empty()) text += " " + join(result.warnings, " ");
                show_info(std::move(text));
            } else {
                show_error(reply.error);
                if (reply.error.code == FilterErrorCode::StaleLayout && placement_ && layout_) {
                    // The refreshed layout is the base of the next try; the rows keep the user's choices.
                    placement_->base_revision = layout_->revision;
                    placement_targets_ = filter_placement_targets(*layout_);
                    build_placement_rows();
                }
            }
            break;
        case FilterJobKind::Discard:
            if (!reply.ok) show_error(reply.error);
            stage_.reset();
            placement_.reset();
            show_page(Page::Library);
            break;
        case FilterJobKind::Remove:
            if (reply.ok) {
                const FilterRemoveResult& result = std::get<FilterRemoveResult>(reply.value);
                std::string text = tr_format("filterLibrary.remove.done", "Removed: {{packages}}.",
                    {{"packages", join(result.removed, ", ")}});
                if (!result.warnings.empty()) text += " " + join(result.warnings, " ");
                show_info(std::move(text));
            } else {
                show_error(reply.error);
            }
            break;
        case FilterJobKind::SetLayout:
            if (reply.ok) {
                const FilterLayoutWritten& written = std::get<FilterLayoutWritten>(reply.value);
                std::string text = tr("filterLibrary.manage.saved", "Saved. The node list has been reloaded.");
                if (!written.warnings.empty()) text += " " + join(written.warnings, " ");
                show_info(std::move(text));
                break;
            }
            // stale_layout: the refresh after the reply loaded the current layout; its text says to repeat the step.
            show_error(reply.error);
            break;
        case FilterJobKind::Cancel:
            if (!reply.ok) show_error(reply.error);
            break;
    }
}

void FilterLibraryDialog::show_error(const FilterError& error) {
    message_is_error_ = true;
    message_title_ = tr(filter_error_text(error));
    // A request refused while a chain runs is offered again (Retry in the band).
    if (filter_error_offers_retry(error) && last_job_) retry_job_ = last_job_;
    message_detail_ = error.code == FilterErrorCode::Unknown ? error.code_text + ": " + error.message : error.message;
    if (modal_hwnd_) {
        layout_controls();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
}

void FilterLibraryDialog::show_info(std::string text) {
    message_is_error_ = false;
    message_title_ = std::move(text);
    message_detail_.clear();
    if (modal_hwnd_) {
        layout_controls();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
}

void FilterLibraryDialog::clear_message() {
    if (message_title_.empty()) return;
    message_title_.clear();
    message_detail_.clear();
    if (modal_hwnd_) {
        layout_controls();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
}

void FilterLibraryDialog::refresh_shelves() {
    if (!shelves_hwnd_) return;
    const ScopedFlag guard(suppress_control_events_);
    static const FilterCatalog kEmpty;
    shelves_ = filter_shelf_rows(catalog_ ? *catalog_ : kEmpty, favourites_, recent_);
    if (shelf_index_ >= shelves_.size()) shelf_index_ = 0;
    ::SendMessageW(shelves_hwnd_, WM_SETREDRAW, FALSE, 0);
    ::SendMessageW(shelves_hwnd_, LB_RESETCONTENT, 0, 0);
    for (size_t i = 0; i < shelves_.size(); ++i) {
        if (i == static_cast<size_t>(kShelfSeparator)) ::SendMessageW(shelves_hwnd_, LB_ADDSTRING, 0, -1);
        ::SendMessageW(shelves_hwnd_, LB_ADDSTRING, 0, static_cast<LPARAM>(i));
    }
    const size_t list_index = shelf_index_ >= static_cast<size_t>(kShelfSeparator) ? shelf_index_ + 1u : shelf_index_;
    ::SendMessageW(shelves_hwnd_, LB_SETCURSEL, list_index, 0);
    ::SendMessageW(shelves_hwnd_, WM_SETREDRAW, TRUE, 0);
    ::InvalidateRect(shelves_hwnd_, nullptr, TRUE);
}

void FilterLibraryDialog::refresh_cards(bool keep_selection) {
    if (!cards_hwnd_) return;
    const ScopedFlag guard(suppress_control_events_);
    static const FilterCatalog kEmpty;
    const std::string query = window_text_utf8(search_hwnd_);
    cards_ = shelves_.empty() ? std::vector<const FilterCatalogEntry*>{}
        : filter_library_cards(catalog_ ? *catalog_ : kEmpty, query, shelves_[shelf_index_], favourites_, recent_);
    // An entry asked for on opening is selected once the catalog lists it.
    const std::string wanted = !pending_selection_.empty() ? pending_selection_ : keep_selection ? selected_id_ : std::string();
    selected_id_ = filter_selection_after(cards_, wanted);
    if (!cards_.empty()) pending_selection_.clear();
    ::SendMessageW(cards_hwnd_, WM_SETREDRAW, FALSE, 0);
    ::SendMessageW(cards_hwnd_, LB_RESETCONTENT, 0, 0);
    int selected = -1;
    for (size_t i = 0; i < cards_.size(); ++i) {
        ::SendMessageW(cards_hwnd_, LB_ADDSTRING, 0, static_cast<LPARAM>(i));
        if (cards_[i]->identifier == selected_id_) selected = static_cast<int>(i);
    }
    ::SendMessageW(cards_hwnd_, LB_SETCURSEL, static_cast<WPARAM>(selected), 0);
    ::SendMessageW(cards_hwnd_, WM_SETREDRAW, TRUE, 0);
    ::InvalidateRect(cards_hwnd_, nullptr, TRUE);
    refresh_details();
}

const FilterCatalogEntry* FilterLibraryDialog::selected_entry() const noexcept {
    for (const FilterCatalogEntry* entry : cards_) {
        if (entry->identifier == selected_id_) return entry;
    }
    return nullptr;
}

void FilterLibraryDialog::select_card(int index, bool viewed) {
    if (index < 0 || static_cast<size_t>(index) >= cards_.size()) return;
    selected_id_ = cards_[static_cast<size_t>(index)]->identifier;
    if (viewed) {
        // A view counts for Recent; the list in view keeps its order until the shelf or search changes.
        push_filter_recent(recent_, selected_id_);
        callbacks_.write_list(kFilterRecentStorageKey, recent_);
        refresh_shelves();
    }
    refresh_details();
}

void FilterLibraryDialog::refresh_details() {
    if (!modal_hwnd_) return;
    const FilterCatalogEntry* entry = selected_entry();
    const ScopedFlag guard(suppress_control_events_);
    if (entry) {
        const FilterCard card = filter_card(*entry);
        set_window_text_utf8(action_hwnd_, tr(card.state));
        ::InvalidateRect(favourite_hwnd_, nullptr, FALSE);
        const FilterRemoveOffer offer = filter_remove_offer(*entry, layout_.get());
        const std::string unused = join(offer.unused_dependencies, ", ");
        set_window_text_utf8(remove_deps_hwnd_, tr_format("filterLibrary.remove.unusedDependencies",
            "Also remove what only it needed: {{packages}}", {{"packages", unused}}));
        ::EnableWindow(remove_hwnd_, !snapshot_.in_progress && offer.required_by.empty());
    }
    ::EnableWindow(action_hwnd_, entry && !snapshot_.in_progress
        && (filter_card(*entry).action == FilterCardAction::Install || filter_card(*entry).action == FilterCardAction::Update));
    ::EnableWindow(favourite_hwnd_, entry != nullptr);
    ::EnableWindow(website_hwnd_, entry && !entry->website.empty());
    ::InvalidateRect(modal_hwnd_, &details_rect_, FALSE);
}

void FilterLibraryDialog::trigger_card_action(const FilterCatalogEntry& entry) {
    if (snapshot_.in_progress) return;
    const FilterCardAction action = filter_card(entry).action;
    if (action != FilterCardAction::Install && action != FilterCardAction::Update) return;
    push_filter_recent(recent_, entry.identifier);
    callbacks_.write_list(kFilterRecentStorageKey, recent_);
    refresh_shelves();
    (void)start_job(action == FilterCardAction::Update ? make_filter_update_job({entry.identifier})
                                                       : make_filter_stage_job({entry.identifier}, {}));
}

void FilterLibraryDialog::trigger_stage_files(std::vector<std::filesystem::path> files) {
    if (snapshot_.in_progress || files.empty() || page_ == Page::Placement) return;
    std::vector<std::string> paths;
    std::vector<std::string> refused;
    for (const std::filesystem::path& file : files) {
        // A folder is one package; std::filesystem::is_directory's error means "not a folder" here.
        std::error_code not_a_folder;
        const bool folder = std::filesystem::is_directory(file, not_a_folder);
        if (filter_file_accepted(file.native(), folder)) paths.push_back(path_utf8(file));
        else refused.push_back(path_utf8(file.filename()));
    }
    if (paths.empty()) {
        show_info(tr_format("filterLibrary.addFile.refused",
            "Not a plugin (.dll), a script (.py), an archive or a folder: {{files}}", {{"files", join(refused, ", ")}}));
        return;
    }
    (void)start_job(make_filter_stage_job({}, paths));
    if (!refused.empty()) {
        show_info(tr_format("filterLibrary.addFile.refused",
            "Not a plugin (.dll), a script (.py), an archive or a folder: {{files}}", {{"files", join(refused, ", ")}}));
    }
}

void FilterLibraryDialog::pick_files(bool folder) {
    OpenDialogRequest request;
    request.title = utf8_to_wide(folder ? tr("filterLibrary.addFile.pickFolderTitle", "Add a folder as one package")
                                        : tr("filterLibrary.addFile.pickTitle", "Add a plugin, a script or an archive"));
    request.open_directory = folder;
    for (const FilterFileType& type : filter_add_file_types()) {
        if (!folder) request.filters.push_back({utf8_to_wide(tr(type.label)), type.extensions});
    }
    const OpenDialogResult picked = show_open_dialog_native(modal_hwnd_, request, callbacks_.open_dialog_session);
    if (!picked.error.empty()) {
        FilterError error;
        error.code = FilterErrorCode::Transport;
        error.code_text = "transport";
        error.message = picked.error;
        show_error(error);
        return;
    }
    if (!picked.path.empty()) trigger_stage_files({picked.path});
}

void FilterLibraryDialog::handle_drop(HDROP drop) {
    std::vector<std::filesystem::path> files;
    const UINT count = ::DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
    for (UINT i = 0; i < count; ++i) {
        const UINT length = ::DragQueryFileW(drop, i, nullptr, 0);
        std::wstring path(static_cast<size_t>(length) + 1u, L'\0');
        const UINT copied = ::DragQueryFileW(drop, i, path.data(), length + 1u);
        path.resize(copied);
        if (!path.empty()) files.emplace_back(std::move(path));
    }
    ::DragFinish(drop);
    trigger_stage_files(std::move(files));
}

void FilterLibraryDialog::toggle_favourite() {
    const FilterCatalogEntry* entry = selected_entry();
    if (!entry) return;
    toggle_filter_favourite(favourites_, entry->identifier);
    callbacks_.write_list(kFilterFavouritesStorageKey, favourites_);
    refresh_shelves();
    if (!shelves_.empty() && shelves_[shelf_index_].shelf == FilterShelf::Favourites) refresh_cards(true);
    else refresh_details();
}

void FilterLibraryDialog::open_website() {
    const FilterCatalogEntry* entry = selected_entry();
    if (!entry || !(entry->website.starts_with("https://") || entry->website.starts_with("http://"))) return;
    const std::wstring url = utf8_to_wide(entry->website);
    const auto result = reinterpret_cast<INT_PTR>(::ShellExecuteW(modal_hwnd_, L"open", url.c_str(), nullptr, nullptr,
        SW_SHOWNORMAL));
    if (result <= 32) {
        FilterError error;
        error.code = FilterErrorCode::Transport;
        error.code_text = "transport";
        error.message = tr_format("filterLibrary.details.websiteFailed", "Windows could not open {{url}} (error {{code}}).",
            {{"url", entry->website}, {"code", std::to_string(result)}});
        show_error(error);
    }
}

void FilterLibraryDialog::show_page(Page page) {
    if (page == Page::Placement && (!stage_ || !layout_)) return;
    page_ = page;
    remove_confirming_ = false;
    ::InvalidateRect(view_library_hwnd_, nullptr, FALSE);
    ::InvalidateRect(view_add_file_hwnd_, nullptr, FALSE);
    ::InvalidateRect(view_manage_hwnd_, nullptr, FALSE);
    manage_panel_ = ManagePanel::None;
    if (page == Page::Manage) refresh_manage();
    if (page == Page::Placement) {
        placement_ = make_filter_placement(*stage_, *layout_);
        placement_targets_ = filter_placement_targets(*layout_);
        build_placement_rows();
    } else {
        destroy_placement_rows();
    }
    layout_controls();
    apply_job_state();
    ::SetFocus(page == Page::Library ? search_hwnd_ : page == Page::AddFile ? pick_hwnd_
               : page == Page::Manage ? manage_search_hwnd_ : place_install_hwnd_);
}

void FilterLibraryDialog::destroy_placement_rows() {
    for (PlacementControls& row : row_controls_) {
        for (HWND control : {row.function, row.node, row.new_name, row.label, row.hide, row.problem}) {
            if (control && ::IsWindow(control)) ::DestroyWindow(control);
        }
    }
    row_controls_.clear();
    rows_scroll_y_ = 0;
    rows_content_height_ = 0;
}

void FilterLibraryDialog::build_placement_rows() {
    destroy_placement_rows();
    if (!placement_ || !rows_hwnd_) return;
    const ScopedFlag guard(suppress_control_events_);
    for (size_t i = 0; i < placement_->rows.size(); ++i) {
        const FilterPlacementRow& row = placement_->rows[i];
        const int base = kCtrlRowBase + static_cast<int>(i) * kRowStride;
        PlacementControls c;
        c.function = create_child(rows_hwnd_, hinstance_, L"STATIC", SS_LEFTNOWORDWRAP | SS_CENTERIMAGE | SS_NOPREFIX, 0, base);
        // The node choice is a drawn field that opens the app's list popup (SettingsDialog's select); a wheel
        // over it scrolls the rows, as a button does not take the wheel.
        c.node = create_child(rows_hwnd_, hinstance_, L"BUTTON", WS_TABSTOP | BS_OWNERDRAW | BS_NOTIFY, 0, base + kRowNode);
        c.new_name = create_child(rows_hwnd_, hinstance_, L"EDIT", WS_TABSTOP | ES_AUTOHSCROLL, 0, base + kRowNewName);
        c.label = create_child(rows_hwnd_, hinstance_, L"EDIT", WS_TABSTOP | ES_AUTOHSCROLL, 0, base + kRowLabel);
        c.hide = create_child(rows_hwnd_, hinstance_, L"BUTTON", WS_TABSTOP | BS_OWNERDRAW | BS_NOTIFY, 0, base + kRowHide);
        for (HWND drawn : {c.node, c.hide}) {
            if (drawn) ::SetWindowSubclass(drawn, button_proc, kButtonSubclass, reinterpret_cast<DWORD_PTR>(this));
        }
        c.problem = create_child(rows_hwnd_, hinstance_, L"STATIC", SS_LEFTNOWORDWRAP | SS_NOPREFIX, 0, base + 5);
        set_window_text_utf8(c.function, row.function_id);
        ::SendMessageW(c.function, WM_SETFONT, reinterpret_cast<WPARAM>(mono_font_), FALSE);
        for (HWND control : {c.node, c.new_name, c.label, c.hide}) {
            ::SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(body_font_), FALSE);
        }
        ::SendMessageW(c.problem, WM_SETFONT, reinterpret_cast<WPARAM>(small_font_), FALSE);
        const std::wstring cue = utf8_to_wide(tr("filterLibrary.place.newNodeName", "Name of the new node"));
        if (!attach_edit_cue(c.new_name, cue, field_placeholder_ink(theme_))) {
            show_error(placeholder_error());
        }
        if (row.new_node) set_window_text_utf8(c.new_name, row.node);
        set_window_text_utf8(c.label, row.label);
        set_window_text_utf8(c.hide, tr("filterLibrary.place.hide", "Hide"));
        if (row.already_placed) {
            // An update's function keeps the place it has (make_filter_commit_job leaves it out).
            for (HWND control : {c.node, c.new_name, c.label, c.hide}) ::EnableWindow(control, FALSE);
        }
        row_controls_.push_back(c);
    }
    refresh_placement_problems();
    layout_placement_rows();
}

void FilterLibraryDialog::layout_placement_rows() {
    if (!rows_hwnd_ || !placement_) return;
    RECT client{};
    ::GetClientRect(rows_hwnd_, &client);
    const int row_h = dp(kRowHeightCss, dpi_);
    const int control_h = dp(28, dpi_);
    const int gap = dp(8, dpi_);
    rows_content_height_ = row_h * static_cast<int>(row_controls_.size());
    const int max_scroll = std::max(0, rows_content_height_ - static_cast<int>(client.bottom));
    rows_scroll_y_ = std::clamp(rows_scroll_y_, 0, max_scroll);
    SCROLLINFO si{};
    si.cbSize = sizeof(si);
    si.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
    si.nMax = std::max(0, rows_content_height_ - 1);
    si.nPage = static_cast<UINT>(std::max(0L, client.bottom));
    si.nPos = rows_scroll_y_;
    ::SetScrollInfo(rows_hwnd_, SB_VERT, &si, TRUE);
    ::GetClientRect(rows_hwnd_, &client);

    const int width = client.right;
    const int function_w = width * 28 / 100;
    const int node_w = width * 20 / 100;
    const int hide_w = dp(80, dpi_);
    const int name_w = (width - function_w - node_w - hide_w - 4 * gap) / 2;
    for (size_t i = 0; i < row_controls_.size(); ++i) {
        const PlacementControls& c = row_controls_[i];
        const bool new_node = placement_->rows[i].new_node;
        const int y = static_cast<int>(i) * row_h - rows_scroll_y_;
        int x = 0;
        move_child(c.function, x, y, function_w, control_h, true);
        x += function_w + gap;
        move_child(c.node, x, y, node_w, control_h, true);
        x += node_w + gap;
        // The edits sit inside the frames rows_wnd_proc draws (8 px across, 4 px down).
        const int inset_x = dp(8, dpi_);
        const int inset_y = dp(4, dpi_);
        move_child(c.new_name, x + inset_x, y + inset_y, name_w - 2 * inset_x, control_h - 2 * inset_y, new_node);
        x += name_w + gap;
        move_child(c.label, x + inset_x, y + inset_y, name_w - 2 * inset_x, control_h - 2 * inset_y, true);
        x += name_w + gap;
        move_child(c.hide, x, y, hide_w, control_h, true);
        move_child(c.problem, function_w + gap, y + control_h + dp(2, dpi_), width - function_w - gap,
            row_h - control_h - dp(6, dpi_), true);
    }
    ::InvalidateRect(rows_hwnd_, nullptr, TRUE);
}

void FilterLibraryDialog::refresh_placement_problems() {
    if (!placement_ || !layout_) return;
    placement_problems_ = validate_filter_placement(*placement_, *layout_);
    for (size_t i = 0; i < row_controls_.size(); ++i) {
        std::string text;
        if (placement_->rows[i].already_placed) {
            text = tr("filterLibrary.place.keepsPlace", "Already placed: it keeps its node, name and visibility.");
        }
        for (const FilterPlacementProblem& problem : placement_problems_) {
            if (problem.row == i) text = tr(filter_name_problem_text(problem.problem));
        }
        set_window_text_utf8(row_controls_[i].problem, text);
    }
    ::EnableWindow(place_install_hwnd_, !snapshot_.in_progress && placement_problems_.empty());
}

void FilterLibraryDialog::sync_row_from_controls(size_t row) {
    if (!placement_ || row >= placement_->rows.size() || row >= row_controls_.size()) return;
    FilterPlacementRow& r = placement_->rows[row];
    const PlacementControls& c = row_controls_[row];
    if (r.new_node) r.node = window_text_utf8(c.new_name);
    r.label = window_text_utf8(c.label);
    refresh_placement_problems();
}

void FilterLibraryDialog::commit_placement() {
    if (!placement_ || !layout_ || snapshot_.in_progress) return;
    std::optional<FilterJob> job = make_filter_commit_job(*placement_, *layout_);
    if (!job) {
        refresh_placement_problems();
        return;
    }
    (void)start_job(std::move(*job));
}

void FilterLibraryDialog::discard_placement() {
    if (!stage_) {
        if (close_pending_) request_close();
        else show_page(Page::Library);
        return;
    }
    if (!start_job(make_filter_discard_job(stage_->stage_id)) && close_pending_) request_close();
}

bool FilterLibraryDialog::handle_modal_key_down(MSG& msg) {
    if (msg.message != WM_KEYDOWN || !modal_hwnd_) return false;
    const HWND target = msg.hwnd;
    if (target != modal_hwnd_ && !::IsChild(modal_hwnd_, target)) return false;
    if (msg.wParam == VK_ESCAPE) {
        // An open dropdown closes itself first.
        if (page_ == Page::Placement && !snapshot_.in_progress) discard_placement();
        else if (page_ == Page::Manage && manage_panel_ != ManagePanel::None) open_manage_panel(ManagePanel::None);
        else close_from_user();
        return true;
    }
    if (msg.wParam == VK_RETURN && target == cards_hwnd_) {
        if (const FilterCatalogEntry* entry = selected_entry()) trigger_card_action(*entry);
        return true;
    }
    return false;
}

RECT FilterLibraryDialog::card_button_rect(const RECT& item) const noexcept {
    const int w = dp(96, dpi_);
    const int h = dp(28, dpi_);
    const int right = item.right - dp(12, dpi_);
    const int top = item.top + (item.bottom - item.top - h) / 2;
    return {right - w, top, right, top + h};
}

RECT FilterLibraryDialog::card_content_rect(const RECT& item) const noexcept {
    // The card's padding ring (12 px across, 6 px down) is the card itself; inside it are its texts and state.
    return {item.left + dp(12, dpi_), item.top + dp(6, dpi_), item.right - dp(12, dpi_), item.bottom - dp(6, dpi_)};
}

FilterLibraryDialog::ListRowTexts FilterLibraryDialog::shelf_row_texts(const FilterShelfRow& row, const RECT& item) const {
    const HFONT font = row.shelf == FilterShelf::Category ? body_font_ : bold_font_;
    const RECT text{item.left + dp(8, dpi_), item.top, item.right - dp(8, dpi_), item.bottom};
    auto count = std::to_string(row.count);
    // The name ends, with its ellipsis, a gap before the count.
    SIZE count_size{};
    if (const HDC dc = ::GetDC(nullptr)) {
        const HGDIOBJ old = ::SelectObject(dc, font);
        const auto wide = utf8_to_wide(count);
        ::GetTextExtentPoint32W(dc, wide.c_str(), static_cast<int>(wide.size()), &count_size);
        ::SelectObject(dc, old);
        ::ReleaseDC(nullptr, dc);
    }
    const RECT name{text.left, text.top, std::max(text.left, text.right - count_size.cx - dp(8, dpi_)), text.bottom};
    return {shelf_label(row), font, name, std::move(count), font, text};
}

FilterLibraryDialog::ListRowTexts FilterLibraryDialog::manage_node_texts(const FilterManageNode& node,
    const RECT& item) const {
    const RECT text{item.left + dp(8, dpi_), item.top, item.right - dp(8, dpi_), item.bottom};
    std::string name = node.user ? node.name + "  \xC2\xB7 " + tr("filterLibrary.manage.yours", "yours") : node.name;
    return {std::move(name), body_font_, {text.left, text.top, text.right - dp(32, dpi_), text.bottom},
        std::to_string(node.entries), body_font_, text};
}

bool FilterLibraryDialog::handle_list_set_cursor(HWND list) const {
    // A list row is a button: the pointing hand over its padding, the arrow over the box of each text in it.
    POINT point{};
    if (!::GetCursorPos(&point) || !::ScreenToClient(list, &point)) return false;
    const LRESULT hit = ::SendMessageW(list, LB_ITEMFROMPOINT, 0, MAKELPARAM(point.x, point.y));
    RECT item{};
    if (HIWORD(hit) != 0
        || ::SendMessageW(list, LB_GETITEMRECT, LOWORD(hit), reinterpret_cast<LPARAM>(&item)) == LB_ERR) {
        return false;
    }
    const LRESULT data = ::SendMessageW(list, LB_GETITEMDATA, LOWORD(hit), 0);
    bool over_text = false;
    if (list == cards_hwnd_) {
        const RECT content = card_content_rect(item);
        over_text = ::PtInRect(&content, point) != FALSE;
    } else {
        ListRowTexts texts;
        if (list == shelves_hwnd_) {
            // The divider row is no button.
            if (data < 0 || static_cast<size_t>(data) >= shelves_.size()) return false;
            texts = shelf_row_texts(shelves_[static_cast<size_t>(data)], item);
        } else if (list == manage_nodes_hwnd_ && data >= 0 && static_cast<size_t>(data) < manage_nodes_.size()) {
            texts = manage_node_texts(manage_nodes_[static_cast<size_t>(data)], item);
        }
        if (texts.name_font) {
            const HDC dc = ::GetDC(list);
            if (!dc) return false;
            const RECT name = drawn_text_box(dc, texts.name_font, texts.name, texts.name_rc, kRowNameFormat);
            const RECT count = drawn_text_box(dc, texts.count_font, texts.count, texts.count_rc, kRowCountFormat);
            ::ReleaseDC(list, dc);
            over_text = ::PtInRect(&name, point) || ::PtInRect(&count, point);
        }
    }
    ::SetCursor(::LoadCursorW(nullptr, over_text ? IDC_ARROW : IDC_HAND));
    return true;
}

RECT FilterLibraryDialog::row_edit_frame(HWND edit) const noexcept {
    // The placement edits sit 8 px across and 4 px down inside the frames rows_wnd_proc draws.
    RECT frame{};
    ::GetWindowRect(edit, &frame);
    ::MapWindowPoints(nullptr, rows_hwnd_, reinterpret_cast<POINT*>(&frame), 2);
    ::InflateRect(&frame, dp(8, dpi_), dp(4, dpi_));
    return frame;
}

bool FilterLibraryDialog::handle_set_cursor(HWND surface, LPARAM lparam) const noexcept {
    if (LOWORD(lparam) != HTCLIENT) return false;
    POINT point{};
    if (!::GetCursorPos(&point) || !::ScreenToClient(surface, &point)) return false;
    const auto show = [](LPCWSTR cursor) {
        ::SetCursor(::LoadCursorW(nullptr, cursor));
        return true;
    };
    if (surface == modal_hwnd_ && ::PtInRect(&close_x_rect_, point)) return show(close_blocked() ? IDC_NO : IDC_HAND);

    // A text field is its whole drawn frame, not only the borderless edit inside it.
    const auto in_field = [&](HWND edit, const RECT& frame) {
        return edit && ::IsWindowVisible(edit) && ::PtInRect(&frame, point);
    };
    if (surface == modal_hwnd_) {
        for (const auto& [edit, frame] : {std::pair{search_hwnd_, search_rect_},
                 std::pair{manage_search_hwnd_, manage_search_rect_}, std::pair{panel_edit_hwnd_, panel_edit_rect_}}) {
            if (in_field(edit, frame)) return show(::IsWindowEnabled(edit) ? IDC_IBEAM : IDC_NO);
        }
    } else if (surface == rows_hwnd_) {
        for (const PlacementControls& c : row_controls_) {
            for (HWND edit : {c.new_name, c.label}) {
                if (edit && in_field(edit, row_edit_frame(edit))) {
                    return show(::IsWindowEnabled(edit) ? IDC_IBEAM : IDC_NO);
                }
            }
        }
    }

    // The window hit test skips a disabled drawn button, so its parent answers for it.
    const HWND child = ::ChildWindowFromPointEx(surface, point, CWP_SKIPINVISIBLE);
    if (child && child != surface && !::IsWindowEnabled(child)
        && ::GetWindowSubclass(child, button_proc, kButtonSubclass, nullptr)) {
        return show(IDC_NO);
    }
    return false;
}

void FilterLibraryDialog::draw_shelf_item(const DRAWITEMSTRUCT& item) {
    if (item.itemID == static_cast<UINT>(-1)) return;
    const HDC hdc = item.hDC;
    const COLORREF bg = to_colorref(theme_.chain_editor_bg);
    const bool selected = (item.itemState & ODS_SELECTED) != 0;
    fill_rect_solid(hdc, item.rcItem, selected ? to_colorref(theme_.bg_600) : bg);
    const LPARAM data = static_cast<LPARAM>(item.itemData);
    if (data < 0 || static_cast<size_t>(data) >= shelves_.size()) {
        const int y = (item.rcItem.top + item.rcItem.bottom) / 2;
        fill_rect_solid(hdc, {item.rcItem.left + dp(8, dpi_), y, item.rcItem.right - dp(8, dpi_), y + 1},
            to_colorref(theme_.bg_600));
        return;
    }
    const ListRowTexts texts = shelf_row_texts(shelves_[static_cast<size_t>(data)], item.rcItem);
    ::SetBkMode(hdc, TRANSPARENT);
    ::SetTextColor(hdc, to_colorref(theme_.fg_000));
    HGDIOBJ old = ::SelectObject(hdc, texts.name_font);
    draw_text(hdc, texts.name, texts.name_rc, kRowNameFormat);
    ::SetTextColor(hdc, to_colorref(theme_.fg_300));
    ::SelectObject(hdc, texts.count_font);
    draw_text(hdc, texts.count, texts.count_rc, kRowCountFormat);
    ::SelectObject(hdc, old);
    if ((item.itemState & ODS_FOCUS) != 0) ::DrawFocusRect(hdc, &item.rcItem);
}

void FilterLibraryDialog::draw_field_frame(HDC hdc, RECT outer, bool focused) const {
    const FilterControlPaint paint = filter_control_paint(theme_, FilterControlKind::Field, {.focused = focused});
    draw_round_box(hdc, outer, dp(6, dpi_), to_colorref(paint.fill), to_colorref(paint.border),
        std::max(1, static_cast<int>(dpi_ / 96u)));
}

void FilterLibraryDialog::draw_button(const DRAWITEMSTRUCT& item) {
    const HWND hwnd = item.hwndItem;
    const HDC hdc = item.hDC;
    FilterControlState state;
    state.hover = hovered_button_ == hwnd;
    state.pressed = (item.itemState & ODS_SELECTED) != 0;
    state.disabled = (item.itemState & ODS_DISABLED) != 0;
    state.focused = (item.itemState & ODS_FOCUS) != 0 && (item.itemState & ODS_NOFOCUSRECT) == 0;

    enum class Shape : uint8_t { Button, Check, Choice };
    Shape shape = Shape::Button;
    FilterControlKind kind = FilterControlKind::Secondary;
    std::string label = window_text_utf8(hwnd);
    if (hwnd == view_library_hwnd_ || hwnd == view_add_file_hwnd_ || hwnd == view_manage_hwnd_) {
        kind = FilterControlKind::Toggle;
        state.checked = (hwnd == view_library_hwnd_ && page_ == Page::Library)
            || (hwnd == view_add_file_hwnd_ && page_ == Page::AddFile) || (hwnd == view_manage_hwnd_ && page_ == Page::Manage);
    } else if (hwnd == panel_ok_hwnd_) {
        kind = manage_panel_ == ManagePanel::Confirm
                && (confirm_action_ == FilterManageAction::DeleteNode || confirm_action_ == FilterManageAction::RemoveFilter)
            ? FilterControlKind::Danger : FilterControlKind::Primary;
    } else if (hwnd == remove_filter_hwnd_ || hwnd == delete_node_hwnd_) {
        kind = FilterControlKind::Danger;
    } else if (hwnd == action_hwnd_ || hwnd == pick_hwnd_ || hwnd == pick_folder_hwnd_ || hwnd == place_install_hwnd_
               || hwnd == close_hwnd_) {
        kind = FilterControlKind::Primary;
    } else if (hwnd == remove_hwnd_ || hwnd == remove_confirm_hwnd_) {
        kind = FilterControlKind::Danger;
    } else if (hwnd == favourite_hwnd_) {
        shape = Shape::Check;
        state.checked = std::find(favourites_.begin(), favourites_.end(), selected_id_) != favourites_.end();
    } else if (hwnd == remove_deps_hwnd_) {
        shape = Shape::Check;
        state.checked = remove_unused_dependencies_;
    }
    for (size_t i = 0; placement_ && i < row_controls_.size() && i < placement_->rows.size(); ++i) {
        if (hwnd == row_controls_[i].hide) {
            shape = Shape::Check;
            state.checked = placement_->rows[i].hide;
        } else if (hwnd == row_controls_[i].node) {
            shape = Shape::Choice;
            const size_t choice = filter_placement_choice(placement_->rows[i], placement_targets_);
            label = choice < placement_targets_.size() ? placement_targets_[choice]
                                                       : tr("filterLibrary.place.newNode", "New node...");
            state.focused = state.focused || node_choice_open_ == hwnd;
        }
    }

    RECT rc = item.rcItem;
    fill_rect_solid(hdc, rc, to_colorref(theme_.chain_editor_bg));
    ::SetBkMode(hdc, TRANSPARENT);
    HGDIOBJ old_font = ::SelectObject(hdc, body_font_);
    const int radius = dp(6, dpi_);
    const int border_w = std::max(1, static_cast<int>(dpi_ / 96u));
    if (shape == Shape::Button) {
        const FilterControlPaint paint = filter_control_paint(theme_, kind, state);
        RECT body = rc;
        if (paint.focus_ring) {
            // SettingsDialog's draw_settings_button_background: a ring around the button.
            const COLORREF ring = blend_rgb(to_colorref(paint.surface), to_colorref(theme_.accent), 0.6f);
            draw_round_box(hdc, rc, radius + dp(2, dpi_), ring);
            ::InflateRect(&body, -dp(3, dpi_), -dp(3, dpi_));
        }
        draw_round_box(hdc, body, radius, to_colorref(paint.fill));
        ::SelectObject(hdc, bold_font_);
        ::SetTextColor(hdc, to_colorref(paint.ink));
        draw_text(hdc, label, body, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    } else if (shape == Shape::Check) {
        const int box = dp(16, dpi_);
        const int box_top = rc.top + (rc.bottom - rc.top - box) / 2;
        const RECT square{rc.left + dp(2, dpi_), box_top, rc.left + dp(2, dpi_) + box, box_top + box};
        const FilterControlPaint field = filter_control_paint(theme_, FilterControlKind::Field, state);
        if (state.checked) {
            const FilterControlPaint on = filter_control_paint(theme_, FilterControlKind::Toggle, state);
            draw_round_box(hdc, square, dp(3, dpi_), to_colorref(on.fill));
            HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi_)), to_colorref(on.ink));
            HGDIOBJ old_pen = ::SelectObject(hdc, pen);
            ::MoveToEx(hdc, square.left + box / 4, square.top + box / 2, nullptr);
            ::LineTo(hdc, square.left + box * 5 / 12, square.top + box * 7 / 10);
            ::LineTo(hdc, square.left + box * 3 / 4, square.top + box * 3 / 10);
            ::SelectObject(hdc, old_pen);
            ::DeleteObject(pen);
        } else {
            draw_round_box(hdc, square, dp(3, dpi_), to_colorref(field.fill), to_colorref(field.border), border_w);
        }
        if (state.focused) {
            RECT ring = square;
            ::InflateRect(&ring, dp(2, dpi_), dp(2, dpi_));
            HGDIOBJ old_brush = ::SelectObject(hdc, ::GetStockObject(NULL_BRUSH));
            HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi_)), to_colorref(theme_.accent));
            HGDIOBJ old_pen = ::SelectObject(hdc, pen);
            ::RoundRect(hdc, ring.left, ring.top, ring.right, ring.bottom, dp(8, dpi_), dp(8, dpi_));
            ::SelectObject(hdc, old_pen);
            ::SelectObject(hdc, old_brush);
            ::DeleteObject(pen);
        }
        ::SetTextColor(hdc, to_colorref(field.ink));
        draw_text(hdc, label, {square.right + dp(8, dpi_), rc.top, rc.right, rc.bottom},
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    } else {
        // SettingsDialog::paint_themed_combo: the closed select's field, its value and a chevron.
        const FilterControlPaint paint = filter_control_paint(theme_, FilterControlKind::Field, state);
        draw_round_box(hdc, rc, radius, to_colorref(paint.fill), to_colorref(paint.border), border_w);
        ::SetTextColor(hdc, to_colorref(paint.ink));
        const int arrow = dp(28, dpi_);
        draw_text(hdc, label, {rc.left + dp(10, dpi_), rc.top, rc.right - arrow, rc.bottom},
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        draw_chevron_down(hdc, {rc.right - arrow, rc.top, rc.right - dp(4, dpi_), rc.bottom}, to_colorref(paint.ink), dpi_);
    }
    ::SelectObject(hdc, old_font);
}

void FilterLibraryDialog::open_node_choice(size_t row) {
    if (!placement_ || row >= placement_->rows.size() || row >= row_controls_.size() || node_choice_open_) return;
    const HWND trigger = row_controls_[row].node;
    std::vector<std::pair<std::string, std::string>> options;
    for (size_t i = 0; i < placement_targets_.size(); ++i) options.emplace_back(std::to_string(i), placement_targets_[i]);
    options.emplace_back(std::to_string(placement_targets_.size()), tr("filterLibrary.place.newNode", "New node..."));
    const std::string current = std::to_string(filter_placement_choice(placement_->rows[row], placement_targets_));
    const auto placement = [this, trigger](UINT) -> InlinePopupPlacement {
        RECT field{};
        if (!::GetWindowRect(trigger, &field)) return {};
        ::MapWindowPoints(nullptr, modal_hwnd_, reinterpret_cast<POINT*>(&field), 2);
        return {{static_cast<float>(field.left), static_cast<float>(field.top), static_cast<float>(field.right),
                 static_cast<float>(field.bottom)},
                static_cast<float>(dpi_) / 96.0f};
    };
    // SettingsDialog::show_settings_select: the app's own list popup, styled for the theme.
    const PlainSelectPopupStyle style{body_font_face_,
        theme_.is_light ? RGB(255, 255, 255) : to_colorref(theme_.bg_700),
        theme_.is_light ? RGB(26, 32, 44) : blend_rgb(to_colorref(theme_.bg_700), RGB(255, 255, 255), 0.92f),
        theme_.is_light, 14.0f, 12};
    std::optional<MSG> owner_input;
    node_choice_open_ = trigger;
    ::InvalidateRect(trigger, nullptr, FALSE);
    const std::optional<JsonValue> chosen = show_plain_select_popup(modal_hwnd_, hinstance_, options,
        window_text_utf8(row_controls_[row].function), current, placement, style, [](HWND, const JsonValue*) {},
        owner_input, [this](HWND target) { return backdrop_.owns_window(target); });
    node_choice_open_ = nullptr;
    if (!placement_ || row >= placement_->rows.size() || row >= row_controls_.size()) return;
    ::InvalidateRect(trigger, nullptr, FALSE);
    if (!chosen || !chosen->is_string()) return;
    const size_t choice = static_cast<size_t>(std::stoul(chosen->as_string()));
    choose_filter_placement(placement_->rows[row], placement_targets_, choice);
    {
        const ScopedFlag guard(suppress_control_events_);
        set_window_text_utf8(row_controls_[row].new_name,
            placement_->rows[row].new_node ? placement_->rows[row].node : std::string());
    }
    layout_placement_rows();
    refresh_placement_problems();
    if (placement_->rows[row].new_node) ::SetFocus(row_controls_[row].new_name);
}

void FilterLibraryDialog::advance_loading() {
    switch (filter_next_load_step(backend_ready_, snapshot_.in_progress, catalog_ != nullptr, layout_ != nullptr,
        catalog_failed_)) {
        case FilterLoadStep::Catalog:
            // A refused start (another job holds the backend) waits for Retry instead of trying on every event.
            if (!start_job(make_filter_catalog_job(false))) catalog_failed_ = true;
            break;
        case FilterLoadStep::Layout:
            (void)start_job(make_filter_layout_job());
            break;
        case FilterLoadStep::WaitForBackend:
        case FilterLoadStep::None:
            break;
    }
}

void FilterLibraryDialog::begin_remove() {
    const FilterCatalogEntry* entry = selected_entry();
    if (!entry || snapshot_.in_progress) return;
    const FilterRemoveOffer offer = filter_remove_offer(*entry, layout_.get());
    if (!offer.offered || !offer.required_by.empty()) return;
    remove_confirming_ = true;
    remove_unused_dependencies_ = true;
    refresh_details();
    layout_controls();
    ::SetFocus(remove_cancel_hwnd_);
}

void FilterLibraryDialog::confirm_remove() {
    const FilterCatalogEntry* entry = selected_entry();
    remove_confirming_ = false;
    if (entry && layout_ && !snapshot_.in_progress) {
        const FilterRemoveOffer offer = filter_remove_offer(*entry, layout_.get());
        if (offer.offered && offer.required_by.empty()) {
            (void)start_job(make_filter_remove_job({entry->identifier}, layout_->revision,
                remove_unused_dependencies_ && !offer.unused_dependencies.empty()));
        }
    }
    refresh_details();
    layout_controls();
}

const FilterManageNode* FilterLibraryDialog::selected_manage_node() const noexcept {
    for (const FilterManageNode& node : manage_nodes_) {
        if (node.name == manage_node_name_) return &node;
    }
    return nullptr;
}

const FilterManageEntry* FilterLibraryDialog::selected_manage_entry() const noexcept {
    for (const FilterManageEntry& entry : manage_entries_) {
        if (entry.id == manage_entry_id_) return &entry;
    }
    return nullptr;
}

void FilterLibraryDialog::refresh_manage(bool rebuild_lists) {
    if (!manage_nodes_hwnd_) return;
    const ScopedFlag guard(suppress_control_events_);
    static const FilterLayout kEmpty;
    const FilterLayout& layout = layout_ ? *layout_ : kEmpty;
    if (rebuild_lists) {
        manage_nodes_ = filter_manage_nodes(layout);
        if (!selected_manage_node() && !manage_nodes_.empty()) manage_node_name_ = manage_nodes_.front().name;
        ::SendMessageW(manage_nodes_hwnd_, WM_SETREDRAW, FALSE, 0);
        ::SendMessageW(manage_nodes_hwnd_, LB_RESETCONTENT, 0, 0);
        int selected = -1;
        for (size_t i = 0; i < manage_nodes_.size(); ++i) {
            ::SendMessageW(manage_nodes_hwnd_, LB_ADDSTRING, 0, static_cast<LPARAM>(i));
            if (manage_nodes_[i].name == manage_node_name_) selected = static_cast<int>(i);
        }
        // The last row starts a new node.
        ::SendMessageW(manage_nodes_hwnd_, LB_ADDSTRING, 0, static_cast<LPARAM>(manage_nodes_.size()));
        ::SendMessageW(manage_nodes_hwnd_, LB_SETCURSEL, static_cast<WPARAM>(selected), 0);
        ::SendMessageW(manage_nodes_hwnd_, WM_SETREDRAW, TRUE, 0);
        ::InvalidateRect(manage_nodes_hwnd_, nullptr, TRUE);

        manage_entries_ = filter_manage_entries(layout, manage_node_name_, window_text_utf8(manage_search_hwnd_));
        if (!selected_manage_entry()) manage_entry_id_ = manage_entries_.empty() ? std::string() : manage_entries_.front().id;
        ::SendMessageW(manage_entries_hwnd_, WM_SETREDRAW, FALSE, 0);
        ::SendMessageW(manage_entries_hwnd_, LB_RESETCONTENT, 0, 0);
        selected = -1;
        for (size_t i = 0; i < manage_entries_.size(); ++i) {
            ::SendMessageW(manage_entries_hwnd_, LB_ADDSTRING, 0, static_cast<LPARAM>(i));
            if (manage_entries_[i].id == manage_entry_id_) selected = static_cast<int>(i);
        }
        ::SendMessageW(manage_entries_hwnd_, LB_SETCURSEL, static_cast<WPARAM>(selected), 0);
        ::SendMessageW(manage_entries_hwnd_, WM_SETREDRAW, TRUE, 0);
        ::InvalidateRect(manage_entries_hwnd_, nullptr, TRUE);
    }

    const FilterManageEntry* entry = selected_manage_entry();
    const FilterEntryActions actions = entry ? filter_entry_actions(*entry, snapshot_.in_progress) : FilterEntryActions{};
    set_window_text_utf8(hide_hwnd_, tr(entry ? actions.hide_text : FilterText{"filterLibrary.manage.hide", "Hide"}));
    ::EnableWindow(move_hwnd_, actions.move);
    ::EnableWindow(rename_entry_hwnd_, actions.rename);
    ::EnableWindow(hide_hwnd_, actions.hide);
    ::EnableWindow(remove_filter_hwnd_, actions.remove);
    const FilterManageNode* node = selected_manage_node();
    ::EnableWindow(rename_node_hwnd_, node && node->user && !snapshot_.in_progress);
    ::EnableWindow(delete_node_hwnd_, node && node->user && !snapshot_.in_progress);
    ::EnableWindow(panel_ok_hwnd_, !snapshot_.in_progress);
    ::EnableWindow(panel_alt_hwnd_, !snapshot_.in_progress);
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
}

void FilterLibraryDialog::layout_manage(int top, int bottom, int pad, int gap, int control_h) {
    RECT client{};
    ::GetClientRect(modal_hwnd_, &client);
    const int cw = client.right;
    const bool manage = page_ == Page::Manage;
    const int nodes_w = dp(kShelvesWidthCss, dpi_);
    move_child(manage_nodes_hwnd_, pad, top, nodes_w, bottom - top, manage);
    const int right_x = pad + nodes_w + gap;
    const int right_w = cw - pad - right_x;
    const FilterManageNode* node = selected_manage_node();
    const bool user_node = manage && node && node->user;
    const int small_w = dp(130, dpi_);
    manage_header_rect_ = manage ? RECT{right_x, top, cw - pad - (user_node ? 2 * small_w + 2 * gap : 0), top + control_h}
                                 : RECT{};
    move_child(delete_node_hwnd_, cw - pad - small_w, top, small_w, control_h, user_node);
    move_child(rename_node_hwnd_, cw - pad - 2 * small_w - gap, top, small_w, control_h, user_node);

    const int bar_y = bottom - control_h;
    const int button_w = (right_w - 3 * gap) / 4;
    move_child(move_hwnd_, right_x, bar_y, button_w, control_h, manage);
    move_child(rename_entry_hwnd_, right_x + (button_w + gap), bar_y, button_w, control_h, manage);
    move_child(hide_hwnd_, right_x + 2 * (button_w + gap), bar_y, button_w, control_h, manage);
    move_child(remove_filter_hwnd_, right_x + 3 * (button_w + gap), bar_y, button_w, control_h, manage);

    // The panel: a line of text, then the name field or the extra box, and its buttons.
    const bool panel = manage && manage_panel_ != ManagePanel::None;
    const int line = dp(kLineHeightCss, dpi_);
    const bool removing = panel && manage_panel_ == ManagePanel::Confirm && confirm_action_ == FilterManageAction::RemoveFilter;
    const int lines = panel ? 2 + static_cast<int>(!confirm_.in_chain.empty()) : 0;
    panel_rect_ = panel ? RECT{right_x, bar_y - gap - (lines * line + control_h + gap), cw - pad, bar_y - gap} : RECT{};
    const int row_y = panel_rect_.bottom - control_h;
    const bool naming = panel && manage_panel_ != ManagePanel::Confirm;
    const int field_inset = dp(10, dpi_);
    const int edit_h = dp(20, dpi_);
    const int buttons_w = 3 * (dp(110, dpi_) + gap);
    panel_edit_rect_ = naming ? RECT{right_x, row_y, cw - pad - buttons_w, row_y + control_h} : RECT{};
    move_child(panel_edit_hwnd_, right_x + field_inset, row_y + (control_h - edit_h) / 2,
        cw - pad - buttons_w - right_x - 2 * field_inset, edit_h, naming);
    if (manage) {
        // Remove filter's dependencies box, as in the Library's confirmation (the Library lays it out there).
        const bool deps = removing && layout_
            && !filter_remove_offer(installed_package(confirm_target_package_),
                   layout_.get()).unused_dependencies.empty();
        move_child(remove_deps_hwnd_, right_x, row_y, cw - pad - buttons_w - right_x, control_h, deps);
    }
    const int b = dp(110, dpi_);
    move_child(panel_cancel_hwnd_, cw - pad - b, row_y, b, control_h, panel);
    move_child(panel_ok_hwnd_, cw - pad - 2 * b - gap, row_y, b, control_h, panel);
    move_child(panel_alt_hwnd_, cw - pad - 3 * b - 2 * gap, row_y, b, control_h,
        panel && manage_panel_ == ManagePanel::Confirm && confirm_.offers_any_function);

    const int list_top = top + control_h + gap;
    const int list_bottom = (panel ? panel_rect_.top : bar_y) - gap;
    move_child(manage_entries_hwnd_, right_x, list_top, right_w, list_bottom - list_top, manage);
}

void FilterLibraryDialog::draw_manage_node(const DRAWITEMSTRUCT& item) {
    if (item.itemID == static_cast<UINT>(-1)) return;
    const HDC hdc = item.hDC;
    const bool selected = (item.itemState & ODS_SELECTED) != 0;
    fill_rect_solid(hdc, item.rcItem, selected ? to_colorref(theme_.bg_600) : to_colorref(theme_.chain_editor_bg));
    ::SetBkMode(hdc, TRANSPARENT);
    RECT text = item.rcItem;
    text.left += dp(8, dpi_);
    text.right -= dp(8, dpi_);
    if (item.itemData >= manage_nodes_.size()) {
        HGDIOBJ old = ::SelectObject(hdc, bold_font_);
        ::SetTextColor(hdc, to_colorref(theme_.accent));
        draw_text(hdc, "+ " + tr("filterLibrary.manage.newNode", "New node"), text, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        ::SelectObject(hdc, old);
        return;
    }
    const ListRowTexts texts = manage_node_texts(manage_nodes_[item.itemData], item.rcItem);
    HGDIOBJ old = ::SelectObject(hdc, texts.name_font);
    ::SetTextColor(hdc, to_colorref(theme_.fg_000));
    draw_text(hdc, texts.name, texts.name_rc, kRowNameFormat);
    ::SetTextColor(hdc, to_colorref(theme_.fg_300));
    ::SelectObject(hdc, texts.count_font);
    draw_text(hdc, texts.count, texts.count_rc, kRowCountFormat);
    ::SelectObject(hdc, old);
    if ((item.itemState & ODS_FOCUS) != 0) ::DrawFocusRect(hdc, &item.rcItem);
}

void FilterLibraryDialog::draw_manage_entry(const DRAWITEMSTRUCT& item) {
    if (item.itemID == static_cast<UINT>(-1) || item.itemData >= manage_entries_.size()) return;
    const FilterManageEntry& entry = manage_entries_[item.itemData];
    const HDC hdc = item.hDC;
    const bool selected = (item.itemState & ODS_SELECTED) != 0;
    const COLORREF row_bg = selected ? to_colorref(theme_.bg_600) : to_colorref(theme_.chain_editor_bg);
    fill_rect_solid(hdc, item.rcItem, row_bg);
    fill_rect_solid(hdc, {item.rcItem.left, item.rcItem.bottom - 1, item.rcItem.right, item.rcItem.bottom},
        to_colorref(theme_.bg_700));
    // A hidden entry stays listed, dimmed.
    const float opacity = entry.hidden ? kGreyedOpacity : 1.0f;
    const COLORREF fg = blend_rgb(row_bg, to_colorref(theme_.fg_000), opacity);
    const COLORREF muted = blend_rgb(row_bg, to_colorref(theme_.fg_300), opacity);
    const int pad = dp(12, dpi_);
    const int half = (item.rcItem.top + item.rcItem.bottom) / 2;
    const int package_w = dp(200, dpi_);
    ::SetBkMode(hdc, TRANSPARENT);
    HGDIOBJ old = ::SelectObject(hdc, bold_font_);
    ::SetTextColor(hdc, fg);
    std::string label = entry.label;
    if (entry.hidden) label += " (" + tr("filterLibrary.manage.hidden", "hidden") + ")";
    if (!window_text_utf8(manage_search_hwnd_).empty()) label += "  \xC2\xB7 " + entry.node_name;
    draw_text(hdc, label, {item.rcItem.left + pad, item.rcItem.top + dp(6, dpi_), item.rcItem.right - package_w, half},
        DT_LEFT | DT_BOTTOM | DT_SINGLELINE | DT_END_ELLIPSIS);
    ::SelectObject(hdc, mono_font_);
    ::SetTextColor(hdc, muted);
    draw_text(hdc, entry.id, {item.rcItem.left + pad, half + dp(2, dpi_), item.rcItem.right - package_w, item.rcItem.bottom},
        DT_LEFT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS);
    if (!entry.package_name.empty()) {
        ::SelectObject(hdc, small_font_);
        draw_text(hdc, tr_format("filterLibrary.manage.fromPackage", "from {{package}}", {{"package", entry.package_name}}),
            {item.rcItem.right - package_w, item.rcItem.top, item.rcItem.right - pad, item.rcItem.bottom},
            DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }
    ::SelectObject(hdc, old);
    if ((item.itemState & ODS_FOCUS) != 0) ::DrawFocusRect(hdc, &item.rcItem);
}

void FilterLibraryDialog::paint_manage(HDC hdc) {
    draw_field_frame(hdc, manage_search_rect_, ::GetFocus() == manage_search_hwnd_);
    const int line = dp(kLineHeightCss, dpi_);
    ::SetBkMode(hdc, TRANSPARENT);
    HGDIOBJ old = ::SelectObject(hdc, title_font_);
    ::SetTextColor(hdc, to_colorref(theme_.fg_000));
    const std::string query = window_text_utf8(manage_search_hwnd_);
    draw_text(hdc, query.empty() ? manage_node_name_ : tr("filterLibrary.manage.searchResults", "Entries that match"),
        manage_header_rect_, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    if (!layout_) {
        ::SelectObject(hdc, body_font_);
        ::SetTextColor(hdc, to_colorref(theme_.fg_300));
        RECT r = manage_header_rect_;
        r.top = r.bottom + line;
        r.bottom = r.top + 2 * line;
        draw_text(hdc, tr("filterLibrary.manage.loading", "The node layout is loading."), r, DT_LEFT | DT_TOP | DT_WORDBREAK);
    }
    if (!::IsRectEmpty(&panel_rect_)) {
        draw_round_box(hdc, panel_rect_, dp(6, dpi_), to_colorref(theme_.bg_700));
        RECT text{panel_rect_.left + dp(12, dpi_), panel_rect_.top + dp(6, dpi_), panel_rect_.right - dp(12, dpi_),
            panel_rect_.top + dp(6, dpi_) + line};
        ::SelectObject(hdc, body_font_);
        ::SetTextColor(hdc, to_colorref(theme_.fg_000));
        std::string question;
        switch (manage_panel_) {
            case ManagePanel::NewNode:
            case ManagePanel::MoveToNewNode:
                question = tr("filterLibrary.manage.newNodeName", "Name of the new node:");
                break;
            case ManagePanel::RenameNode:
                question = tr("filterLibrary.manage.renameNodeName", "New name of the node:");
                break;
            case ManagePanel::RenameEntry:
                question = tr("filterLibrary.manage.renameEntryName", "Name in the node's Method list (empty: the default):");
                break;
            case ManagePanel::Confirm:
                question = tr_format(confirm_.question.key, confirm_.question.english,
                    {{"name", confirm_.name}, {"others", join(confirm_.others, ", ")}});
                break;
            case ManagePanel::None:
                break;
        }
        draw_text(hdc, question, text, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        ::SelectObject(hdc, small_font_);
        if (manage_panel_ == ManagePanel::Confirm && confirm_action_ == FilterManageAction::RemoveFilter) {
            const FilterRemoveOffer offer = filter_remove_offer(
                installed_package(confirm_target_package_), layout_.get());
            if (!offer.required_by.empty()) {
                ::OffsetRect(&text, 0, line);
                ::SetTextColor(hdc, to_colorref(theme_.node_invalid_fg));
                draw_text(hdc, tr_format("filterLibrary.remove.neededByText", "{{packages}} need it. Remove those first.",
                                   {{"packages", join(offer.required_by, ", ")}}),
                    text, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            }
        }
        if (manage_panel_ != ManagePanel::Confirm && manage_panel_ != ManagePanel::RenameEntry) {
            // The name's problem, from the model, beside the field (check_filter_node_name).
            const FilterLayout empty;
            const FilterNameProblem problem = check_filter_node_name(window_text_utf8(panel_edit_hwnd_),
                layout_ ? *layout_ : empty,
                manage_panel_ == ManagePanel::RenameNode && selected_manage_node() ? selected_manage_node()->key
                                                                                    : std::string_view());
            if (problem != FilterNameProblem::None) {
                ::OffsetRect(&text, 0, line);
                ::SetTextColor(hdc, to_colorref(theme_.node_invalid_fg));
                draw_text(hdc, tr(filter_name_problem_text(problem)), text, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            }
        }
        if (!confirm_.in_chain.empty() && manage_panel_ == ManagePanel::Confirm) {
            ::OffsetRect(&text, 0, line);
            ::SetTextColor(hdc, to_colorref(theme_.node_invalid_fg));
            draw_text(hdc, tr_format("filterLibrary.manage.chainUses",
                               "The open chain uses {{functions}}: check those nodes after saving.",
                               {{"functions", join(confirm_.in_chain, ", ")}}),
                text, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        }
        draw_field_frame(hdc, panel_edit_rect_, ::GetFocus() == panel_edit_hwnd_);
    }
    ::SelectObject(hdc, old);
}

void FilterLibraryDialog::open_manage_panel(ManagePanel panel, std::string text) {
    manage_panel_ = panel;
    if (panel != ManagePanel::Confirm) confirm_ = {};
    {
        const ScopedFlag guard(suppress_control_events_);
        set_window_text_utf8(panel_edit_hwnd_, text);
    }
    std::string ok;
    switch (panel) {
        case ManagePanel::NewNode:
        case ManagePanel::MoveToNewNode: ok = tr("filterLibrary.manage.create", "Create"); break;
        case ManagePanel::RenameNode:
        case ManagePanel::RenameEntry: ok = tr("filterLibrary.manage.rename", "Rename"); break;
        case ManagePanel::Confirm:
            ok = confirm_action_ == FilterManageAction::DeleteNode ? tr("filterLibrary.manage.deleteNode", "Delete node")
                : confirm_action_ == FilterManageAction::RemoveFilter ? tr("filterLibrary.remove.confirm", "Remove")
                                                                      : tr("filterLibrary.manage.continue", "Continue");
            break;
        case ManagePanel::None: break;
    }
    set_window_text_utf8(panel_ok_hwnd_, ok);
    layout_controls();
    if (panel == ManagePanel::None) ::SetFocus(manage_entries_hwnd_);
    else if (panel == ManagePanel::Confirm) ::SetFocus(panel_cancel_hwnd_);
    else {
        ::SetFocus(panel_edit_hwnd_);
        ::SendMessageW(panel_edit_hwnd_, EM_SETSEL, 0, -1);
    }
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
}

void FilterLibraryDialog::save_layout_edit(const FilterLayoutEdit& edit) {
    // Each action is saved at once, as SettingsDialog saves each change: one layout POST on the reply's revision.
    if (!edit.changed()) return;
    manage_panel_ = ManagePanel::None;
    (void)start_job(edit.make_job());
    layout_controls();
}

void FilterLibraryDialog::ask_or_save(FilterManageAction action, std::string target, std::string move_to) {
    if (!layout_ || snapshot_.in_progress) return;
    confirm_action_ = action;
    confirm_target_ = std::move(target);
    confirm_move_to_ = std::move(move_to);
    confirm_ = filter_manage_confirm(*layout_, action, confirm_target_, callbacks_.chain_functions());
    confirm_target_package_.clear();
    if (action == FilterManageAction::RemoveFilter) {
        for (const FilterPlacementEntry& place : layout_->placements) {
            if (place.id == confirm_target_) confirm_target_package_ = place.package;
        }
        remove_unused_dependencies_ = true;
        const FilterRemoveOffer offer = filter_remove_offer(
            installed_package(confirm_target_package_), layout_.get());
        set_window_text_utf8(remove_deps_hwnd_, tr_format("filterLibrary.remove.unusedDependencies",
            "Also remove what only it needed: {{packages}}", {{"packages", join(offer.unused_dependencies, ", ")}}));
    }
    if (confirm_.needed) {
        open_manage_panel(ManagePanel::Confirm);
    } else {
        // Saved at once: the panel takes the confirmed path (an open name panel is left).
        manage_panel_ = ManagePanel::Confirm;
        manage_panel_ok(false);
        if (manage_panel_ == ManagePanel::Confirm) open_manage_panel(ManagePanel::None);
    }
}

void FilterLibraryDialog::manage_panel_ok(bool alternative) {
    if (!layout_ || snapshot_.in_progress) return;
    FilterLayoutEdit edit(*layout_);
    const FilterManageNode* node = selected_manage_node();
    const std::string name = window_text_utf8(panel_edit_hwnd_);
    switch (manage_panel_) {
        case ManagePanel::NewNode:
            if (edit.add_node(name) != FilterNameProblem::None) return;
            manage_node_name_ = name;
            save_layout_edit(edit);
            return;
        case ManagePanel::MoveToNewNode:
            if (edit.add_node(name) != FilterNameProblem::None || !edit.move(manage_entry_id_, name)) return;
            save_layout_edit(edit);
            return;
        case ManagePanel::RenameNode:
            if (!node || edit.rename_node(node->key, name) != FilterNameProblem::None) return;
            manage_node_name_ = name;
            save_layout_edit(edit);
            return;
        case ManagePanel::RenameEntry:
            if (edit.rename_entry(manage_entry_id_, name)) save_layout_edit(edit);
            return;
        case ManagePanel::Confirm:
        case ManagePanel::None:
            break;
    }
    switch (confirm_action_) {
        case FilterManageAction::Move:
            if (edit.move(confirm_target_, confirm_move_to_)) save_layout_edit(edit);
            break;
        case FilterManageAction::Hide: {
            const auto place = std::find_if(layout_->placements.begin(), layout_->placements.end(),
                                            [&](const FilterPlacementEntry& p) { return p.id == confirm_target_; });
            if (place != layout_->placements.end() && edit.hide(confirm_target_, !place->hidden)) save_layout_edit(edit);
            break;
        }
        case FilterManageAction::DeleteNode: {
            std::map<std::string, std::string> owners;
            for (const FilterPlacementEntry& place : layout_->placements) owners[place.id] = place.package;
            const auto target = std::find_if(manage_nodes_.begin(), manage_nodes_.end(),
                                             [&](const FilterManageNode& n) { return n.name == confirm_target_; });
            if (target != manage_nodes_.end() && edit.delete_node(target->key, alternative, owners)) {
                manage_node_name_.clear();
                save_layout_edit(edit);
            }
            break;
        }
        case FilterManageAction::RemoveFilter: {
            const FilterRemoveOffer offer = filter_remove_offer(
                installed_package(confirm_target_package_), layout_.get());
            if (!offer.offered || !offer.required_by.empty()) return;
            manage_panel_ = ManagePanel::None;
            (void)start_job(make_filter_remove_job({confirm_target_package_}, layout_->revision,
                remove_unused_dependencies_ && !offer.unused_dependencies.empty()));
            layout_controls();
            break;
        }
    }
}

void FilterLibraryDialog::open_move_choice() {
    const FilterManageEntry* entry = selected_manage_entry();
    if (!entry || !layout_ || snapshot_.in_progress) return;
    // The app's own list popup (SettingsDialog::show_settings_select), as for the placement rows.
    std::vector<std::pair<std::string, std::string>> options;
    for (const FilterManageNode& node : manage_nodes_) {
        if (node.name != entry->node_name) options.emplace_back(node.name, node.name);
    }
    options.emplace_back(std::string(), tr("filterLibrary.place.newNode", "New node..."));
    const HWND trigger = move_hwnd_;
    const auto placement = [this, trigger](UINT) -> InlinePopupPlacement {
        RECT field{};
        if (!::GetWindowRect(trigger, &field)) return {};
        ::MapWindowPoints(nullptr, modal_hwnd_, reinterpret_cast<POINT*>(&field), 2);
        return {{static_cast<float>(field.left), static_cast<float>(field.top), static_cast<float>(field.right),
                 static_cast<float>(field.bottom)},
                static_cast<float>(dpi_) / 96.0f};
    };
    const PlainSelectPopupStyle style{body_font_face_,
        theme_.is_light ? RGB(255, 255, 255) : to_colorref(theme_.bg_700),
        theme_.is_light ? RGB(26, 32, 44) : blend_rgb(to_colorref(theme_.bg_700), RGB(255, 255, 255), 0.92f),
        theme_.is_light, 14.0f, 12};
    std::optional<MSG> owner_input;
    const std::string id = entry->id;
    const std::optional<JsonValue> chosen = show_plain_select_popup(modal_hwnd_, hinstance_, options,
        tr("filterLibrary.manage.moveTo", "Move to..."), std::string(), placement, style, [](HWND, const JsonValue*) {},
        owner_input, [this](HWND target) { return backdrop_.owns_window(target); });
    if (!chosen || !chosen->is_string() || !layout_) return;
    manage_entry_id_ = id;
    if (chosen->as_string().empty()) open_manage_panel(ManagePanel::MoveToNewNode);
    else ask_or_save(FilterManageAction::Move, id, chosen->as_string());
}

void FilterLibraryDialog::draw_card_item(const DRAWITEMSTRUCT& item) {
    if (item.itemID == static_cast<UINT>(-1) || item.itemData >= cards_.size()) return;
    const FilterCatalogEntry& entry = *cards_[item.itemData];
    const FilterCard card = filter_card(entry);
    const HDC hdc = item.hDC;
    const COLORREF bg = to_colorref(theme_.chain_editor_bg);
    const bool selected = (item.itemState & ODS_SELECTED) != 0;
    const COLORREF row_bg = selected ? to_colorref(theme_.bg_600) : bg;
    fill_rect_solid(hdc, item.rcItem, row_bg);
    fill_rect_solid(hdc, {item.rcItem.left, item.rcItem.bottom - 1, item.rcItem.right, item.rcItem.bottom},
        to_colorref(theme_.bg_700));
    const COLORREF fg = card.greyed ? blend_rgb(row_bg, to_colorref(theme_.fg_000), kGreyedOpacity)
                                    : to_colorref(theme_.fg_000);
    const COLORREF fg_muted = card.greyed ? blend_rgb(row_bg, to_colorref(theme_.fg_300), kGreyedOpacity)
                                          : to_colorref(theme_.fg_300);
    const RECT button = card_button_rect(item.rcItem);
    const RECT content = card_content_rect(item.rcItem);
    const int pad = dp(12, dpi_);
    const int half = (item.rcItem.top + item.rcItem.bottom) / 2;
    ::SetBkMode(hdc, TRANSPARENT);
    HGDIOBJ old = ::SelectObject(hdc, bold_font_);
    ::SetTextColor(hdc, fg);
    draw_text(hdc, entry.name, {content.left, content.top, button.left - pad, half},
        DT_LEFT | DT_BOTTOM | DT_SINGLELINE | DT_END_ELLIPSIS);
    ::SelectObject(hdc, small_font_);
    ::SetTextColor(hdc, fg_muted);
    const std::string line = card.shows_versions
        ? tr_format("filterLibrary.card.versions", "{{installed}} installed, {{latest}} available",
              {{"installed", entry.installed_version}, {"latest", entry.latest_version}})
        : entry.description;
    draw_text(hdc, line, {content.left, half + dp(2, dpi_), button.left - pad, content.bottom},
        DT_LEFT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS);

    if (card.action == FilterCardAction::Install || card.action == FilterCardAction::Update) {
        const FilterControlPaint paint = filter_control_paint(theme_, FilterControlKind::Primary,
            {.disabled = snapshot_.in_progress});
        draw_round_box(hdc, button, dp(6, dpi_), to_colorref(paint.fill));
        ::SelectObject(hdc, bold_font_);
        ::SetTextColor(hdc, to_colorref(paint.ink));
        draw_text(hdc, tr(card.state), button, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    } else {
        // Installed: a mark; cannot run: the mark and the reason under it.
        RECT mark{button.left - dp(60, dpi_), item.rcItem.top, button.right, card.reason.key.empty() ? item.rcItem.bottom : half};
        ::SetTextColor(hdc, fg_muted);
        draw_text(hdc, tr(card.state), mark,
            DT_RIGHT | (card.reason.key.empty() ? DT_VCENTER : DT_BOTTOM) | DT_SINGLELINE | DT_END_ELLIPSIS);
        if (!card.reason.key.empty()) {
            RECT reason{item.rcItem.left + item.rcItem.right / 2, half + dp(2, dpi_), button.right, item.rcItem.bottom};
            draw_text(hdc, tr_format(card.reason.key, card.reason.english, {{"reason", entry.reason}}), reason,
                DT_RIGHT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS);
        }
    }
    ::SelectObject(hdc, old);
    if ((item.itemState & ODS_FOCUS) != 0) ::DrawFocusRect(hdc, &item.rcItem);
}

void FilterLibraryDialog::paint_modal(HDC hdc) {
    RECT client{};
    ::GetClientRect(modal_hwnd_, &client);
    ModalPaintBuffer buffer(hdc, RECT{0, 0, client.right, client.bottom});
    const HDC dc = buffer.dc();
    if (!dc) return;
    const COLORREF bg = to_colorref(theme_.chain_editor_bg);
    const COLORREF fg = to_colorref(theme_.fg_000);
    const COLORREF fg_muted = to_colorref(theme_.fg_300);
    const int pad = dp(kModalBodyPadXCss, dpi_);
    const int line = dp(kLineHeightCss, dpi_);
    fill_rect_solid(dc, buffer.dirty(), bg);
    ::SetBkMode(dc, TRANSPARENT);

    // Header: title and close X (DependencyDialog::paint_modal).
    HGDIOBJ old_font = ::SelectObject(dc, title_font_);
    ::SetTextColor(dc, fg);
    draw_text(dc, tr("filterLibrary.title", "Filter Library"),
        {pad, header_rect_.top, close_x_rect_.left - dp(12, dpi_), header_rect_.bottom},
        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    const bool close_disabled = close_blocked();
    if (hover_close_x_ && !close_disabled) draw_round_box(dc, close_x_rect_, dp(6, dpi_), to_colorref(theme_.bg_700));
    const COLORREF x_col = close_disabled ? blend_rgb(bg, fg, 0.4f) : (hover_close_x_ ? fg : fg_muted);
    const int xcx = (close_x_rect_.left + close_x_rect_.right) / 2;
    const int xcy = (close_x_rect_.top + close_x_rect_.bottom) / 2;
    const int xr = dp(5, dpi_);
    HPEN xpen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi_)), x_col);
    HGDIOBJ old_pen = ::SelectObject(dc, xpen);
    ::MoveToEx(dc, xcx - xr, xcy - xr, nullptr);
    ::LineTo(dc, xcx + xr + 1, xcy + xr + 1);
    ::MoveToEx(dc, xcx + xr, xcy - xr, nullptr);
    ::LineTo(dc, xcx - xr - 1, xcy + xr + 1);
    ::SelectObject(dc, old_pen);
    ::DeleteObject(xpen);

    // The message band: an error's translated title and the backend's text, or a notice.
    if (!message_title_.empty()) {
        const COLORREF band = message_is_error_ ? to_colorref(theme_.node_invalid_bg) : to_colorref(theme_.bg_700);
        draw_round_box(dc, message_rect_, dp(6, dpi_), band);
        RECT text = message_rect_;
        ::InflateRect(&text, -dp(12, dpi_), -dp(4, dpi_));
        ::SelectObject(dc, bold_font_);
        ::SetTextColor(dc, message_is_error_ ? to_colorref(theme_.node_invalid_fg) : fg);
        draw_text(dc, message_title_, {text.left, text.top, text.right, message_detail_.empty() ? text.bottom : text.top + line},
            DT_LEFT | (message_detail_.empty() ? DT_VCENTER : DT_TOP) | DT_SINGLELINE | DT_END_ELLIPSIS);
        if (!message_detail_.empty()) {
            ::SelectObject(dc, small_font_);
            draw_text(dc, message_detail_, {text.left, text.top + line, text.right, text.bottom},
                DT_LEFT | DT_TOP | DT_SINGLELINE | DT_PATH_ELLIPSIS);
        }
    }

    if (page_ == Page::Library) {
        draw_field_frame(dc, search_rect_, ::GetFocus() == search_hwnd_);
        RECT r = details_rect_;
        if (!catalog_) {
            ::SelectObject(dc, body_font_);
            ::SetTextColor(dc, fg_muted);
            draw_text(dc, backend_ready_ ? tr("filterLibrary.details.loading", "The catalog is loading.")
                                         : tr("filterLibrary.backend.starting",
                                               "The backend is starting. The catalog loads when it is ready."),
                r, DT_LEFT | DT_TOP | DT_WORDBREAK);
        } else if (const FilterCatalogEntry* entry = selected_entry(); entry && remove_confirming_
                   && filter_remove_offer(*entry, layout_.get()).offered) {
            const FilterRemoveOffer offer = filter_remove_offer(*entry, layout_.get());
            ::SelectObject(dc, title_font_);
            ::SetTextColor(dc, fg);
            draw_text(dc, entry->name, {r.left, r.top, r.right, r.top + dp(kDetailsNameHeightCss, dpi_)},
                DT_LEFT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS);
            ::SelectObject(dc, body_font_);
            RECT text{r.left, remove_text_top_, r.right, r.bottom};
            draw_text(dc, tr_format("filterLibrary.remove.question",
                              "Remove {{packages}}? Its nodes' functions go, and a chain that uses them shows them as missing.",
                              {{"packages", filter_remove_confirmation_names(*entry, offer, remove_unused_dependencies_)}}),
                text, DT_LEFT | DT_TOP | DT_WORDBREAK);
        } else if (entry) {
            const FilterDetails d = filter_details(*entry, *catalog_, layout_.get(), favourites_);
            const int saved = ::SaveDC(dc);
            ::IntersectClipRect(dc, r.left, r.top, r.right, r.bottom);
            ::SelectObject(dc, title_font_);
            ::SetTextColor(dc, fg);
            draw_text(dc, d.name, {r.left, r.top, r.right, r.top + dp(kDetailsNameHeightCss, dpi_)},
                DT_LEFT | DT_TOP | DT_SINGLELINE | DT_END_ELLIPSIS);
            // Below the action button and the favourite toggle, and Remove when offered (layout_controls).
            const FilterRemoveOffer offer = filter_remove_offer(*entry, layout_.get());
            int y = r.top + dp(kDetailsNameHeightCss + kControlHeightCss + kGapCss, dpi_)
                + (offer.offered ? dp(kControlHeightCss + 8, dpi_) : 0);
            const auto field = [&](std::string label, std::string value) {
                ::SelectObject(dc, small_font_);
                ::SetTextColor(dc, fg_muted);
                draw_text(dc, label, {r.left, y, r.right, y + line}, DT_LEFT | DT_TOP | DT_SINGLELINE);
                y += line;
                ::SelectObject(dc, body_font_);
                ::SetTextColor(dc, fg);
                RECT value_rc{r.left, y, r.right, y + 3 * line};
                const std::wstring w = utf8_to_wide(value);
                ::DrawTextW(dc, w.c_str(), static_cast<int>(w.size()), &value_rc,
                    DT_LEFT | DT_TOP | DT_WORDBREAK | DT_NOPREFIX | DT_CALCRECT);
                value_rc.right = r.right;
                draw_text(dc, value, value_rc, DT_LEFT | DT_TOP | DT_WORDBREAK | DT_END_ELLIPSIS);
                y = value_rc.bottom + dp(8, dpi_);
            };
            field(tr("filterLibrary.details.version", "Version"), d.version);
            field(tr("filterLibrary.details.category", "Category"),
                d.category.empty() ? tr("filterLibrary.shelves.uncategorised", "Other") : d.category);
            field(tr("filterLibrary.details.needs", "Needs"),
                d.needs.empty() ? tr("filterLibrary.details.needsNothing", "Nothing else") : join(d.needs, ", "));
            field(tr("filterLibrary.details.goesTo", "Goes to"),
                !d.nodes.empty() ? join(d.nodes, ", ")
                : !d.suggested_node.empty()
                    ? tr_format("filterLibrary.details.goesToSuggested", "{{node}} (suggested; you choose after the download)",
                          {{"node", d.suggested_node}})
                    : tr("filterLibrary.details.goesToLater", "You choose the node after the download."));
            if (!d.card.reason.key.empty()) {
                field(tr("filterLibrary.card.cannotRun", "Cannot run"),
                    tr_format(d.card.reason.key, d.card.reason.english, {{"reason", entry->reason}}));
            }
            if (!offer.required_by.empty()) {
                // The backend refuses this removal (in_use): the packages that need it are named instead.
                field(tr("filterLibrary.remove.neededBy", "Cannot be removed"),
                    tr_format("filterLibrary.remove.neededByText", "{{packages}} need it. Remove those first.",
                        {{"packages", join(offer.required_by, ", ")}}));
            }
            ::RestoreDC(dc, saved);
        } else {
            ::SelectObject(dc, body_font_);
            ::SetTextColor(dc, fg_muted);
            draw_text(dc, tr("filterLibrary.details.none", "No filter matches."), r, DT_LEFT | DT_TOP | DT_WORDBREAK);
        }
    } else if (page_ == Page::Manage) {
        paint_manage(dc);
    } else if (page_ == Page::AddFile) {
        ::SelectObject(dc, body_font_);
        ::SetTextColor(dc, fg);
        draw_text(dc, tr("filterLibrary.addFile.explain",
                      "Add a VapourSynth plugin (.dll), a Python script (.py), an archive (.zip, .7z, .rar) or a folder "
                      "of your own as one package: choose it, or drop it on this window. It is checked and test-loaded "
                      "first; then you choose where its functions go, as for an install from the library."),
            add_file_text_rect_, DT_LEFT | DT_TOP | DT_WORDBREAK);
    } else if (stage_) {
        const FilterStageSummary summary = filter_stage_summary(*stage_);
        RECT r = placement_header_rect_;
        ::SelectObject(dc, bold_font_);
        ::SetTextColor(dc, fg);
        draw_text(dc, tr("filterLibrary.place.title", "Where should it go?"), {r.left, r.top, r.right, r.top + line},
            DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        ::SelectObject(dc, body_font_);
        draw_text(dc, tr_format("filterLibrary.place.summary", "{{packages}}: {{count}} functions found",
                          {{"packages", join(summary.packages, ", ")}, {"count", std::to_string(summary.functions)}}),
            {r.left, r.top + line, r.right, r.top + 2 * line}, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        int y = r.top + 2 * line;
        ::SelectObject(dc, small_font_);
        ::SetTextColor(dc, to_colorref(theme_.node_invalid_fg));
        for (const FilterStageNotice& notice : summary.notices) {
            const std::string text = notice.package + ": "
                + tr_format(notice.text.key, notice.text.english, {{"reason", notice.detail}, {"requirement", notice.detail}})
                + (notice.detail.empty() || notice.text.key == "filterLibrary.stage.missingRequirement" ? "" : " (" + notice.detail + ")");
            draw_text(dc, text, {r.left, y, r.right, y + line}, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
            y += line;
        }
    }

    if (!::IsRectEmpty(&progress_rect_)) {
        const FilterControlPaint track = filter_control_paint(theme_, FilterControlKind::Secondary, {});
        draw_round_box(dc, progress_rect_, dp(3, dpi_), to_colorref(track.fill));
        RECT done = progress_rect_;
        done.right = done.left + static_cast<LONG>(std::lround((progress_rect_.right - progress_rect_.left)
            * std::clamp(snapshot_.progress, 0.0, 1.0)));
        if (done.right > done.left) draw_round_box(dc, done, dp(3, dpi_), to_colorref(theme_.accent));
    }

    // Footer: the running job's message (DependencyDialog shows "pct% — status" there).
    if (snapshot_.in_progress) {
        const std::string status = snapshot_.status_message.empty() ? tr(job_text(snapshot_.kind)) : snapshot_.status_message;
        const int pct = static_cast<int>(std::lround(snapshot_.progress * 100.0));
        ::SelectObject(dc, small_font_);
        ::SetTextColor(dc, fg_muted);
        draw_text(dc, pct > 0 ? std::to_string(pct) + "% \xE2\x80\x94 " + status : status, status_rect_,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    } else if (!catalog_ && !backend_ready_) {
        ::SelectObject(dc, small_font_);
        ::SetTextColor(dc, fg_muted);
        draw_text(dc, tr("filterLibrary.backend.waiting", "Waiting for the backend..."), status_rect_,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    } else if (!catalog_ && kind_of_last(snapshot_) == FilterJobKind::Catalog && snapshot_.last && !snapshot_.last->ok) {
        ::SelectObject(dc, small_font_);
        ::SetTextColor(dc, fg_muted);
        draw_text(dc, tr("filterLibrary.details.noCatalog", "The catalog could not be loaded."), status_rect_,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }
    ::SelectObject(dc, old_font);
    buffer.present();
}

LRESULT CALLBACK FilterLibraryDialog::modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    FilterLibraryDialog* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<FilterLibraryDialog*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<FilterLibraryDialog*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) return self->modal_wnd_proc(hwnd, msg, wparam, lparam);
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT CALLBACK FilterLibraryDialog::rows_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    FilterLibraryDialog* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<FilterLibraryDialog*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<FilterLibraryDialog*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) return self->rows_wnd_proc(hwnd, msg, wparam, lparam);
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT CALLBACK FilterLibraryDialog::cards_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam,
    UINT_PTR, DWORD_PTR reference) {
    auto* self = reinterpret_cast<FilterLibraryDialog*>(reference);
    // The card whose drawn button holds the point, if any.
    const auto card_button_at = [hwnd, self](POINT point) -> const FilterCatalogEntry* {
        const LRESULT hit = ::SendMessageW(hwnd, LB_ITEMFROMPOINT, 0, MAKELPARAM(point.x, point.y));
        const int index = LOWORD(hit);
        RECT item{};
        if (HIWORD(hit) != 0 || ::SendMessageW(hwnd, LB_GETITEMRECT, static_cast<WPARAM>(index),
                                    reinterpret_cast<LPARAM>(&item)) == LB_ERR) {
            return nullptr;
        }
        const RECT button = self->card_button_rect(item);
        if (!::PtInRect(&button, point) || static_cast<size_t>(index) >= self->cards_.size()) return nullptr;
        return self->cards_[static_cast<size_t>(index)];
    };
    if (message == WM_LBUTTONUP) {
        const LRESULT result = ::DefSubclassProc(hwnd, message, wparam, lparam);
        if (const FilterCatalogEntry* entry = card_button_at({GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)})) {
            self->trigger_card_action(*entry);
        }
        return result;
    }
    if (message == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT) {
        POINT point{};
        if (::GetCursorPos(&point) && ::ScreenToClient(hwnd, &point)) {
            // The same test the card's drawing and trigger_card_action use: only Install and Update draw a button.
            if (const FilterCatalogEntry* entry = card_button_at(point)) {
                const FilterCardAction action = filter_card(*entry).action;
                if (action == FilterCardAction::Install || action == FilterCardAction::Update) {
                    ::SetCursor(::LoadCursorW(nullptr, self->snapshot_.in_progress ? IDC_NO : IDC_HAND));
                    return TRUE;
                }
            }
        }
        if (self->handle_list_set_cursor(hwnd)) return TRUE;
    }
    if (message == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, cards_proc, kCardsSubclass);
    return ::DefSubclassProc(hwnd, message, wparam, lparam);
}

LRESULT CALLBACK FilterLibraryDialog::list_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam,
    UINT_PTR, DWORD_PTR reference) {
    const auto* self = reinterpret_cast<const FilterLibraryDialog*>(reference);
    if (message == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT && self->handle_list_set_cursor(hwnd)) return TRUE;
    if (message == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, list_proc, kListSubclass);
    return ::DefSubclassProc(hwnd, message, wparam, lparam);
}

LRESULT CALLBACK FilterLibraryDialog::button_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam,
    UINT_PTR, DWORD_PTR reference) {
    // The drawn buttons' hover state (SettingsDialog's combo subclass tracks it the same way).
    auto* self = reinterpret_cast<FilterLibraryDialog*>(reference);
    switch (message) {
        case WM_MOUSEMOVE:
            if (self->hovered_button_ != hwnd) {
                const HWND previous = std::exchange(self->hovered_button_, hwnd);
                if (previous) ::InvalidateRect(previous, nullptr, FALSE);
                TRACKMOUSEEVENT tme{};
                tme.cbSize = sizeof(tme);
                tme.dwFlags = TME_LEAVE;
                tme.hwndTrack = hwnd;
                ::TrackMouseEvent(&tme);
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
            break;
        case WM_MOUSELEAVE:
            if (self->hovered_button_ == hwnd) {
                self->hovered_button_ = nullptr;
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
            break;
        case WM_SETCURSOR: {
            // A disabled button gets no WM_SETCURSOR (handle_set_cursor answers for it). The placement node
            // choice is a select, which keeps the arrow.
            const bool node_choice = std::any_of(self->row_controls_.begin(), self->row_controls_.end(),
                [hwnd](const PlacementControls& c) { return c.node == hwnd; });
            if (LOWORD(lparam) == HTCLIENT && !node_choice) {
                ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                return TRUE;
            }
            break;
        }
        case WM_LBUTTONDBLCLK:
            // A quick second click is a click (the default makes it BN_DOUBLECLICKED).
            return ::DefSubclassProc(hwnd, WM_LBUTTONDOWN, wparam, lparam);
        case WM_NCDESTROY:
            if (self->hovered_button_ == hwnd) self->hovered_button_ = nullptr;
            ::RemoveWindowSubclass(hwnd, button_proc, kButtonSubclass);
            break;
        default:
            break;
    }
    return ::DefSubclassProc(hwnd, message, wparam, lparam);
}

LRESULT FilterLibraryDialog::rows_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_SETCURSOR:
            if (handle_set_cursor(hwnd, lparam)) return TRUE;
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_ERASEBKGND: {
            RECT client{};
            ::GetClientRect(hwnd, &client);
            ::FillRect(reinterpret_cast<HDC>(wparam), &client, bg_brush_);
            return 1;
        }
        case WM_CTLCOLOREDIT:
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLORBTN:
        case WM_DRAWITEM:
            return modal_wnd_proc(modal_hwnd_, msg, wparam, lparam);
        case WM_PAINT: {
            // The edits are borderless: their frames are drawn here (SettingsDialog's fields).
            PAINTSTRUCT ps{};
            HDC hdc = ::BeginPaint(hwnd, &ps);
            const HWND focus = ::GetFocus();
            for (const PlacementControls& c : row_controls_) {
                for (HWND edit : {c.new_name, c.label}) {
                    if (!edit || !::IsWindowVisible(edit)) continue;
                    draw_field_frame(hdc, row_edit_frame(edit), focus == edit);
                }
            }
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_VSCROLL: {
            SCROLLINFO si{};
            si.cbSize = sizeof(si);
            si.fMask = SIF_ALL;
            if (!::GetScrollInfo(hwnd, SB_VERT, &si)) return 0;
            int y = si.nPos;
            const int step = dp(kRowHeightCss, dpi_);
            switch (LOWORD(wparam)) {
                case SB_TOP: y = si.nMin; break;
                case SB_BOTTOM: y = si.nMax; break;
                case SB_LINEUP: y -= step; break;
                case SB_LINEDOWN: y += step; break;
                case SB_PAGEUP: y -= static_cast<int>(si.nPage); break;
                case SB_PAGEDOWN: y += static_cast<int>(si.nPage); break;
                case SB_THUMBTRACK:
                case SB_THUMBPOSITION: y = si.nTrackPos; break;
                default: return 0;
            }
            rows_scroll_y_ = y;
            layout_placement_rows();
            return 0;
        }
        case WM_MOUSEWHEEL:
            rows_scroll_y_ -= GET_WHEEL_DELTA_WPARAM(wparam) * dp(kRowHeightCss, dpi_) / WHEEL_DELTA;
            layout_placement_rows();
            return 0;
        case WM_COMMAND: {
            if (suppress_control_events_ || !placement_) return 0;
            const int id = LOWORD(wparam) - kCtrlRowBase;
            const int code = HIWORD(wparam);
            if (id < 0) return 0;
            const size_t row = static_cast<size_t>(id / kRowStride);
            const int part = id % kRowStride;
            if (row >= placement_->rows.size() || row >= row_controls_.size()) return 0;
            if ((part == kRowNode && code == BN_SETFOCUS) || ((part == kRowNewName || part == kRowLabel) && code == EN_SETFOCUS)
                || (part == kRowHide && code == BN_SETFOCUS)) {
                // Tab reaches rows out of view: the focused row scrolls in.
                RECT client{};
                ::GetClientRect(hwnd, &client);
                const int row_h = dp(kRowHeightCss, dpi_);
                const int top = static_cast<int>(row) * row_h;
                if (top < rows_scroll_y_) rows_scroll_y_ = top;
                else if (top + row_h > rows_scroll_y_ + client.bottom) rows_scroll_y_ = top + row_h - client.bottom;
                else return 0;
                layout_placement_rows();
            } else if (part == kRowNode && code == BN_CLICKED) {
                open_node_choice(row);
            } else if ((part == kRowNewName || part == kRowLabel) && code == EN_CHANGE) {
                sync_row_from_controls(row);
            } else if (part == kRowHide && code == BN_CLICKED) {
                placement_->rows[row].hide = !placement_->rows[row].hide;
                ::InvalidateRect(row_controls_[row].hide, nullptr, FALSE);
                sync_row_from_controls(row);
            }
            if ((part == kRowNewName || part == kRowLabel) && (code == EN_SETFOCUS || code == EN_KILLFOCUS)) {
                ::InvalidateRect(hwnd, nullptr, TRUE);
            }
            return 0;
        }
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

LRESULT FilterLibraryDialog::modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_SETCURSOR:
            if (handle_set_cursor(hwnd, lparam)) return TRUE;
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_ERASEBKGND:
            return 1;
        case kWmFilterRefreshState:
            apply_job_state();
            return 0;
        case kWmFilterRefreshLocale:
            apply_control_texts();
            ::InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_DPICHANGED:
            // The renderer owner owns the CSS pixel scale and modal bounds (DependencyDialog).
            sync_owner_bounds();
            return 0;
        case WM_SIZE:
            layout_controls();
            ::InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_MEASUREITEM: {
            auto* measure = reinterpret_cast<MEASUREITEMSTRUCT*>(lparam);
            measure->itemHeight = static_cast<UINT>(measure->CtlID == kCtrlCards ? card_height_
                : measure->CtlID == kCtrlManageEntries ? entry_height_ : shelf_height_);
            return TRUE;
        }
        case WM_DRAWITEM: {
            const auto* item = reinterpret_cast<const DRAWITEMSTRUCT*>(lparam);
            if (item->CtlType == ODT_BUTTON) draw_button(*item);
            else if (item->CtlID == kCtrlCards) draw_card_item(*item);
            else if (item->CtlID == kCtrlShelves) draw_shelf_item(*item);
            else if (item->CtlID == kCtrlManageNodes) draw_manage_node(*item);
            else if (item->CtlID == kCtrlManageEntries) draw_manage_entry(*item);
            return TRUE;
        }
        case WM_CTLCOLOREDIT:
        case WM_CTLCOLORLISTBOX: {
            // SettingsDialog: a text field sits on the editor surface, in the field's ink.
            HDC hdc = reinterpret_cast<HDC>(wparam);
            const bool disabled = !::IsWindowEnabled(reinterpret_cast<HWND>(lparam));
            const FilterControlPaint field = filter_control_paint(theme_, FilterControlKind::Field, {.disabled = disabled});
            ::SetTextColor(hdc, to_colorref(field.ink));
            ::SetBkColor(hdc, to_colorref(field.fill));
            return reinterpret_cast<LRESULT>(bg_brush_);
        }
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLORBTN: {
            HDC hdc = reinterpret_cast<HDC>(wparam);
            const HWND control = reinterpret_cast<HWND>(lparam);
            const bool problem = std::any_of(row_controls_.begin(), row_controls_.end(),
                [control](const PlacementControls& c) { return c.problem == control; });
            ::SetTextColor(hdc, problem ? to_colorref(theme_.node_invalid_fg) : to_colorref(theme_.fg_000));
            ::SetBkColor(hdc, to_colorref(theme_.chain_editor_bg));
            return reinterpret_cast<LRESULT>(bg_brush_);
        }
        case WM_DROPFILES:
            handle_drop(reinterpret_cast<HDROP>(wparam));
            return 0;
        case WM_MOUSEMOVE: {
            const POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
            const bool hover = ::PtInRect(&close_x_rect_, point) != FALSE;
            if (hover != hover_close_x_) {
                hover_close_x_ = hover;
                TRACKMOUSEEVENT tme{};
                tme.cbSize = sizeof(tme);
                tme.dwFlags = TME_LEAVE;
                tme.hwndTrack = hwnd;
                ::TrackMouseEvent(&tme);
                ::InvalidateRect(hwnd, &close_x_rect_, FALSE);
            }
            return 0;
        }
        case WM_MOUSELEAVE:
            if (hover_close_x_) {
                hover_close_x_ = false;
                ::InvalidateRect(hwnd, &close_x_rect_, FALSE);
            }
            return 0;
        case WM_LBUTTONUP: {
            const POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
            if (::PtInRect(&close_x_rect_, point)) close_from_user();
            return 0;
        }
        case WM_COMMAND: {
            if (suppress_control_events_) return 0;
            const int id = LOWORD(wparam);
            const int code = HIWORD(wparam);
            if ((id == kCtrlSearch || id == kCtrlManageSearch || id == kCtrlPanelEdit)
                && (code == EN_SETFOCUS || code == EN_KILLFOCUS)) {
                ::InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            if (id == kCtrlManageSearch && code == EN_CHANGE) {
                refresh_manage();
                return 0;
            }
            if (id == kCtrlPanelEdit && code == EN_CHANGE) {
                ::InvalidateRect(hwnd, &panel_rect_, FALSE);
                return 0;
            }
            if (id == kCtrlManageNodes && code == LBN_SELCHANGE) {
                const LRESULT sel = ::SendMessageW(manage_nodes_hwnd_, LB_GETCURSEL, 0, 0);
                if (sel >= 0 && static_cast<size_t>(sel) < manage_nodes_.size()) {
                    manage_node_name_ = manage_nodes_[static_cast<size_t>(sel)].name;
                    manage_entry_id_.clear();
                    manage_panel_ = ManagePanel::None;
                    refresh_manage();
                    layout_controls();
                } else if (sel >= 0) {
                    refresh_manage();
                    open_manage_panel(ManagePanel::NewNode);
                }
                return 0;
            }
            if (id == kCtrlManageEntries && code == LBN_SELCHANGE) {
                const LRESULT sel = ::SendMessageW(manage_entries_hwnd_, LB_GETCURSEL, 0, 0);
                if (sel >= 0 && static_cast<size_t>(sel) < manage_entries_.size()) {
                    manage_entry_id_ = manage_entries_[static_cast<size_t>(sel)].id;
                    if (manage_panel_ != ManagePanel::None) open_manage_panel(ManagePanel::None);
                    refresh_manage(false);
                }
                return 0;
            }
            // The drawn buttons notify focus too (BS_NOTIFY): only a click acts.
            const bool list_or_field = id == kCtrlSearch || id == kCtrlShelves || id == kCtrlCards || id == IDOK
                || id == IDCANCEL || id == kCtrlManageSearch || id == kCtrlManageNodes || id == kCtrlManageEntries
                || id == kCtrlPanelEdit;
            if (!list_or_field && code != BN_CLICKED) return 0;
            switch (id) {
                case IDOK:
                    if (page_ == Page::Manage && manage_panel_ != ManagePanel::None) {
                        manage_panel_ok(false);
                    } else if (::GetFocus() == cards_hwnd_) {
                        if (const FilterCatalogEntry* entry = selected_entry()) trigger_card_action(*entry);
                    } else if (page_ == Page::Placement) {
                        commit_placement();
                    }
                    return 0;
                case IDCANCEL:
                    return 0;
                case kCtrlSearch:
                    if (code == EN_CHANGE) refresh_cards(true);
                    return 0;
                case kCtrlViewLibrary:
                case kCtrlViewAddFile:
                case kCtrlViewManage:
                    if (page_ != Page::Placement) {
                        show_page(id == kCtrlViewLibrary ? Page::Library : id == kCtrlViewAddFile ? Page::AddFile : Page::Manage);
                    }
                    return 0;
                case kCtrlMove:
                    open_move_choice();
                    return 0;
                case kCtrlRenameEntry:
                    if (const FilterManageEntry* entry = selected_manage_entry()) {
                        open_manage_panel(ManagePanel::RenameEntry, entry->label);
                    }
                    return 0;
                case kCtrlHide:
                    if (const FilterManageEntry* entry = selected_manage_entry()) {
                        const std::string target = entry->id;
                        if (entry->hidden) {
                            confirm_action_ = FilterManageAction::Hide;
                            confirm_target_ = target;
                            confirm_ = {};
                            manage_panel_ = ManagePanel::Confirm;
                            manage_panel_ok(false);
                        } else {
                            ask_or_save(FilterManageAction::Hide, target);
                        }
                    }
                    return 0;
                case kCtrlRemoveFilter:
                    if (const FilterManageEntry* entry = selected_manage_entry()) {
                        ask_or_save(FilterManageAction::RemoveFilter, entry->id);
                    }
                    return 0;
                case kCtrlRenameNode:
                    if (const FilterManageNode* node = selected_manage_node()) open_manage_panel(ManagePanel::RenameNode, node->name);
                    return 0;
                case kCtrlDeleteNode:
                    if (const FilterManageNode* node = selected_manage_node()) ask_or_save(FilterManageAction::DeleteNode, node->name);
                    return 0;
                case kCtrlPanelOk:
                    manage_panel_ok(false);
                    return 0;
                case kCtrlPanelAlt:
                    manage_panel_ok(true);
                    return 0;
                case kCtrlPanelCancel:
                    open_manage_panel(ManagePanel::None);
                    return 0;
                case kCtrlShelves:
                    if (code == LBN_SELCHANGE) {
                        const LRESULT sel = ::SendMessageW(shelves_hwnd_, LB_GETCURSEL, 0, 0);
                        if (sel == kShelfSeparator) {
                            // The separator is no shelf: coming from below the selection goes on to Recent,
                            // else to the first category.
                            shelf_index_ = shelf_index_ >= static_cast<size_t>(kShelfSeparator)
                                ? static_cast<size_t>(kShelfSeparator) - 1u
                                : std::min(static_cast<size_t>(kShelfSeparator), shelves_.size() - 1u);
                            refresh_shelves();
                        } else if (sel >= 0) {
                            shelf_index_ = static_cast<size_t>(sel > kShelfSeparator ? sel - 1 : sel);
                        }
                        refresh_cards(true);
                    }
                    return 0;
                case kCtrlCards:
                    if (code == LBN_SELCHANGE) {
                        select_card(static_cast<int>(::SendMessageW(cards_hwnd_, LB_GETCURSEL, 0, 0)), true);
                    } else if (code == LBN_DBLCLK) {
                        if (const FilterCatalogEntry* entry = selected_entry()) trigger_card_action(*entry);
                    }
                    return 0;
                case kCtrlAction:
                    if (const FilterCatalogEntry* entry = selected_entry()) trigger_card_action(*entry);
                    return 0;
                case kCtrlFavourite:
                    toggle_favourite();
                    ::InvalidateRect(favourite_hwnd_, nullptr, FALSE);
                    return 0;
                case kCtrlRemove:
                    begin_remove();
                    return 0;
                case kCtrlRemoveDeps:
                    remove_unused_dependencies_ = !remove_unused_dependencies_;
                    ::InvalidateRect(remove_deps_hwnd_, nullptr, FALSE);
                    ::InvalidateRect(hwnd, &details_rect_, FALSE);
                    return 0;
                case kCtrlRemoveConfirm:
                    confirm_remove();
                    return 0;
                case kCtrlRemoveCancel:
                    remove_confirming_ = false;
                    layout_controls();
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                    ::SetFocus(remove_hwnd_);
                    return 0;
                case kCtrlRetry:
                    if (std::optional<FilterJob> again = std::exchange(retry_job_, std::nullopt)) {
                        (void)start_job(std::move(*again));
                        return 0;
                    }
                    catalog_failed_ = false;
                    clear_message();
                    advance_loading();
                    return 0;
                case kCtrlWebsite:
                    open_website();
                    return 0;
                case kCtrlPick:
                    pick_files(false);
                    return 0;
                case kCtrlPickFolder:
                    pick_files(true);
                    return 0;
                case kCtrlPlaceCancel:
                    discard_placement();
                    return 0;
                case kCtrlPlaceInstall:
                    commit_placement();
                    return 0;
                case kCtrlJobCancel:
                    (void)callbacks_.request_job(make_filter_cancel_job());
                    return 0;
                case kCtrlClose:
                    close_from_user();
                    return 0;
                default:
                    return 0;
            }
        }
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = ::BeginPaint(hwnd, &ps);
            paint_modal(hdc);
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_CLOSE:
            close_from_user();
            return 0;
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

} // namespace cn::app
