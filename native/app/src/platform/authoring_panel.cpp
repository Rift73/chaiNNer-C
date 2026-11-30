#include "platform/authoring_panel.hpp"

#include "core/path_field_display.hpp"
#include "platform/open_dialog.hpp"

#include <commdlg.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iterator>

namespace cn::app {
namespace {

constexpr wchar_t kPaletteClassName[] = L"ChaiNNerCAuthoringPaletteWnd";
constexpr wchar_t kInspectorClassName[] = L"ChaiNNerCAuthoringInspectorWnd";

constexpr int kSliderRangeMax = 1000;

enum ControlId : int {
    // Palette controls
    kIdPalCategory = 5001,
    kIdPalSearch = 5002,
    kIdPalList = 5003,
    kIdPalAddBtn = 5004,
    kIdPalCloseBtn = 5005,

    // Inspector controls
    kIdInspAddBtn = 6001,
    kIdInspLockBtn = 6002,
    kIdInspDeleteBtn = 6003,
    kIdInspUndoBtn = 6004,
    kIdInspRedoBtn = 6005,
    kIdInspSaveBtn = 6006,
    kIdInspInputsList = 6007,
    kIdInspShowInactive = 6008,

    kIdInspNumEdit = 6010,
    kIdInspNumDecBtn = 6011,
    kIdInspNumIncBtn = 6012,
    kIdInspNumSlider = 6013,
    kIdInspTextSingle = 6014,
    kIdInspTextMulti = 6015,
    kIdInspDropdown = 6016,
    kIdInspPathEdit = 6017,
    kIdInspPathBrowseBtn = 6018,
    kIdInspColorSwatch = 6019,
    kIdInspColorMode = 6020,
    kIdInspColorHex = 6021,
    kIdInspColorPickBtn = 6022,

    kIdInspApplyBtn = 6030,
    kIdInspClearBtn = 6031,
    kIdInspResetBtn = 6032,
    kIdInspConnCombo = 6033,
    kIdInspConnApplyBtn = 6034,
    kIdInspConnDiscBtn = 6035,
};

struct ScopedBoolGuard {
    bool& flag;
    bool prev;
    explicit ScopedBoolGuard(bool& f) noexcept : flag(f), prev(f) { flag = true; }
    ~ScopedBoolGuard() { flag = prev; }
    ScopedBoolGuard(const ScopedBoolGuard&) = delete;
    ScopedBoolGuard& operator=(const ScopedBoolGuard&) = delete;
};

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
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::string get_window_utf8(HWND hwnd) {
    if (!hwnd) return {};
    const int len = ::GetWindowTextLengthW(hwnd);
    if (len <= 0) return {};
    std::wstring buf(static_cast<size_t>(len) + 1u, L'\0');
    const int copied = ::GetWindowTextW(hwnd, buf.data(), len + 1);
    if (copied <= 0) return {};
    buf.resize(static_cast<size_t>(copied));
    return wide_to_utf8(buf);
}

void set_window_utf8(HWND hwnd, std::string_view text) {
    if (!hwnd) return;
    const std::wstring w = utf8_to_wide(text);
    ::SetWindowTextW(hwnd, w.c_str());
}

UINT query_window_dpi(HWND hwnd) noexcept {
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    static const GetDpiForWindowFn fn = []() noexcept -> GetDpiForWindowFn {
        if (HMODULE user32 = ::GetModuleHandleW(L"user32.dll")) {
            return reinterpret_cast<GetDpiForWindowFn>(::GetProcAddress(user32, "GetDpiForWindow"));
        }
        return nullptr;
    }();
    if (fn && hwnd) {
        const UINT dpi = fn(hwnd);
        if (dpi >= 48u && dpi <= 480u) return dpi;
    }
    if (HDC hdc = ::GetDC(hwnd)) {
        const int log_px = ::GetDeviceCaps(hdc, LOGPIXELSX);
        ::ReleaseDC(hwnd, hdc);
        if (log_px >= 48 && log_px <= 480) return static_cast<UINT>(log_px);
    }
    return 96u;
}

int dpi_px(int px, UINT dpi) noexcept {
    return ::MulDiv(px, static_cast<int>(dpi), 96);
}

HFONT create_ui_font(UINT dpi) noexcept {
    const int height = -::MulDiv(9, static_cast<int>(dpi), 72);
    return ::CreateFontW(
        height, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI"
    );
}

void apply_font_to_children(HWND parent, HFONT font) noexcept {
    if (!parent || !font) return;
    ::EnumChildWindows(
        parent,
        [](HWND child, LPARAM lp) -> BOOL {
            ::SendMessageW(child, WM_SETFONT, static_cast<WPARAM>(lp), TRUE);
            return TRUE;
        },
        reinterpret_cast<LPARAM>(font)
    );
}

void show_ctrl(HWND hwnd, bool visible) noexcept {
    if (!hwnd) return;
    ::ShowWindow(hwnd, visible ? SW_SHOW : SW_HIDE);
}

void enable_ctrl(HWND hwnd, bool enabled) noexcept {
    if (!hwnd) return;
    ::EnableWindow(hwnd, enabled ? TRUE : FALSE);
}

std::string resolve_node_display_name(const NodeRecord& n, const SchemaCatalog& catalog) {
    if (!n.node_name.empty()) return n.node_name;
    if (const NodeSchema* s = catalog.find(n.schema_id); s && !s->name.empty()) {
        return s->name;
    }
    return SchemaCatalog::fallback_display_name(n.schema_id);
}

// Win32 trackbar units backed by the same scale as the inline card slider.
int value_to_slider_pos(const InputSchema& input, double value) noexcept {
    return static_cast<int>(std::lround(slider_fraction_for_value(input, value).value_or(0.0) * kSliderRangeMax));
}

double slider_pos_to_value(const InputSchema& input, int pos) noexcept {
    return slider_value_for_fraction(input, static_cast<double>(pos) / kSliderRangeMax)
        .value_or(input.min_value.value_or(0.0));
}

bool is_palette_descendant(HWND root, HWND candidate) noexcept {
    return root && candidate && (candidate == root || ::IsChild(root, candidate) != FALSE);
}

bool is_win32_edit_class(HWND hwnd) noexcept {
    if (!hwnd) return false;
    wchar_t cls[32]{};
    const int len = ::GetClassNameW(hwnd, cls, 32);
    if (len <= 0) return false;
    return ::CompareStringOrdinal(cls, len, L"Edit", 4, TRUE) == CSTR_EQUAL;
}

} // namespace

OpenDialogResult browse_node_input_path(
    HWND owner,
    const InputSchema& input,
    std::string_view current,
    std::string_view initial_directory,
    OpenDialogSessionState* open_dialog_session
) {
    const auto kind = classify_input_kind(input.kind);
    if (kind != InputEditorKind::File && kind != InputEditorKind::Directory) return {};

    OpenDialogRequest req;
    req.open_directory = kind == InputEditorKind::Directory;
    const std::string_view start = current.empty() ? initial_directory
        : req.open_directory ? current : parent_directory_path(current, 1);
    req.default_path = utf8_to_wide(start);
    if (!req.open_directory) {
        OpenDialogFilter files{utf8_to_wide(input.label), {}};
        files.extensions.reserve(input.filetypes.size());
        for (auto extension : input.filetypes) {
            // FileInput.tsx removes the first dot; the dialog adds the Windows "*." prefix.
            const auto dot = extension.find('.');
            if (dot != std::string::npos) extension.erase(dot, 1);
            files.extensions.push_back(utf8_to_wide(extension));
        }
        req.filters.push_back(std::move(files));
        req.filters.push_back({L"All Files", {L"*"}});
    }
    return show_open_dialog_native(owner, req, open_dialog_session);
}

// ===========================================================================
// CanvasAuthoringController
// ===========================================================================

bool CanvasAuthoringController::on_left_down(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    UiChromeState& chrome,
    std::vector<AuthoringAction>& out_actions,
    bool ctrl,
    bool shift
) {
    const GraphSceneGeometry& geom = resolve_geometry(store, catalog, chrome);
    const CanvasHitResult hit = hit_test_canvas(
        geom, store, viewport, mouse_x, mouse_y, viewport_h, chrome.selected_edge_ids()
    );

    // 1. Exposed socket. The host and shared hit test have already reserved inline controls.
    if (hit.kind == CanvasHitResult::Kind::Port) {
        if (!store.envelope().can_edit_and_save() || store.nodes()[hit.port.node_index].is_locked) {
            cancel_drag(chrome);
            AuthoringAction notice;
            notice.kind = AuthoringAction::Kind::StatusNotice;
            notice.message = store.envelope().can_edit_and_save() ? "The node is locked."
                : !store.envelope().read_only_reason.empty()
                ? store.envelope().read_only_reason
                : "This chain is view-only and cannot be edited.";
            notice.is_error = true;
            out_actions.push_back(std::move(notice));
            return true;
        }
        dragging_connection_ = true;
        drag_anchor_ = PortRef{hit.port.node_id, hit.port.port_id, hit.port.direction};
        connection_document_ = store.document_id();
        connection_start_ = connection_pointer_ = {mouse_x, mouse_y};
        connection_pointer_in_canvas_ = true;
        connection_moved_ = false;
        connection_projection_dirty_ = true;

        chrome.hovered_edge_id.clear();
        chrome.connection_draft = {};
        chrome.connection_draft.active = true;
        chrome.connection_draft.anchor = drag_anchor_;
        refresh_connection_draft(store, catalog, viewport, viewport_h, chrome);
        return true;
    }

    click_anchor_.reset();

    const bool marquee_gesture = shift && !ctrl;

    // The host owns node selection and clears selected wires when it commits that selection.
    if (hit.kind == CanvasHitResult::Kind::Node) return false;

    // 3. Edge hit on canvas:
    //    - Ctrl+click (stock Windows multiSelectionKeyCode=['Control']) toggles the clicked
    //      edge in the edge selection while keeping selected nodes intact.
    //    - Plain click clears any selected nodes and makes the clicked edge the sole selected edge.
    //    When starting an ordinary Shift marquee, fall through instead of blocking marquee.
    if (hit.kind == CanvasHitResult::Kind::Edge && !marquee_gesture) {
        if (ctrl) {
            const auto cur_edges = chrome.selected_edge_ids();
            std::vector<std::string> next_edges;
            next_edges.reserve(cur_edges.size() + 1u);
            bool removed = false;
            for (const auto& id : cur_edges) {
                if (id == hit.edge.edge_id) {
                    removed = true;
                } else {
                    next_edges.push_back(id);
                }
            }
            if (!removed) {
                next_edges.push_back(hit.edge.edge_id);
            }
            AuthoringAction sel_edges;
            sel_edges.kind = AuthoringAction::Kind::SelectEdges;
            sel_edges.edge_ids = std::move(next_edges);
            out_actions.push_back(std::move(sel_edges));
            return true;
        }
        if (store.has_selection()) {
            AuthoringAction clear_nodes;
            clear_nodes.kind = AuthoringAction::Kind::SelectNodes;
            out_actions.push_back(std::move(clear_nodes));
        }
        AuthoringAction sel_edge;
        sel_edge.kind = AuthoringAction::Kind::SelectEdge;
        sel_edge.edge_id = hit.edge.edge_id;
        out_actions.push_back(std::move(sel_edge));
        return true;
    }

    // The host distinguishes a pane click from a pan when the mouse is released.
    return false;
}

std::vector<size_t> CanvasAuthoringController::query_marquee_node_indices(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float sx0,
    float sy0,
    float sx1,
    float sy1
) {
    const double wx_a = viewport.screen_to_world_x(static_cast<double>(sx0));
    const double wx_b = viewport.screen_to_world_x(static_cast<double>(sx1));
    const double wy_a = viewport.screen_to_world_y(static_cast<double>(sy0));
    const double wy_b = viewport.screen_to_world_y(static_cast<double>(sy1));

    const double min_x = std::min(wx_a, wx_b);
    const double max_x = std::max(wx_a, wx_b);
    const double min_y = std::min(wy_a, wy_b);
    const double max_y = std::max(wy_a, wy_b);

    std::vector<size_t> out;
    const size_t node_count = store.nodes().size();
    const auto& geom_nodes = geometry.nodes();
    if (geom_nodes.empty() || node_count == 0u
        || max_x < geometry.bounds_min_x() || min_x > geometry.bounds_max_x()
        || max_y < geometry.bounds_min_y() || min_y > geometry.bounds_max_y()) {
        return out;
    }

    for (const NodeGeometryEntry& entry : geom_nodes) {
        if (entry.box.node_index >= node_count) continue;
        const NodeWorldBox& b = entry.box;
        if (b.x >= min_x && (b.x + b.width) <= max_x
            && b.y >= min_y && (b.y + b.height) <= max_y) {
            out.push_back(b.node_index);
        }
    }
    return out;
}

std::vector<std::string> CanvasAuthoringController::collect_incident_edge_ids(
    const GraphStore& store,
    std::span<const size_t> node_indices
) {
    std::vector<std::string> out;
    const auto& store_edges = store.edges();
    if (node_indices.empty() || store_edges.empty()) {
        return out;
    }

    const GraphTopologyIndex& topo = store.topology_index();
    const size_t out_limit = topo.out_offset.size();
    const size_t in_limit = topo.in_offset.size();

    std::vector<uint32_t> edge_indices;
    for (const size_t node_idx : node_indices) {
        if (node_idx + 1u < out_limit) {
            const uint32_t begin = topo.out_offset[node_idx];
            const uint32_t end = topo.out_offset[node_idx + 1u];
            for (uint32_t k = begin; k < end; ++k) {
                edge_indices.push_back(topo.out_edges[k]);
            }
        }
        if (node_idx + 1u < in_limit) {
            const uint32_t begin = topo.in_offset[node_idx];
            const uint32_t end = topo.in_offset[node_idx + 1u];
            for (uint32_t k = begin; k < end; ++k) {
                edge_indices.push_back(topo.in_edges[k]);
            }
        }
    }
    if (edge_indices.empty()) {
        return out;
    }

    if (edge_indices.size() > 1u) {
        std::sort(edge_indices.begin(), edge_indices.end());
        edge_indices.erase(std::unique(edge_indices.begin(), edge_indices.end()), edge_indices.end());
    }
    out.reserve(edge_indices.size());
    for (const uint32_t eidx : edge_indices) {
        if (eidx < store_edges.size()) {
            out.push_back(store_edges[eidx].id);
        }
    }
    return out;
}

std::vector<std::string> CanvasAuthoringController::query_marquee_selection(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float sx0,
    float sy0,
    float sx1,
    float sy1,
    int display_grid
) {
    const GraphSceneGeometry& geom = resolve_geometry(store, catalog, display_grid);

    const std::vector<size_t> indices = query_marquee_node_indices(
        geom, store, viewport, sx0, sy0, sx1, sy1
    );
    std::vector<std::string> out;
    out.reserve(indices.size());
    const auto& store_nodes = store.nodes();
    for (const size_t idx : indices) {
        out.push_back(store_nodes[idx].id);
    }
    return out;
}

bool CanvasAuthoringController::on_mouse_move(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    UiChromeState& chrome,
    bool allow_socket_hit
) {
    if (dragging_connection_) {
        connection_pointer_ = {mouse_x, mouse_y};
        connection_pointer_in_canvas_ = allow_socket_hit;
        connection_projection_dirty_ = true;
        const float dx = mouse_x - connection_start_.first;
        const float dy = mouse_y - connection_start_.second;
        connection_moved_ |= dx * dx + dy * dy >= chrome.dpi_scale * chrome.dpi_scale;
        refresh_connection_draft(store, catalog, viewport, viewport_h, chrome);
        return true;
    }

    // Idle hover feedback for ports and edges via single-pass shared-geometry hit test.
    const GraphSceneGeometry& geom = resolve_geometry(store, catalog, chrome);
    const CanvasHitResult hit = hit_test_canvas(geom, store, viewport, chrome, mouse_x, mouse_y, viewport_h);
    chrome.hovered_edge_unlink = hit.kind == CanvasHitResult::Kind::Edge && hit.edge.unlink_button;
    if (hit.kind == CanvasHitResult::Kind::Port) {
        chrome.hovered_port = PortRef{hit.port.node_id, hit.port.port_id, hit.port.direction};
        chrome.hovered_edge_id.clear();
        return false;
    }

    chrome.hovered_port.reset();
    if (hit.kind == CanvasHitResult::Kind::Edge) {
        chrome.hovered_edge_id = hit.edge.edge_id;
    } else {
        chrome.hovered_edge_id.clear();
    }
    return false;
}

void CanvasAuthoringController::refresh_connection_draft(
    const GraphStore& store, const SchemaCatalog& catalog, const Viewport& viewport,
    float viewport_h, UiChromeState& chrome
) {
    if (!dragging_connection_) return;
    auto& draft = chrome.connection_draft;
    const std::array revisions{store.instance_id(), store.document_id(), store.content_revision(),
        store.topology_revision(), catalog.generation(), store.runtime_output_revision()};
    const bool refresh_candidates = !draft.compatible_ports || connection_candidate_revision_ != revisions;
    if (refresh_candidates) {
        draft.compatible_ports = std::make_shared<const ConnectionCandidatePorts>(
            find_connection_candidate_ports(store, catalog, drag_anchor_));
        connection_candidate_revision_ = revisions;
    }
    if (!refresh_candidates && !connection_projection_dirty_ && connection_projection_viewport_ == viewport
        && connection_projection_geometry_ == store.geometry_revision()
        && connection_projection_selection_ == store.selection_revision()
        && connection_projection_height_ == viewport_h
        && connection_projection_grid_ == chrome.display_grid_spacing()) return;
    connection_projection_dirty_ = false;
    connection_projection_viewport_ = viewport;
    connection_projection_geometry_ = store.geometry_revision();
    connection_projection_selection_ = store.selection_revision();
    connection_projection_height_ = viewport_h;
    connection_projection_grid_ = chrome.display_grid_spacing();
    draft.cursor_x = connection_pointer_.first;
    draft.cursor_y = connection_pointer_.second;
    chrome.hovered_port.reset();
    incompatible_socket_center_.reset();
    if (!connection_pointer_in_canvas_) return;

    const GraphSceneGeometry& geom = resolve_geometry(store, catalog, chrome);
    auto hit = hit_test_port(geom, store, viewport, draft.cursor_x, draft.cursor_y, viewport_h,
        PortHitUse::ConnectionDrop);
    const bool direct = hit.has_value();
    if (!direct && connection_moved_) {
        hit = find_nearby_connection_port(geom, store, viewport, draft.cursor_x, draft.cursor_y,
            viewport_h, drag_anchor_, draft.compatible_ports.get());
    }
    if (!hit) return;
    if (direct) {
        chrome.hovered_port = PortRef{hit->node_id, hit->port_id, hit->direction};
        if (*chrome.hovered_port == drag_anchor_) return;
    }
    const float center_x = static_cast<float>(viewport.world_to_screen_x(hit->world_x));
    const float center_y = static_cast<float>(viewport.world_to_screen_y(hit->world_y));
    if (hit->direction != drag_anchor_.direction && std::ranges::binary_search(
        *draft.compatible_ports, std::pair{hit->node_index, hit->port_id})) {
        // React Flow's direct hit uses the pointer for each zero-valued world coordinate.
        if (!direct || hit->world_x != 0.0) draft.cursor_x = center_x;
        if (!direct || hit->world_y != 0.0) draft.cursor_y = center_y;
    } else if (direct) {
        incompatible_socket_center_.emplace(center_x, center_y);
    }
}

bool CanvasAuthoringController::on_left_up(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    UiChromeState& chrome,
    std::vector<AuthoringAction>& out_actions
) {
    if (!dragging_connection_) {
        return false;
    }

    const GraphSceneGeometry& geom = resolve_geometry(store, catalog, chrome);

    auto anchor = drag_anchor_;
    const bool moved = connection_moved_ || std::hypot(
        mouse_x - connection_start_.first, mouse_y - connection_start_.second) >= chrome.dpi_scale;
    auto target_hit = hit_test_port(geom, store, viewport, mouse_x, mouse_y, viewport_h,
        PortHitUse::ConnectionDrop);
    const bool direct = target_hit.has_value();
    if (!direct && moved) {
        target_hit = find_nearby_connection_port(geom, store, viewport, mouse_x, mouse_y, viewport_h,
            anchor, chrome.connection_draft.compatible_ports.get());
    }
    const auto first_click = std::move(click_anchor_);
    cancel_drag(chrome);
    if (target_hit.has_value()) {
        const PortRef dropped{target_hit->node_id, target_hit->port_id, target_hit->direction};
        if (direct) chrome.hovered_port = dropped;
        if (!moved && dropped == anchor) {
            if (!first_click) {
                click_anchor_ = anchor;
                connection_document_ = store.document_id();
                return true;
            }
            anchor = *first_click;
        }
        if (dropped == anchor) return true;
        const auto ordered = normalize_connection_endpoints(anchor, dropped);
        // Collapsed handles are visible to the radius lookup but cannot accept connections.
        if (ordered && !store.nodes()[target_hit->node_index].is_collapsed) {
            const PortRef src{ordered->source_node_id, ordered->source_output_id, PortDirection::Output};
            const PortRef dst{ordered->target_node_id, ordered->target_input_id, PortDirection::Input};
            const ConnectionCheckResult check = can_connect(store, catalog, src, dst);
            if (check.valid) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::ApplyEdit;
                act.edit = AuthoringEdit::make_connect_ports(src, dst);
                act.edit.replace_identical_connection = true;
                out_actions.push_back(std::move(act));
                return true;
            }
        }
        if (direct) return true;
    }

    // Open only on pane background. Existing input wires remain until an actual replacement is committed.
    if (moved && hit_test_canvas(geom, store, viewport, mouse_x, mouse_y, viewport_h,
            chrome.selected_edge_ids()).kind == CanvasHitResult::Kind::None) {
        // The stock release also clicks the pane and clears the previous graph selection.
        chrome.clear_edge_selection();
        if (store.has_selection()) {
            AuthoringAction clear_nodes;
            clear_nodes.kind = AuthoringAction::Kind::SelectNodes;
            out_actions.push_back(std::move(clear_nodes));
        }
        AuthoringAction act;
        act.kind = AuthoringAction::Kind::OpenPalette;
        act.has_world_pos = true;
        act.world_x = viewport.screen_to_world_x(mouse_x);
        act.world_y = viewport.screen_to_world_y(mouse_y);
        act.palette_anchor = anchor;
        out_actions.push_back(std::move(act));
    }
    return true;
}

bool CanvasAuthoringController::on_key_down(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    uint32_t vk,
    bool ctrl,
    bool shift,
    float client_w,
    float client_h,
    UiChromeState& chrome,
    std::vector<AuthoringAction>& out_actions
) {
    (void)catalog;
    (void)viewport;
    (void)client_w;
    (void)client_h;

    // React Flow keeps a held connection until pointer release.
    if (!ctrl && vk == VK_ESCAPE) {
        if (dragging_connection_) return true;
        if (click_anchor_) {
            cancel_drag(chrome);
            return true;
        }
        return false;
    }

    if (ctrl || shift) {
        return false;
    }

    // Stock ReactFlow deleteKeyCode on Windows: Delete or Backspace removes selected edge or nodes.
    if (vk == VK_DELETE || vk == VK_BACK) {
        if (!store.envelope().can_edit_and_save()) {
            AuthoringAction notice;
            notice.kind = AuthoringAction::Kind::StatusNotice;
            notice.message = !store.envelope().read_only_reason.empty()
                ? store.envelope().read_only_reason
                : "This chain is view-only and cannot be edited.";
            notice.is_error = true;
            out_actions.push_back(std::move(notice));
            return true;
        }
        if (auto edit = AuthoringEdit::make_delete_selection(store, chrome.selected_edge_ids())) {
            AuthoringAction del;
            del.kind = AuthoringAction::Kind::ApplyEdit;
            del.edit = std::move(*edit);
            out_actions.push_back(std::move(del));
            return true;
        }
        return false;
    }

    return false;
}

void CanvasAuthoringController::cancel_drag(UiChromeState& chrome) noexcept {
    if (dragging_connection_) chrome.hovered_port.reset();
    dragging_connection_ = false;
    incompatible_socket_center_.reset();
    click_anchor_.reset();
    drag_anchor_ = {};
    connection_document_ = 0;
    chrome.connection_draft = {};
}

void CanvasAuthoringController::reconcile_chrome(const GraphStore& store, UiChromeState& chrome) {
    auto edge_exists = [&](std::string_view id) noexcept {
        for (const auto& e : store.edges()) {
            if (e.id == id) return true;
        }
        return false;
    };
    const uint64_t topology = store.topology_revision();
    if (std::exchange(reconciled_edge_topology_, topology) != topology) {
        const auto selected = chrome.selected_edge_ids();
        if (selected.size() == 1u) {
            if (!edge_exists(selected.front())) chrome.clear_edge_selection();
        } else if (!selected.empty()) {
            const auto selected_in_store = [&](const EdgeRecord& edge) { return chrome.is_edge_selected(edge.id); };
            const size_t remaining = static_cast<size_t>(std::ranges::count_if(store.edges(), selected_in_store));
            if (remaining == 0u) {
                chrome.clear_edge_selection();
            } else if (remaining != selected.size()) {
                std::vector<std::string> edges;
                edges.reserve(remaining);
                for (const auto& edge : store.edges()) {
                    if (selected_in_store(edge)) edges.push_back(edge.id);
                }
                chrome.set_selected_edges(std::move(edges));
            }
        }
    }
    if (!chrome.hovered_edge_id.empty() && !edge_exists(chrome.hovered_edge_id)) {
        chrome.hovered_edge_id.clear();
        chrome.hovered_edge_unlink = false;
    }
    if (!chrome.hovered_breakpoint_node_id.empty() && !store.find_node(chrome.hovered_breakpoint_node_id)) {
        chrome.hovered_breakpoint_node_id.clear();
    }
    if (!chrome.colliding_edge_id.empty() && !edge_exists(chrome.colliding_edge_id)) {
        chrome.colliding_edge_id.clear();
        chrome.colliding_node_id.clear();
    }
    if (!chrome.colliding_node_id.empty() && !store.find_node(chrome.colliding_node_id)) {
        chrome.colliding_edge_id.clear();
        chrome.colliding_node_id.clear();
    }
    if (chrome.hovered_port.has_value() && !store.find_node(chrome.hovered_port->node_id)) {
        chrome.hovered_port.reset();
    }
    const PortRef* anchor = dragging_connection_ ? &drag_anchor_ : click_anchor_ ? &*click_anchor_ : nullptr;
    if (!anchor) return;
    const auto* node = store.find_node(anchor->node_id);
    if (connection_document_ != store.document_id() || !node || node->is_locked || node->is_collapsed
        || !store.envelope().can_edit_and_save()) cancel_drag(chrome);
}

// ===========================================================================
// AuthoringPanel (Native Win32 Unicode Modeless Palette + Typed Inspector)
// ===========================================================================

AuthoringPanel::~AuthoringPanel() {
    destroy();
}

bool AuthoringPanel::create(HINSTANCE hinstance, HWND owner_hwnd, UINT notify_message) {
    destroy();
    hinstance_ = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    owner_hwnd_ = owner_hwnd;
    notify_message_ = notify_message;

    for (COLORREF& c : custom_colors_) {
        c = RGB(128, 128, 128);
    }

    WNDCLASSEXW existing{};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kPaletteClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &AuthoringPanel::palette_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        wc.lpszClassName = kPaletteClassName;
        if (!::RegisterClassExW(&wc)) {
            return false;
        }
    }

    existing = {};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kInspectorClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &AuthoringPanel::inspector_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        wc.lpszClassName = kInspectorClassName;
        if (!::RegisterClassExW(&wc)) {
            return false;
        }
    }

    const UINT owner_dpi = query_window_dpi(owner_hwnd_);
    palette_dpi_ = owner_dpi;
    inspector_dpi_ = owner_dpi;

    palette_hwnd_ = ::CreateWindowExW(
        WS_EX_TOOLWINDOW,
        kPaletteClassName,
        L"Add Node",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT,
        dpi_px(380, palette_dpi_), dpi_px(480, palette_dpi_),
        owner_hwnd_,
        nullptr,
        hinstance_,
        this
    );
    if (!palette_hwnd_) {
        destroy();
        return false;
    }

    inspector_hwnd_ = ::CreateWindowExW(
        WS_EX_TOOLWINDOW,
        kInspectorClassName,
        L"Node Inspector",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_CLIPCHILDREN,
        CW_USEDEFAULT, CW_USEDEFAULT,
        dpi_px(430, inspector_dpi_), dpi_px(600, inspector_dpi_),
        owner_hwnd_,
        nullptr,
        hinstance_,
        this
    );
    if (!inspector_hwnd_) {
        destroy();
        return false;
    }

    create_palette_controls();
    create_inspector_controls();
    update_palette_font_and_layout();
    update_inspector_font_and_layout();
    return true;
}

void AuthoringPanel::destroy() {
    if (palette_hwnd_) {
        ::DestroyWindow(palette_hwnd_);
        palette_hwnd_ = nullptr;
    }
    if (inspector_hwnd_) {
        ::DestroyWindow(inspector_hwnd_);
        inspector_hwnd_ = nullptr;
    }
    if (palette_font_) {
        ::DeleteObject(palette_font_);
        palette_font_ = nullptr;
    }
    if (inspector_font_) {
        ::DeleteObject(inspector_font_);
        inspector_font_ = nullptr;
    }
    if (color_swatch_brush_) {
        ::DeleteObject(color_swatch_brush_);
        color_swatch_brush_ = nullptr;
    }
    palette_positioned_ = false;
    inspector_positioned_ = false;
    insp_show_inactive_chk_ = nullptr;
    unbind_catalog();
    inspector_synced_once_ = false;
    force_inspector_resync_ = false;
    force_inspector_inputs_resync_ = false;
    sources_synced_once_ = false;
    selected_node_id_.clear();
    selected_node_title_.clear();
    selected_node_schema_id_.clear();
    selected_input_id_ = -1;
    editor_bound_node_id_.clear();
    editor_bound_input_id_ = -1;
    sources_synced_node_id_.clear();
    sources_synced_input_id_ = -1;
    projected_rows_.clear();
    selected_input_.reset();
    last_total_input_count_ = 0;
    last_active_input_count_ = 0;
    last_inactive_unconnected_count_ = 0;
    last_hidden_input_count_ = 0;
    show_inactive_inputs_ = false;
    dropdown_combo_items_.clear();
    dropdown_last_valid_combo_idx_ = -1;
    dropdown_nav_dir_ = 0;
    connectable_sources_.clear();
    open_dialog_session_ = nullptr;
    lookup_input_directory_ = {};
    remember_input_directory_ = {};
    pending_actions_.clear();
}

void AuthoringPanel::position_window_near_owner(HWND hwnd, bool right_side) {
    if (!hwnd || !owner_hwnd_) return;
    RECT owner_rc{};
    RECT win_rc{};
    if (!::GetWindowRect(owner_hwnd_, &owner_rc) || !::GetWindowRect(hwnd, &win_rc)) {
        return;
    }
    const int w = win_rc.right - win_rc.left;
    const int h = win_rc.bottom - win_rc.top;
    const UINT dpi = query_window_dpi(hwnd);
    const int margin = dpi_px(20, dpi);

    int x = right_side ? (owner_rc.right - w - margin) : (owner_rc.left + margin);
    int y = owner_rc.top + dpi_px(72, dpi);

    HMONITOR mon = ::MonitorFromWindow(owner_hwnd_, MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    if (mon && ::GetMonitorInfoW(mon, &mi)) {
        x = std::clamp(x, static_cast<int>(mi.rcWork.left), std::max(static_cast<int>(mi.rcWork.left), static_cast<int>(mi.rcWork.right) - w));
        y = std::clamp(y, static_cast<int>(mi.rcWork.top), std::max(static_cast<int>(mi.rcWork.top), static_cast<int>(mi.rcWork.bottom) - h));
    }
    ::SetWindowPos(hwnd, nullptr, x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
}

void AuthoringPanel::show_palette(std::optional<std::pair<double, double>> world_pos) {
    if (!palette_hwnd_) return;
    if (world_pos.has_value()) {
        place_x_ = world_pos->first;
        place_y_ = world_pos->second;
    }
    if (!palette_positioned_) {
        position_window_near_owner(palette_hwnd_, false);
        palette_positioned_ = true;
    }
    if (palette_dirty_ || !palette_synced_once_) {
        if (const SchemaCatalog* cat = active_catalog()) {
            rebuild_palette_categories();
            refresh_palette_results();
            palette_synced_catalog_gen_ = cat->generation();
            palette_synced_catalog_rev_ = bound_catalog_rev_;
            palette_synced_read_only_ = synced_read_only_;
            palette_synced_once_ = true;
            palette_dirty_ = false;
        }
    }
    ::ShowWindow(palette_hwnd_, SW_SHOW);
    ::SetForegroundWindow(palette_hwnd_);
    if (pal_search_edit_) {
        ::SetFocus(pal_search_edit_);
        ::SendMessageW(pal_search_edit_, EM_SETSEL, 0, -1);
    }
}

void AuthoringPanel::hide_palette(bool restore_owner_focus) {
    if (!palette_hwnd_) return;
    ::ShowWindow(palette_hwnd_, SW_HIDE);
    if (restore_owner_focus && owner_hwnd_ && ::IsWindow(owner_hwnd_)) {
        ::SetFocus(owner_hwnd_);
    }
}

void AuthoringPanel::toggle_palette(std::optional<std::pair<double, double>> world_pos) {
    if (is_palette_visible()) {
        hide_palette(true);
    } else {
        show_palette(world_pos);
    }
}

bool AuthoringPanel::is_palette_visible() const noexcept {
    return palette_hwnd_ != nullptr && ::IsWindowVisible(palette_hwnd_) != FALSE;
}

void AuthoringPanel::show_inspector() {
    if (!inspector_hwnd_) return;
    if (!inspector_positioned_) {
        position_window_near_owner(inspector_hwnd_, true);
        inspector_positioned_ = true;
    }
    force_inspector_resync_ = true;
    ::ShowWindow(inspector_hwnd_, SW_SHOW);
    ::SetForegroundWindow(inspector_hwnd_);
    if (insp_inputs_list_ && !projected_rows_.empty()) {
        ::SetFocus(insp_inputs_list_);
    } else if (insp_add_btn_) {
        ::SetFocus(insp_add_btn_);
    }
    if (owner_hwnd_ && notify_message_ != 0 && ::IsWindow(owner_hwnd_)) {
        ::PostMessageW(owner_hwnd_, notify_message_, 0, 0);
    }
}

void AuthoringPanel::show_inspector(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    uint64_t catalog_revision
) {
    if (!inspector_hwnd_) return;
    if (!inspector_positioned_) {
        position_window_near_owner(inspector_hwnd_, true);
        inspector_positioned_ = true;
    }
    force_inspector_resync_ = true;
    ::ShowWindow(inspector_hwnd_, SW_SHOW);
    sync_state(store, catalog, catalog_revision);
    ::SetForegroundWindow(inspector_hwnd_);
    if (insp_inputs_list_ && !projected_rows_.empty()) {
        ::SetFocus(insp_inputs_list_);
    } else if (insp_add_btn_) {
        ::SetFocus(insp_add_btn_);
    }
}

void AuthoringPanel::hide_inspector(bool restore_owner_focus) {
    if (!inspector_hwnd_) return;
    ::ShowWindow(inspector_hwnd_, SW_HIDE);
    if (restore_owner_focus && owner_hwnd_ && ::IsWindow(owner_hwnd_)) {
        ::SetFocus(owner_hwnd_);
    }
}

void AuthoringPanel::toggle_inspector() {
    if (is_inspector_visible()) {
        hide_inspector(true);
    } else {
        show_inspector();
    }
}

bool AuthoringPanel::is_inspector_visible() const noexcept {
    return inspector_hwnd_ != nullptr && ::IsWindowVisible(inspector_hwnd_) != FALSE;
}

bool AuthoringPanel::visible_inspector_needs_runtime_sync(uint64_t output_revision) const noexcept {
    return synced_runtime_output_rev_ != output_revision && is_inspector_visible();
}

void AuthoringPanel::set_placement_world_pos(double world_x, double world_y) noexcept {
    place_x_ = world_x;
    place_y_ = world_y;
}

void AuthoringPanel::set_open_dialog_host(
    OpenDialogSessionState* open_dialog_session,
    std::function<std::string(std::string_view)> lookup_input_directory,
    std::function<void(std::string, std::string)> remember_input_directory
) {
    open_dialog_session_ = open_dialog_session;
    lookup_input_directory_ = std::move(lookup_input_directory);
    remember_input_directory_ = std::move(remember_input_directory);
}

void AuthoringPanel::bind_catalog(std::shared_ptr<const SchemaCatalog> catalog, uint64_t catalog_revision) {
    borrowed_catalog_ = nullptr;
    owned_catalog_ = std::move(catalog);
    const uint64_t cat_gen = owned_catalog_ ? owned_catalog_->generation() : 0u;
    const bool changed = !catalog_bound_once_
        || bound_catalog_generation_ != cat_gen
        || bound_catalog_rev_ != catalog_revision;
    bound_catalog_generation_ = cat_gen;
    bound_catalog_rev_ = catalog_revision;
    catalog_bound_once_ = (owned_catalog_ != nullptr);
    if (changed) {
        palette_dirty_ = true;
        inspector_catalog_dirty_ = true;
        if (is_palette_visible()) {
            rebuild_palette_categories();
            refresh_palette_results();
            palette_synced_catalog_gen_ = cat_gen;
            palette_synced_catalog_rev_ = catalog_revision;
            palette_synced_read_only_ = synced_read_only_;
            palette_synced_once_ = true;
            palette_dirty_ = false;
        }
    }
}

void AuthoringPanel::unbind_catalog() noexcept {
    borrowed_catalog_ = nullptr;
    owned_catalog_.reset();
    bound_catalog_generation_ = 0;
    bound_catalog_rev_ = 0;
    catalog_bound_once_ = false;
    palette_dirty_ = true;
    palette_synced_once_ = false;
    inspector_catalog_dirty_ = true;
}

void AuthoringPanel::sync_state(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    uint64_t catalog_revision
) {
    owned_catalog_.reset();
    borrowed_catalog_ = &catalog;
    sync_state_impl(store, catalog, catalog_revision);
}

void AuthoringPanel::sync_state(
    const GraphStore& store,
    const std::shared_ptr<const SchemaCatalog>& catalog,
    uint64_t catalog_revision
) {
    if (!catalog) {
        unbind_catalog();
        return;
    }
    borrowed_catalog_ = nullptr;
    owned_catalog_ = catalog;
    sync_state_impl(store, *catalog, catalog_revision);
}

void AuthoringPanel::sync_state_impl(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    uint64_t catalog_revision
) {
    const uint64_t cat_gen = catalog.generation();
    const bool catalog_changed = !catalog_bound_once_
        || bound_catalog_generation_ != cat_gen
        || bound_catalog_rev_ != catalog_revision;
    if (catalog_changed) {
        bound_catalog_generation_ = cat_gen;
        bound_catalog_rev_ = catalog_revision;
        catalog_bound_once_ = true;
        palette_dirty_ = true;
        inspector_catalog_dirty_ = true;
    }

    const bool read_only = store.envelope().read_only;
    synced_read_only_ = read_only;

    const bool pal_vis = is_palette_visible();
    const bool insp_vis = is_inspector_visible();
    if (!pal_vis && !insp_vis) {
        // Hidden panels do zero rebuild work (no catalog search, no selection scan, no source query).
        return;
    }

    if (pal_vis) {
        const bool pal_needs_rebuild = palette_dirty_
            || !palette_synced_once_
            || palette_synced_catalog_gen_ != cat_gen
            || palette_synced_catalog_rev_ != catalog_revision;
        if (pal_needs_rebuild) {
            synced_read_only_ = read_only;
            rebuild_palette_categories();
            refresh_palette_results();
            palette_synced_catalog_gen_ = cat_gen;
            palette_synced_catalog_rev_ = catalog_revision;
            palette_synced_read_only_ = read_only;
            palette_synced_once_ = true;
            palette_dirty_ = false;
        } else if (palette_synced_read_only_ != read_only) {
            synced_read_only_ = read_only;
            palette_synced_read_only_ = read_only;
            update_palette_details();
        }
    }

    if (!insp_vis) {
        return;
    }

    // Read cheap O(1) revision tokens FIRST (before any selection lookup or input inspection).
    const uint64_t inst_id = store.instance_id();
    const uint64_t doc_id = store.document_id();
    const uint64_t content_rev = store.content_revision();
    const uint64_t topo_rev = store.topology_revision();
    const uint64_t sel_rev = store.selection_revision();
    const uint64_t output_rev = store.runtime_output_revision();
    const bool can_undo = store.can_undo();
    const bool can_redo = store.can_redo();
    const bool is_dirty = store.is_dirty();

    const bool store_replaced = !inspector_synced_once_
        || synced_store_instance_id_ != inst_id
        || synced_doc_id_ != doc_id;
    const bool cat_changed_for_insp = !inspector_synced_once_
        || inspector_catalog_dirty_
        || inspector_synced_catalog_gen_ != cat_gen
        || inspector_synced_catalog_rev_ != catalog_revision;
    const bool content_changed = store_replaced || synced_content_rev_ != content_rev;
    const bool topo_changed = store_replaced || synced_topology_rev_ != topo_rev;
    const bool sel_changed = store_replaced || synced_selection_rev_ != sel_rev;
    const bool runtime_output_changed = synced_runtime_output_rev_ != output_rev;
    const bool read_only_changed = !inspector_synced_once_ || inspector_synced_read_only_ != read_only;
    const bool buttons_changed = read_only_changed
        || synced_can_undo_ != can_undo
        || synced_can_redo_ != can_redo
        || synced_is_dirty_ != is_dirty;

    // O(1) unchanged early-out (hover, pan, zoom, repeated geometry drags).
    if (!force_inspector_resync_ && !cat_changed_for_insp && !content_changed
        && !topo_changed && !sel_changed && !runtime_output_changed && !buttons_changed) {
        return;
    }

    // Geometry-only MoveNodes / Save state changes: update action buttons only, NEVER rebuild inputs or sources.
    if (!force_inspector_resync_ && !cat_changed_for_insp && !content_changed
        && !topo_changed && !sel_changed && !runtime_output_changed) {
        synced_read_only_ = read_only;
        inspector_synced_read_only_ = read_only;
        synced_can_undo_ = can_undo;
        synced_can_redo_ = can_redo;
        synced_is_dirty_ = is_dirty;
        update_inspector_action_buttons();
        if (read_only_changed) {
            populate_inspector_editor_for_selected_slot(true);
        }
        return;
    }

    // O(1) primary selection read (never scans all nodes).
    const std::string_view primary_sv = store.primary_selected_node_id();
    const bool node_changed = store_replaced || (selected_node_id_ != primary_sv);
    const bool same_node = !node_changed;

    const bool sources_stale = !sources_synced_once_
        || node_changed
        || topo_changed
        || cat_changed_for_insp
        || sources_synced_store_instance_id_ != inst_id
        || sources_synced_doc_id_ != doc_id
        || sources_synced_topology_rev_ != topo_rev
        || sources_synced_catalog_gen_ != cat_gen
        || sources_synced_node_id_ != primary_sv
        || sources_synced_input_id_ != selected_input_id_;

    bool need_inputs_refresh = !inspector_synced_once_
        || node_changed
        || content_changed
        || cat_changed_for_insp
        || force_inspector_inputs_resync_;
    NodeInspectorConditionUpdate runtime_update;
    if (runtime_output_changed && !need_inputs_refresh && !primary_sv.empty()) {
        runtime_update = inspect_runtime_condition_changes(store, catalog, primary_sv, projected_rows_,
            selected_input_ ? &*selected_input_ : nullptr);
        need_inputs_refresh = runtime_update.rows_changed;
    }

    synced_store_instance_id_ = inst_id;
    synced_doc_id_ = doc_id;
    synced_content_rev_ = content_rev;
    synced_topology_rev_ = topo_rev;
    synced_selection_rev_ = sel_rev;
    synced_runtime_output_rev_ = output_rev;
    inspector_synced_catalog_gen_ = cat_gen;
    inspector_synced_catalog_rev_ = catalog_revision;
    inspector_catalog_dirty_ = false;
    synced_read_only_ = read_only;
    inspector_synced_read_only_ = read_only;
    synced_can_undo_ = can_undo;
    synced_can_redo_ = can_redo;
    synced_is_dirty_ = is_dirty;
    inspector_synced_once_ = true;
    force_inspector_resync_ = false;
    force_inspector_inputs_resync_ = false;

    if (node_changed) {
        selected_node_id_.assign(primary_sv.data(), primary_sv.size());
        show_inactive_inputs_ = false;
        if (insp_show_inactive_chk_) {
            ScopedBoolGuard guard(suppress_control_events_);
            ::SendMessageW(insp_show_inactive_chk_, BM_SETCHECK, BST_UNCHECKED, 0);
        }
    }

    const bool selected_input_stale = (selected_input_id_ >= 0
        && (!selected_input_.has_value() || selected_input_->input_id != selected_input_id_));

    if (!need_inputs_refresh && !sources_stale && !selected_input_stale && !runtime_update.selected_input) {
        // Secondary selection and unchanged runtime conditions leave the current rows and editor intact.
        if (buttons_changed) {
            update_inspector_action_buttons();
            if (read_only_changed) {
                populate_inspector_editor_for_selected_slot(true);
            }
        }
        return;
    }

    bool preserve_focused_edit = same_node;
    if (runtime_update.selected_input) {
        preserve_focused_edit = selected_input_
            && selected_input_->option_active == runtime_update.selected_input->option_active;
        selected_input_ = std::move(runtime_update.selected_input);
    }
    refresh_inspector_from_snapshot(store, catalog, preserve_focused_edit, need_inputs_refresh, sources_stale);
}

bool AuthoringPanel::translate_message(MSG* msg) {
    if (!msg) return false;

    if (msg->message == WM_LBUTTONDOWN || msg->message == WM_LBUTTONUP
        || msg->message == WM_RBUTTONDOWN || msg->message == WM_MBUTTONDOWN) {
        dropdown_nav_dir_ = 0;
    }

    const bool in_palette = is_palette_visible() && is_palette_descendant(palette_hwnd_, msg->hwnd);
    const bool in_inspector = is_inspector_visible() && is_palette_descendant(inspector_hwnd_, msg->hwnd);
    if (!in_palette && !in_inspector) {
        return false;
    }

    if (in_inspector && msg->message == WM_MOUSEWHEEL && msg->hwnd == insp_dropdown_) {
        const short delta = GET_WHEEL_DELTA_WPARAM(msg->wParam);
        dropdown_nav_dir_ = (delta > 0) ? -1 : (delta < 0 ? +1 : 0);
    }

    if (msg->message == WM_KEYDOWN) {
        const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
        const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;

        // Global Save shortcut works seamlessly even while a modeless panel has focus.
        if (ctrl && !shift && msg->wParam == 'S') {
            AuthoringAction act;
            act.kind = AuthoringAction::Kind::Save;
            queue_action(std::move(act));
            return true;
        }

        // Respect native Win32 edit-control focus: text edit widgets keep Ctrl+C/X/V/A/Z/Y
        // for text editing and never leak into graph clipboard/selection/history shortcuts.
        const bool focus_is_edit = (msg->hwnd == pal_search_edit_
            || msg->hwnd == insp_num_edit_
            || msg->hwnd == insp_text_single_
            || msg->hwnd == insp_text_multi_
            || msg->hwnd == insp_path_edit_
            || msg->hwnd == insp_color_hex_
            || is_win32_edit_class(msg->hwnd));
        if (focus_is_edit) {
            if (ctrl && !shift && msg->wParam == 'A') {
                ::SendMessageW(msg->hwnd, EM_SETSEL, 0, -1);
                return true;
            }
        } else if (ctrl) {
            if (msg->wParam == 'Z' && !shift) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Undo;
                queue_action(std::move(act));
                return true;
            }
            if (msg->wParam == 'Y' || (msg->wParam == 'Z' && shift)) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Redo;
                queue_action(std::move(act));
                return true;
            }
            if (!shift && msg->wParam == 'C') {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Copy;
                queue_action(std::move(act));
                return true;
            }
            if (!shift && msg->wParam == 'X') {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Cut;
                queue_action(std::move(act));
                return true;
            }
            if (!shift && msg->wParam == 'V') {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Paste;
                queue_action(std::move(act));
                return true;
            }
            if (msg->wParam == 'D') {
                AuthoringAction act;
                act.kind = shift
                    ? AuthoringAction::Kind::DuplicateWithInputs
                    : AuthoringAction::Kind::Duplicate;
                queue_action(std::move(act));
                return true;
            }
            if (!shift && msg->wParam == 'A') {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::SelectAll;
                queue_action(std::move(act));
                return true;
            }
        }

        if (in_palette) {
            if (msg->wParam == VK_ESCAPE) {
                hide_palette(true);
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::DismissPanel;
                queue_action(std::move(act));
                return true;
            }
            // Steer the results list directly from the search box using Up/Down/PageUp/PageDown.
            if (msg->hwnd == pal_search_edit_
                && (msg->wParam == VK_DOWN || msg->wParam == VK_UP
                    || msg->wParam == VK_NEXT || msg->wParam == VK_PRIOR)) {
                const int count = static_cast<int>(::SendMessageW(pal_list_, LB_GETCOUNT, 0, 0));
                if (count > 0) {
                    int cur = static_cast<int>(::SendMessageW(pal_list_, LB_GETCURSEL, 0, 0));
                    if (cur == LB_ERR) cur = 0;
                    int delta = 0;
                    if (msg->wParam == VK_DOWN) delta = 1;
                    else if (msg->wParam == VK_UP) delta = -1;
                    else if (msg->wParam == VK_NEXT) delta = 8;
                    else if (msg->wParam == VK_PRIOR) delta = -8;
                    const int next = std::clamp(cur + delta, 0, count - 1);
                    ::SendMessageW(pal_list_, LB_SETCURSEL, static_cast<WPARAM>(next), 0);
                    update_palette_details();
                }
                return true;
            }
            if (msg->wParam == VK_RETURN && msg->hwnd != pal_close_btn_) {
                commit_selected_palette_node();
                return true;
            }
        } else if (in_inspector) {
            if (msg->hwnd == insp_dropdown_) {
                if (msg->wParam == VK_DOWN || msg->wParam == VK_NEXT
                    || msg->wParam == VK_HOME || msg->wParam == VK_RIGHT) {
                    dropdown_nav_dir_ = +1;
                } else if (msg->wParam == VK_UP || msg->wParam == VK_PRIOR
                    || msg->wParam == VK_END || msg->wParam == VK_LEFT) {
                    dropdown_nav_dir_ = -1;
                } else {
                    dropdown_nav_dir_ = 0;
                }
            }
            if (msg->wParam == VK_ESCAPE) {
                if ((msg->hwnd == insp_dropdown_ || msg->hwnd == insp_conn_combo_)
                    && ::SendMessageW(msg->hwnd, CB_GETDROPPEDSTATE, 0, 0) != 0) {
                    ::SendMessageW(msg->hwnd, CB_SHOWDROPDOWN, FALSE, 0);
                    dropdown_nav_dir_ = 0;
                    return true;
                }
                hide_inspector(true);
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::DismissPanel;
                queue_action(std::move(act));
                return true;
            }
            if (msg->wParam == VK_RETURN && msg->hwnd != insp_text_multi_) {
                if (msg->hwnd == insp_num_edit_) {
                    commit_inspector_number_text(false, 0);
                    return true;
                }
                if (msg->hwnd == insp_text_single_) {
                    commit_inspector_text();
                    return true;
                }
                if (msg->hwnd == insp_path_edit_) {
                    commit_inspector_path_text();
                    return true;
                }
                if (msg->hwnd == insp_color_hex_) {
                    commit_inspector_color_fields();
                    return true;
                }
            }
        }
    }

    HWND active_panel = in_palette ? palette_hwnd_ : inspector_hwnd_;
    return ::IsDialogMessageW(active_panel, msg) != FALSE;
}

std::vector<AuthoringAction> AuthoringPanel::take_actions() {
    std::vector<AuthoringAction> out;
    out.swap(pending_actions_);
    return out;
}

void AuthoringPanel::queue_action(AuthoringAction action) {
    pending_actions_.push_back(std::move(action));
    if (owner_hwnd_ && notify_message_ != 0 && ::IsWindow(owner_hwnd_)) {
        ::PostMessageW(owner_hwnd_, notify_message_, 0, 0);
    }
}

// ---------------------------------------------------------------------------
// Palette Window Construction, Layout & Events
// ---------------------------------------------------------------------------

void AuthoringPanel::create_palette_controls() {
    auto mk = [&](const wchar_t* cls, const wchar_t* txt, DWORD style, DWORD ex, int id) -> HWND {
        return ::CreateWindowExW(
            ex, cls, txt, WS_CHILD | WS_VISIBLE | style,
            0, 0, 10, 10, palette_hwnd_,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
            hinstance_, nullptr
        );
    };

    pal_cat_label_ = mk(L"STATIC", L"Category:", SS_LEFT | SS_CENTERIMAGE, 0, 0);
    pal_cat_combo_ = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 0, kIdPalCategory);
    pal_search_label_ = mk(L"STATIC", L"Search:", SS_LEFT | SS_CENTERIMAGE, 0, 0);
    pal_search_edit_ = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, kIdPalSearch);
    pal_list_ = mk(
        L"LISTBOX", L"",
        LBS_NOTIFY | LBS_NOINTEGRALHEIGHT | WS_VSCROLL | WS_TABSTOP,
        WS_EX_CLIENTEDGE,
        kIdPalList
    );
    pal_desc_label_ = mk(L"STATIC", L"Waiting for node catalog...", SS_LEFT | SS_NOPREFIX, 0, 0);
    pal_add_btn_ = mk(L"BUTTON", L"Add Node", BS_DEFPUSHBUTTON | WS_TABSTOP, 0, kIdPalAddBtn);
    pal_close_btn_ = mk(L"BUTTON", L"Close", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdPalCloseBtn);

    rebuild_palette_categories();
    refresh_palette_results();
}

void AuthoringPanel::update_palette_font_and_layout() {
    if (!palette_hwnd_) return;
    palette_dpi_ = query_window_dpi(palette_hwnd_);
    if (palette_font_) {
        ::DeleteObject(palette_font_);
        palette_font_ = nullptr;
    }
    palette_font_ = create_ui_font(palette_dpi_);
    apply_font_to_children(palette_hwnd_, palette_font_);
    layout_palette();
}

void AuthoringPanel::layout_palette() {
    if (!palette_hwnd_ || !pal_cat_label_) return;
    RECT rc{};
    ::GetClientRect(palette_hwnd_, &rc);
    const int cw = std::max(1, static_cast<int>(rc.right - rc.left));
    const int ch = std::max(1, static_cast<int>(rc.bottom - rc.top));
    const UINT dpi = palette_dpi_;

    const int pad = dpi_px(10, dpi);
    const int gap = dpi_px(6, dpi);
    const int lbl_w = dpi_px(68, dpi);
    const int row_h = dpi_px(24, dpi);
    const int combo_drop_h = dpi_px(220, dpi);
    const int desc_h = dpi_px(58, dpi);
    const int btn_h = dpi_px(28, dpi);
    const int btn_w = dpi_px(94, dpi);

    int y = pad;
    const int field_x = pad + lbl_w + gap;
    const int field_w = std::max(dpi_px(80, dpi), cw - field_x - pad);

    ::MoveWindow(pal_cat_label_, pad, y, lbl_w, row_h, TRUE);
    ::MoveWindow(pal_cat_combo_, field_x, y, field_w, combo_drop_h, TRUE);
    y += row_h + gap;

    ::MoveWindow(pal_search_label_, pad, y, lbl_w, row_h, TRUE);
    ::MoveWindow(pal_search_edit_, field_x, y, field_w, row_h, TRUE);
    y += row_h + gap;

    const int bottom_reserved = pad + btn_h + gap + desc_h + gap;
    const int list_h = std::max(dpi_px(80, dpi), ch - y - bottom_reserved);
    ::MoveWindow(pal_list_, pad, y, std::max(1, cw - pad * 2), list_h, TRUE);
    y += list_h + gap;

    ::MoveWindow(pal_desc_label_, pad, y, std::max(1, cw - pad * 2), desc_h, TRUE);
    y += desc_h + gap;

    const int close_x = cw - pad - btn_w;
    const int add_x = close_x - gap - btn_w;
    ::MoveWindow(pal_add_btn_, std::max(pad, add_x), y, btn_w, btn_h, TRUE);
    ::MoveWindow(pal_close_btn_, std::max(pad, close_x), y, btn_w, btn_h, TRUE);
}

void AuthoringPanel::rebuild_palette_categories() {
    if (!pal_cat_combo_) return;
    ScopedBoolGuard guard(suppress_control_events_);

    std::string prev_filter;
    const int prev_sel = static_cast<int>(::SendMessageW(pal_cat_combo_, CB_GETCURSEL, 0, 0));
    if (prev_sel >= 0 && static_cast<size_t>(prev_sel) < palette_category_ids_.size()) {
        prev_filter = palette_category_ids_[static_cast<size_t>(prev_sel)];
    }

    ::SendMessageW(pal_cat_combo_, CB_RESETCONTENT, 0, 0);
    palette_category_ids_.clear();

    palette_category_ids_.emplace_back();
    ::SendMessageW(pal_cat_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"All Categories"));

    int restore_idx = 0;
    if (const SchemaCatalog* cat_ptr = active_catalog()) {
        const auto cats = list_catalog_categories(*cat_ptr, false);
        for (const auto& cat : cats) {
            palette_category_ids_.push_back(cat.category_id);
            const std::string text = cat.name + " (" + std::to_string(cat.total_nodes) + ")";
            const std::wstring w = utf8_to_wide(text);
            const int idx = static_cast<int>(::SendMessageW(
                pal_cat_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str())
            ));
            if (!prev_filter.empty() && cat.category_id == prev_filter && idx != CB_ERR) {
                restore_idx = idx;
            }
        }
    }
    ::SendMessageW(pal_cat_combo_, CB_SETCURSEL, static_cast<WPARAM>(restore_idx), 0);
}

void AuthoringPanel::refresh_palette_results() {
    if (!pal_list_) return;
    ScopedBoolGuard guard(suppress_control_events_);

    std::string prev_schema_id;
    const int prev_sel = static_cast<int>(::SendMessageW(pal_list_, LB_GETCURSEL, 0, 0));
    if (prev_sel >= 0 && static_cast<size_t>(prev_sel) < palette_hits_.size()) {
        prev_schema_id = palette_hits_[static_cast<size_t>(prev_sel)].node.schema_id;
    }

    CatalogSearchOptions opts;
    const int cat_sel = static_cast<int>(::SendMessageW(pal_cat_combo_, CB_GETCURSEL, 0, 0));
    if (cat_sel > 0 && static_cast<size_t>(cat_sel) < palette_category_ids_.size()) {
        opts.category_filter = palette_category_ids_[static_cast<size_t>(cat_sel)];
    }
    const std::string query = get_window_utf8(pal_search_edit_);
    const SchemaCatalog* cat_ptr = active_catalog();
    if (cat_ptr) {
        palette_hits_ = search_catalog(*cat_ptr, query, opts);
    } else {
        palette_hits_.clear();
    }

    ::SendMessageW(pal_list_, WM_SETREDRAW, FALSE, 0);
    ::SendMessageW(pal_list_, LB_RESETCONTENT, 0, 0);

    int restore_sel = 0;
    for (size_t i = 0; i < palette_hits_.size(); ++i) {
        const auto& n = palette_hits_[i].node;
        std::string row = n.name;
        if (!n.category_name.empty()) {
            row += "   [" + n.category_name;
            if (!n.node_group_name.empty()) {
                row += " / " + n.node_group_name;
            }
            row += "]";
        }
        if (cat_ptr) {
            switch (cat_ptr->availability(n.schema_id)) {
                case NodeAvailability::StagedEditOnlyPreStart:
                    row += "  [Schema-only]";
                    break;
                case NodeAvailability::EditOnlyUnavailableInLive:
                    row += "  [Edit-only]";
                    break;
                case NodeAvailability::Unknown:
                case NodeAvailability::LiveAvailable:
                case NodeAvailability::OfflineBase:
                    break;
            }
        }
        const std::wstring w = utf8_to_wide(row);
        const LRESULT idx = ::SendMessageW(pal_list_, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str()));
        if (idx != LB_ERR) {
            ::SendMessageW(pal_list_, LB_SETITEMDATA, static_cast<WPARAM>(idx), static_cast<LPARAM>(i));
            if (!prev_schema_id.empty() && n.schema_id == prev_schema_id) {
                restore_sel = static_cast<int>(idx);
            }
        }
    }

    if (!palette_hits_.empty()) {
        ::SendMessageW(pal_list_, LB_SETCURSEL, static_cast<WPARAM>(restore_sel), 0);
    }
    ::SendMessageW(pal_list_, WM_SETREDRAW, TRUE, 0);
    ::InvalidateRect(pal_list_, nullptr, TRUE);
    update_palette_details();
}

void AuthoringPanel::update_palette_details() {
    if (!pal_desc_label_) return;
    const SchemaCatalog* cat_ptr = active_catalog();
    if (!cat_ptr || cat_ptr->empty()) {
        set_window_utf8(pal_desc_label_, "Waiting for node catalog (offline manifest or live backend /nodes)...");
        enable_ctrl(pal_add_btn_, false);
        return;
    }
    const int sel = static_cast<int>(::SendMessageW(pal_list_, LB_GETCURSEL, 0, 0));
    if (sel < 0) {
        set_window_utf8(pal_desc_label_, "No matching nodes.");
        enable_ctrl(pal_add_btn_, false);
        return;
    }
    const LRESULT item_data = ::SendMessageW(pal_list_, LB_GETITEMDATA, static_cast<WPARAM>(sel), 0);
    if (item_data == LB_ERR || static_cast<size_t>(item_data) >= palette_hits_.size()) {
        set_window_utf8(pal_desc_label_, "No matching nodes.");
        enable_ctrl(pal_add_btn_, false);
        return;
    }
    const auto& n = palette_hits_[static_cast<size_t>(item_data)].node;
    std::string detail = n.schema_id + "  (" + std::to_string(n.input_count) + " in, "
        + std::to_string(n.output_count) + " out)";
    switch (cat_ptr->availability(n.schema_id)) {
        case NodeAvailability::LiveAvailable:
            detail += "\nStatus: Available in running backend";
            break;
        case NodeAvailability::OfflineBase:
            detail += "\nStatus: Offline catalog (backend not started)";
            break;
        case NodeAvailability::StagedEditOnlyPreStart:
            detail += "\nStatus: Schema-only (optional package; requires backend package to run)";
            break;
        case NodeAvailability::EditOnlyUnavailableInLive:
            detail += "\nStatus: Edit-only (optional package not installed in running backend)";
            break;
        case NodeAvailability::Unknown:
            break;
    }
    if (!n.description.empty()) {
        std::string flat = n.description;
        for (char& ch : flat) {
            if (ch == '\r' || ch == '\n') ch = ' ';
        }
        if (flat.size() > 140) flat = flat.substr(0, 137) + "...";
        detail += "\n" + flat;
    }
    set_window_utf8(pal_desc_label_, detail);
    enable_ctrl(pal_add_btn_, !synced_read_only_);
}

void AuthoringPanel::commit_selected_palette_node() {
    if (synced_read_only_) {
        AuthoringAction notice;
        notice.kind = AuthoringAction::Kind::StatusNotice;
        notice.message = "This chain is view-only and cannot be edited.";
        notice.is_error = true;
        queue_action(std::move(notice));
        return;
    }
    const int sel = static_cast<int>(::SendMessageW(pal_list_, LB_GETCURSEL, 0, 0));
    if (sel < 0) return;
    const LRESULT item_data = ::SendMessageW(pal_list_, LB_GETITEMDATA, static_cast<WPARAM>(sel), 0);
    if (item_data == LB_ERR || static_cast<size_t>(item_data) >= palette_hits_.size()) {
        return;
    }
    const std::string schema_id = palette_hits_[static_cast<size_t>(item_data)].node.schema_id;
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_add_node(schema_id, place_x_, place_y_, {}, true);
    queue_action(std::move(act));

    // Stagger subsequent additions cleanly so newly added nodes do not stack on top of one another.
    place_x_ += 44.0;
    place_y_ += 28.0;
}

LRESULT CALLBACK AuthoringPanel::palette_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    AuthoringPanel* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<AuthoringPanel*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<AuthoringPanel*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->palette_wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT AuthoringPanel::palette_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lparam);
            mmi->ptMinTrackSize.x = dpi_px(300, palette_dpi_);
            mmi->ptMinTrackSize.y = dpi_px(340, palette_dpi_);
            return 0;
        }
        case WM_SIZE:
            layout_palette();
            return 0;
        case WM_DPICHANGED: {
            palette_dpi_ = HIWORD(wparam);
            const auto* suggested = reinterpret_cast<const RECT*>(lparam);
            if (suggested) {
                ::SetWindowPos(
                    hwnd, nullptr,
                    suggested->left, suggested->top,
                    suggested->right - suggested->left,
                    suggested->bottom - suggested->top,
                    SWP_NOZORDER | SWP_NOACTIVATE
                );
            }
            update_palette_font_and_layout();
            return 0;
        }
        case WM_COMMAND: {
            if (suppress_control_events_) return 0;
            const int id = LOWORD(wparam);
            const int code = HIWORD(wparam);
            if (id == kIdPalCategory && code == CBN_SELCHANGE) {
                refresh_palette_results();
                return 0;
            }
            if (id == kIdPalSearch && code == EN_CHANGE) {
                refresh_palette_results();
                return 0;
            }
            if (id == kIdPalList && code == LBN_SELCHANGE) {
                update_palette_details();
                return 0;
            }
            if (id == kIdPalList && code == LBN_DBLCLK) {
                commit_selected_palette_node();
                return 0;
            }
            if (id == kIdPalAddBtn && code == BN_CLICKED) {
                commit_selected_palette_node();
                return 0;
            }
            if (id == kIdPalCloseBtn && code == BN_CLICKED) {
                hide_palette(true);
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::DismissPanel;
                queue_action(std::move(act));
                return 0;
            }
            return 0;
        }
        case WM_CLOSE:
            hide_palette(true);
            {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::DismissPanel;
                queue_action(std::move(act));
            }
            return 0;
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

// ---------------------------------------------------------------------------
// Inspector Window Construction, Layout & Refresh
// ---------------------------------------------------------------------------

void AuthoringPanel::create_inspector_controls() {
    auto mk = [&](const wchar_t* cls, const wchar_t* txt, DWORD style, DWORD ex, int id) -> HWND {
        return ::CreateWindowExW(
            ex, cls, txt, WS_CHILD | WS_VISIBLE | style,
            0, 0, 10, 10, inspector_hwnd_,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
            hinstance_, nullptr
        );
    };

    insp_header_label_ = mk(L"STATIC", L"No node selected.", SS_LEFT | SS_NOPREFIX, 0, 0);
    insp_add_btn_ = mk(L"BUTTON", L"Add...", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspAddBtn);
    insp_lock_btn_ = mk(L"BUTTON", L"Lock", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspLockBtn);
    insp_delete_btn_ = mk(L"BUTTON", L"Delete", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspDeleteBtn);
    insp_undo_btn_ = mk(L"BUTTON", L"Undo", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspUndoBtn);
    insp_redo_btn_ = mk(L"BUTTON", L"Redo", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspRedoBtn);
    insp_save_btn_ = mk(L"BUTTON", L"Save", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspSaveBtn);

    insp_inputs_label_ = mk(L"STATIC", L"Inputs:", SS_LEFT | SS_NOPREFIX, 0, 0);
    insp_show_inactive_chk_ = mk(
        L"BUTTON", L"Show &inactive",
        BS_AUTOCHECKBOX | WS_TABSTOP,
        0,
        kIdInspShowInactive
    );
    show_ctrl(insp_show_inactive_chk_, false);
    enable_ctrl(insp_show_inactive_chk_, false);
    insp_inputs_list_ = mk(
        L"LISTBOX", L"",
        LBS_NOTIFY | LBS_NOINTEGRALHEIGHT | WS_VSCROLL | WS_TABSTOP,
        WS_EX_CLIENTEDGE,
        kIdInspInputsList
    );

    insp_slot_label_ = mk(L"STATIC", L"Select an input above to edit or connect.", SS_LEFT | SS_NOPREFIX, 0, 0);
    insp_hint_label_ = mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX, 0, 0);

    // Typed value editor widgets (O(1) shared controls toggled by InputEditorKind)
    insp_num_edit_ = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, kIdInspNumEdit);
    insp_num_dec_btn_ = mk(L"BUTTON", L"-", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspNumDecBtn);
    insp_num_inc_btn_ = mk(L"BUTTON", L"+", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspNumIncBtn);
    insp_num_slider_ = mk(L"SCROLLBAR", L"", SBS_HORZ | WS_TABSTOP, 0, kIdInspNumSlider);

    insp_text_single_ = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, kIdInspTextSingle);
    insp_text_multi_ = mk(
        L"EDIT", L"",
        ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN | WS_VSCROLL | WS_TABSTOP,
        WS_EX_CLIENTEDGE,
        kIdInspTextMulti
    );

    insp_dropdown_ = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 0, kIdInspDropdown);

    insp_path_edit_ = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, kIdInspPathEdit);
    insp_path_browse_btn_ = mk(L"BUTTON", L"Browse...", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspPathBrowseBtn);

    insp_color_swatch_ = mk(L"STATIC", L"", SS_SUNKEN, 0, kIdInspColorSwatch);
    insp_color_mode_ = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 0, kIdInspColorMode);
    insp_color_hex_ = mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, kIdInspColorHex);
    insp_color_pick_btn_ = mk(L"BUTTON", L"Pick...", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspColorPickBtn);

    insp_apply_btn_ = mk(L"BUTTON", L"Apply", BS_DEFPUSHBUTTON | WS_TABSTOP, 0, kIdInspApplyBtn);
    insp_clear_btn_ = mk(L"BUTTON", L"Clear", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspClearBtn);
    insp_reset_btn_ = mk(L"BUTTON", L"Reset", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspResetBtn);

    insp_conn_label_ = mk(L"STATIC", L"Port Connection:", SS_LEFT | SS_NOPREFIX, 0, 0);
    insp_conn_combo_ = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 0, kIdInspConnCombo);
    insp_conn_apply_btn_ = mk(L"BUTTON", L"Connect", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspConnApplyBtn);
    insp_conn_disc_btn_ = mk(L"BUTTON", L"Disconnect", BS_PUSHBUTTON | WS_TABSTOP, 0, kIdInspConnDiscBtn);

    insp_feedback_label_ = mk(L"STATIC", L"", SS_LEFT | SS_NOPREFIX, 0, 0);

    color_swatch_brush_ = ::CreateSolidBrush(color_swatch_rgb_);

    SCROLLINFO si{};
    si.cbSize = sizeof(si);
    si.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
    si.nMin = 0;
    si.nMax = kSliderRangeMax;
    si.nPage = 1;
    si.nPos = 0;
    ::SetScrollInfo(insp_num_slider_, SB_CTL, &si, FALSE);

    populate_inspector_editor_for_selected_slot(false);
    update_inspector_action_buttons();
}

void AuthoringPanel::update_inspector_font_and_layout() {
    if (!inspector_hwnd_) return;
    inspector_dpi_ = query_window_dpi(inspector_hwnd_);
    if (inspector_font_) {
        ::DeleteObject(inspector_font_);
        inspector_font_ = nullptr;
    }
    inspector_font_ = create_ui_font(inspector_dpi_);
    apply_font_to_children(inspector_hwnd_, inspector_font_);
    layout_inspector();
}

void AuthoringPanel::layout_inspector() {
    if (!inspector_hwnd_ || !insp_header_label_) return;
    RECT rc{};
    ::GetClientRect(inspector_hwnd_, &rc);
    const int cw = std::max(1, static_cast<int>(rc.right - rc.left));
    const int ch = std::max(1, static_cast<int>(rc.bottom - rc.top));
    const UINT dpi = inspector_dpi_;

    const int pad = dpi_px(10, dpi);
    const int gap = dpi_px(6, dpi);
    const int full_w = std::max(dpi_px(120, dpi), cw - pad * 2);
    const int row_h = dpi_px(24, dpi);
    const int btn_h = dpi_px(26, dpi);
    const int combo_drop_h = dpi_px(200, dpi);

    int y = pad;

    // Header (2 lines: title + schemaId)
    const int hdr_h = dpi_px(34, dpi);
    ::MoveWindow(insp_header_label_, pad, y, full_w, hdr_h, TRUE);
    y += hdr_h + gap;

    // Quick action bar (6 compact buttons)
    constexpr int btn_count = 6;
    const int act_w = std::max(dpi_px(44, dpi), (full_w - gap * (btn_count - 1)) / btn_count);
    HWND act_btns[btn_count] = {
        insp_add_btn_, insp_lock_btn_, insp_delete_btn_,
        insp_undo_btn_, insp_redo_btn_, insp_save_btn_
    };
    for (int i = 0; i < btn_count; ++i) {
        const int bx = pad + i * (act_w + gap);
        const int bw = (i == btn_count - 1) ? std::max(act_w, pad + full_w - bx) : act_w;
        ::MoveWindow(act_btns[i], bx, y, bw, btn_h, TRUE);
    }
    y += btn_h + dpi_px(8, dpi);

    // Inputs list section (compact header + unobtrusive keyboard-accessible Show inactive checkbox)
    const int lbl_h = dpi_px(18, dpi);
    if (last_inactive_unconnected_count_ > 0u) {
        const int chk_w = std::min(dpi_px(156, dpi), full_w / 2);
        const int lbl_w = std::max(dpi_px(80, dpi), full_w - chk_w - gap);
        ::MoveWindow(insp_inputs_label_, pad, y, lbl_w, lbl_h, TRUE);
        ::MoveWindow(insp_show_inactive_chk_, pad + lbl_w + gap, y, full_w - lbl_w - gap, lbl_h, TRUE);
    } else {
        ::MoveWindow(insp_inputs_label_, pad, y, full_w, lbl_h, TRUE);
        ::MoveWindow(insp_show_inactive_chk_, pad + full_w, y, 0, lbl_h, TRUE);
    }
    y += lbl_h + dpi_px(3, dpi);

    // Reserve fixed height below the inputs list for the typed editor + connection + feedback sections.
    const int editor_section_h = dpi_px(286, dpi);
    const int list_h = std::max(dpi_px(100, dpi), ch - y - editor_section_h - pad);
    ::MoveWindow(insp_inputs_list_, pad, y, full_w, list_h, TRUE);
    y += list_h + dpi_px(8, dpi);

    // Selected input title & constraint hint
    ::MoveWindow(insp_slot_label_, pad, y, full_w, lbl_h, TRUE);
    y += lbl_h + dpi_px(2, dpi);
    ::MoveWindow(insp_hint_label_, pad, y, full_w, lbl_h, TRUE);
    y += lbl_h + gap;

    // Typed value editor box (height accommodates multiline text or number + slider)
    const int editor_y = y;
    const int editor_h = dpi_px(64, dpi);

    // 1. Number / Slider
    const int step_w = dpi_px(30, dpi);
    const int num_edit_w = std::max(dpi_px(80, dpi), full_w - (step_w * 2 + gap * 2));
    ::MoveWindow(insp_num_edit_, pad, editor_y, num_edit_w, row_h, TRUE);
    ::MoveWindow(insp_num_dec_btn_, pad + num_edit_w + gap, editor_y, step_w, row_h, TRUE);
    ::MoveWindow(insp_num_inc_btn_, pad + num_edit_w + gap + step_w + gap, editor_y, step_w, row_h, TRUE);
    ::MoveWindow(insp_num_slider_, pad, editor_y + row_h + gap, full_w, dpi_px(20, dpi), TRUE);

    // 2. Text (single / multi)
    ::MoveWindow(insp_text_single_, pad, editor_y, full_w, row_h, TRUE);
    ::MoveWindow(insp_text_multi_, pad, editor_y, full_w, editor_h, TRUE);

    // 3. Dropdown
    ::MoveWindow(insp_dropdown_, pad, editor_y, full_w, combo_drop_h, TRUE);

    // 4. File / Directory
    const int browse_w = dpi_px(86, dpi);
    const int path_w = std::max(dpi_px(80, dpi), full_w - browse_w - gap);
    ::MoveWindow(insp_path_edit_, pad, editor_y, path_w, row_h, TRUE);
    ::MoveWindow(insp_path_browse_btn_, pad + path_w + gap, editor_y, browse_w, row_h, TRUE);

    // 5. Color
    const int swatch_w = dpi_px(34, dpi);
    const int mode_w = dpi_px(92, dpi);
    const int pick_w = dpi_px(68, dpi);
    const int hex_w = std::max(dpi_px(70, dpi), full_w - swatch_w - mode_w - pick_w - gap * 3);
    int cx = pad;
    ::MoveWindow(insp_color_swatch_, cx, editor_y, swatch_w, row_h, TRUE);
    cx += swatch_w + gap;
    ::MoveWindow(insp_color_mode_, cx, editor_y, mode_w, combo_drop_h, TRUE);
    cx += mode_w + gap;
    ::MoveWindow(insp_color_hex_, cx, editor_y, hex_w, row_h, TRUE);
    cx += hex_w + gap;
    ::MoveWindow(insp_color_pick_btn_, cx, editor_y, pick_w, row_h, TRUE);

    y = editor_y + editor_h + gap;

    // Apply / Clear / Reset row
    const int val_btn_w = dpi_px(82, dpi);
    ::MoveWindow(insp_apply_btn_, pad, y, val_btn_w, btn_h, TRUE);
    ::MoveWindow(insp_clear_btn_, pad + val_btn_w + gap, y, val_btn_w, btn_h, TRUE);
    ::MoveWindow(insp_reset_btn_, pad + (val_btn_w + gap) * 2, y, val_btn_w, btn_h, TRUE);
    y += btn_h + dpi_px(10, dpi);

    // Port connection row
    ::MoveWindow(insp_conn_label_, pad, y, full_w, lbl_h, TRUE);
    y += lbl_h + dpi_px(3, dpi);
    ::MoveWindow(insp_conn_combo_, pad, y, full_w, combo_drop_h, TRUE);
    y += row_h + gap;

    const int conn_btn_w = dpi_px(104, dpi);
    ::MoveWindow(insp_conn_apply_btn_, pad, y, conn_btn_w, btn_h, TRUE);
    ::MoveWindow(insp_conn_disc_btn_, pad + conn_btn_w + gap, y, conn_btn_w, btn_h, TRUE);
    y += btn_h + dpi_px(8, dpi);

    // Validation / status footer
    const int fb_h = std::max(dpi_px(24, dpi), ch - y - pad);
    ::MoveWindow(insp_feedback_label_, pad, y, full_w, fb_h, TRUE);
}

void AuthoringPanel::refresh_connectable_sources(
    const GraphStore& store,
    const SchemaCatalog& catalog
) {
    connectable_sources_.clear();
    sources_synced_node_id_ = selected_node_id_;
    sources_synced_input_id_ = selected_input_id_;
    sources_synced_store_instance_id_ = store.instance_id();
    sources_synced_doc_id_ = store.document_id();
    sources_synced_topology_rev_ = store.topology_revision();
    sources_synced_catalog_gen_ = catalog.generation();
    sources_synced_once_ = true;

    if (selected_node_id_.empty() || selected_input_id_ < 0) {
        return;
    }

    bool selected_has_handle = false;
    if (selected_input_.has_value() && selected_input_->input_id == selected_input_id_) {
        selected_has_handle = selected_input_->has_handle;
    } else {
        for (const auto& r : projected_rows_) {
            if (r.input_id == selected_input_id_) {
                selected_has_handle = r.has_handle;
                break;
            }
        }
    }
    if (!selected_has_handle) {
        return;
    }

    // Single bulk query using ONE flat downstream CSR reachability pass + precomputed type masks.
    const std::vector<CompatibleSourcePort> compat = find_compatible_sources(
        store, catalog, selected_node_id_, selected_input_id_
    );
    const auto& store_nodes = store.nodes();
    connectable_sources_.reserve(compat.size());

    bool has_last_schema = false;
    std::string_view last_schema_id;
    const NodeSchema* last_schema = nullptr;

    for (const CompatibleSourcePort& c : compat) {
        if (c.source_node_index >= store_nodes.size()) continue;
        const NodeRecord& other = store_nodes[c.source_node_index];

        const NodeSchema* other_schema = nullptr;
        if (has_last_schema && other.schema_id == last_schema_id) {
            other_schema = last_schema;
        } else {
            other_schema = catalog.find(other.schema_id);
            has_last_schema = true;
            last_schema_id = other.schema_id;
            last_schema = other_schema;
        }

        std::string other_name;
        if (!other.node_name.empty()) {
            other_name = other.node_name;
        } else if (other_schema && !other_schema->name.empty()) {
            other_name = other_schema->name;
        } else {
            other_name = SchemaCatalog::fallback_display_name(other.schema_id);
        }

        const std::string out_label = (other_schema && c.output_schema_index < other_schema->outputs.size())
            ? other_schema->outputs[c.output_schema_index].label
            : ("Output " + std::to_string(c.source_output_id));

        ConnectableSourceOption opt;
        opt.node_id = c.source_node_id;
        opt.output_id = c.source_output_id;
        opt.valid = true;
        opt.would_rewire = c.would_rewire;
        opt.label = other_name + "  ->  " + out_label + " (#" + std::to_string(c.source_output_id) + ")";
        if (c.already_connected) {
            opt.label += " [Connected]";
        } else if (c.would_rewire) {
            opt.label += " [Rewire]";
        }
        connectable_sources_.push_back(std::move(opt));
    }
}

const InputSchema* AuthoringPanel::resolve_bound_input_schema(
    const SchemaCatalog* catalog,
    int input_id,
    size_t schema_index,
    bool has_schema
) const noexcept {
    if (!catalog || selected_node_schema_id_.empty() || input_id < 0) return nullptr;
    const NodeSchema* schema = catalog->find(selected_node_schema_id_);
    if (!schema) return nullptr;
    if (has_schema && schema_index < schema->inputs.size()
        && schema->inputs[schema_index].id == input_id) {
        return &schema->inputs[schema_index];
    }
    return schema->find_input(input_id);
}

void AuthoringPanel::update_inspector_inputs_header() {
    if (!insp_inputs_label_ || !insp_show_inactive_chk_) return;
    const bool show_chk = !selected_node_id_.empty() && last_inactive_unconnected_count_ > 0u;
    const bool was_visible = (::IsWindowVisible(insp_show_inactive_chk_) != FALSE);

    std::string hdr;
    if (selected_node_id_.empty()) {
        hdr = "Inputs:";
    } else if (last_hidden_input_count_ > 0u) {
        hdr = "Inputs (" + std::to_string(projected_rows_.size()) + " shown, "
            + std::to_string(last_hidden_input_count_) + " hidden):";
    } else if (last_inactive_unconnected_count_ > 0u) {
        hdr = "Inputs (" + std::to_string(last_total_input_count_) + " total, "
            + std::to_string(last_active_input_count_) + " active):";
    } else {
        hdr = "Inputs (" + std::to_string(projected_rows_.size()) + "):";
    }
    set_window_utf8(insp_inputs_label_, hdr);

    {
        ScopedBoolGuard guard(suppress_control_events_);
        if (show_chk) {
            set_window_utf8(
                insp_show_inactive_chk_,
                "Show &inactive (" + std::to_string(last_inactive_unconnected_count_) + ")"
            );
            ::SendMessageW(
                insp_show_inactive_chk_,
                BM_SETCHECK,
                show_inactive_inputs_ ? BST_CHECKED : BST_UNCHECKED,
                0
            );
        } else {
            ::SendMessageW(insp_show_inactive_chk_, BM_SETCHECK, BST_UNCHECKED, 0);
        }
    }
    show_ctrl(insp_show_inactive_chk_, show_chk);
    enable_ctrl(insp_show_inactive_chk_, show_chk);
    if (was_visible != show_chk) {
        layout_inspector();
    }
}

void AuthoringPanel::refresh_inspector_from_snapshot(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    bool preserve_focused_edit,
    bool refresh_inputs,
    bool refresh_sources
) {
    const NodeRecord* node = selected_node_id_.empty() ? nullptr : store.find_node(selected_node_id_);
    if (!node) {
        selected_node_id_.clear();
        selected_node_title_.clear();
        selected_node_schema_id_.clear();
        selected_node_locked_ = false;
        selected_node_disabled_ = false;
        projected_rows_.clear();
        selected_input_.reset();
        last_total_input_count_ = 0;
        last_active_input_count_ = 0;
        last_inactive_unconnected_count_ = 0;
        last_hidden_input_count_ = 0;
        show_inactive_inputs_ = false;
        connectable_sources_.clear();
        selected_input_id_ = -1;
        editor_bound_node_id_.clear();
        editor_bound_input_id_ = -1;
        sources_synced_node_id_.clear();
        sources_synced_input_id_ = -1;
        sources_synced_once_ = false;

        set_window_utf8(
            insp_header_label_,
            "No node selected.\nSelect a node on the canvas or click Add... to insert one."
        );
        update_inspector_inputs_header();
        populate_inspector_input_list();
        populate_inspector_editor_for_selected_slot(false);
        update_inspector_action_buttons();
        return;
    }

    if (!refresh_inputs) {
        // Fast path when only the selected input row changed inside the same unchanged node:
        // inspect ONLY the single newly selected input + compatible sources without re-projecting all rows.
        if (selected_input_id_ >= 0
            && (!selected_input_.has_value() || selected_input_->input_id != selected_input_id_)) {
            selected_input_ = inspect_selected_node_input(store, catalog, selected_node_id_, selected_input_id_);
            preserve_focused_edit = false;
        }
        if (refresh_sources) {
            refresh_connectable_sources(store, catalog);
        }
        populate_inspector_editor_for_selected_slot(preserve_focused_edit);
        update_inspector_action_buttons();
        return;
    }

    selected_node_title_ = resolve_node_display_name(*node, catalog);
    selected_node_schema_id_ = node->schema_id;
    selected_node_locked_ = node->is_locked;
    selected_node_disabled_ = node->is_disabled;

    std::string header = selected_node_title_;
    if (selected_node_locked_) header += " [LOCKED]";
    if (selected_node_disabled_) header += " [OFF]";
    header += "\n" + selected_node_schema_id_;
    switch (catalog.availability(selected_node_schema_id_)) {
        case NodeAvailability::LiveAvailable:
            header += "  [Ready in backend]";
            break;
        case NodeAvailability::OfflineBase:
            header += "  [Offline]";
            break;
        case NodeAvailability::StagedEditOnlyPreStart:
            header += "  [Schema-only]";
            break;
        case NodeAvailability::EditOnlyUnavailableInLive:
            header += "  [Edit-only - not in backend]";
            break;
        case NodeAvailability::Unknown:
            header += catalog.empty() ? "  [Catalog loading]" : "  [Unknown schema - preserved]";
            break;
    }
    set_window_utf8(insp_header_label_, header);

    // Compact inspector projection: only visible rows (active/runtime-unknown + connected inactive)
    // and only the single resolved selected input; hidden inactive inputs allocate nothing.
    const std::optional<NodeSelectedInputState> prev_selected = std::move(selected_input_);
    const int prev_selected_input_id = selected_input_id_;

    NodeInspectorProjectionOptions proj_opts;
    proj_opts.include_inactive = show_inactive_inputs_;
    proj_opts.preferred_selected_input_id = selected_input_id_;
    NodeInspectorProjection proj = project_node_inspector(store, catalog, selected_node_id_, proj_opts);

    projected_rows_ = std::move(proj.rows);
    selected_input_ = std::move(proj.selected_input);
    last_total_input_count_ = proj.total_input_count;
    last_active_input_count_ = proj.active_input_count;
    last_inactive_unconnected_count_ = proj.inactive_unconnected_count;
    last_hidden_input_count_ = proj.hidden_input_count;
    if (last_inactive_unconnected_count_ == 0u) {
        show_inactive_inputs_ = false;
    }
    selected_input_id_ = proj.resolved_selected_input_id;

    if (selected_input_id_ != prev_selected_input_id || !selected_input_.has_value()) {
        preserve_focused_edit = false;
    } else if (preserve_focused_edit && prev_selected.has_value()) {
        const bool val_changed = (prev_selected->has_effective_value != selected_input_->has_effective_value)
            || (prev_selected->has_effective_value && !(prev_selected->effective_value == selected_input_->effective_value))
            || (prev_selected->is_connected != selected_input_->is_connected)
            || (prev_selected->is_locked != selected_input_->is_locked)
            || (prev_selected->option_active != selected_input_->option_active);
        if (val_changed) {
            preserve_focused_edit = false;
        }
    }

    update_inspector_inputs_header();
    if (refresh_sources || selected_input_id_ != prev_selected_input_id) {
        refresh_connectable_sources(store, catalog);
    }

    populate_inspector_input_list();
    populate_inspector_editor_for_selected_slot(preserve_focused_edit);
    update_inspector_action_buttons();
}

void AuthoringPanel::populate_inspector_input_list() {
    if (!insp_inputs_list_) return;
    ScopedBoolGuard guard(suppress_control_events_);

    ::SendMessageW(insp_inputs_list_, WM_SETREDRAW, FALSE, 0);
    ::SendMessageW(insp_inputs_list_, LB_RESETCONTENT, 0, 0);

    int sel_idx = -1;
    for (size_t i = 0; i < projected_rows_.size(); ++i) {
        const auto& s = projected_rows_[i];
        std::string row = "#" + std::to_string(s.input_id) + "  " + s.label;
        if (s.is_connected) {
            row += "  = [Connected]";
        } else if (!s.display_value.empty()) {
            std::string val = s.display_value;
            for (char& ch : val) {
                if (ch == '\r' || ch == '\n') ch = ' ';
            }
            if (val.size() > 48) val = val.substr(0, 45) + "...";
            row += "  = " + val;
        } else if (s.optional) {
            row += "  = (optional)";
        }
        if (!s.conditionally_active) {
            row += "  [inactive - kept]";
        }
        const std::wstring w = utf8_to_wide(row);
        const LRESULT idx = ::SendMessageW(insp_inputs_list_, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str()));
        if (idx != LB_ERR) {
            // Store non-negative index into projected_rows_ (strictly bounds-checked on LBN_SELCHANGE).
            ::SendMessageW(insp_inputs_list_, LB_SETITEMDATA, static_cast<WPARAM>(idx), static_cast<LPARAM>(i));
            if (s.input_id == selected_input_id_) {
                sel_idx = static_cast<int>(idx);
            }
        }
    }

    if (sel_idx >= 0) {
        ::SendMessageW(insp_inputs_list_, LB_SETCURSEL, static_cast<WPARAM>(sel_idx), 0);
    }
    ::SendMessageW(insp_inputs_list_, WM_SETREDRAW, TRUE, 0);
    ::InvalidateRect(insp_inputs_list_, nullptr, TRUE);
}

void AuthoringPanel::populate_inspector_editor_for_selected_slot(bool preserve_focused_edit) {
    ScopedBoolGuard guard(suppress_control_events_);
    dropdown_nav_dir_ = 0;

    auto hide_all_editors = [&]() {
        show_ctrl(insp_num_edit_, false);
        show_ctrl(insp_num_dec_btn_, false);
        show_ctrl(insp_num_inc_btn_, false);
        show_ctrl(insp_num_slider_, false);
        show_ctrl(insp_text_single_, false);
        show_ctrl(insp_text_multi_, false);
        show_ctrl(insp_dropdown_, false);
        show_ctrl(insp_path_edit_, false);
        show_ctrl(insp_path_browse_btn_, false);
        show_ctrl(insp_color_swatch_, false);
        show_ctrl(insp_color_mode_, false);
        show_ctrl(insp_color_hex_, false);
        show_ctrl(insp_color_pick_btn_, false);
    };

    const NodeSelectedInputState* slot =
        (selected_input_.has_value() && selected_input_->input_id == selected_input_id_)
            ? &(*selected_input_)
            : nullptr;

    if (!slot) {
        hide_all_editors();
        editor_bound_node_id_.clear();
        editor_bound_input_id_ = -1;
        dropdown_combo_items_.clear();
        dropdown_last_valid_combo_idx_ = -1;

        const SchemaCatalog* cat_ptr = active_catalog();
        std::string empty_slot_msg;
        if (selected_node_id_.empty()) {
            empty_slot_msg = "Select a node to inspect its inputs.";
        } else if (selected_input_id_ >= 0 && force_inspector_resync_) {
            empty_slot_msg = "Loading selected input...";
        } else if (!cat_ptr || cat_ptr->empty()) {
            empty_slot_msg = "Waiting for node catalog...";
        } else if (cat_ptr->availability(selected_node_schema_id_) == NodeAvailability::Unknown) {
            empty_slot_msg = "Unknown node schema (preserved losslessly on save).";
        } else {
            empty_slot_msg = "Selected node has no schema inputs.";
        }
        set_window_utf8(insp_slot_label_, empty_slot_msg);
        set_window_utf8(insp_hint_label_, "");
        enable_ctrl(insp_apply_btn_, false);
        enable_ctrl(insp_clear_btn_, false);
        enable_ctrl(insp_reset_btn_, false);
        update_inspector_connection_controls();
        return;
    }

    const SchemaCatalog* cat_ptr = active_catalog();
    const InputSchema* schema_inp = resolve_bound_input_schema(
        cat_ptr, slot->input_id, slot->schema_index, slot->has_schema
    );

    editor_bound_node_id_ = selected_node_id_;
    editor_bound_input_id_ = slot->input_id;

    std::string title = "#" + std::to_string(slot->input_id) + "  " + slot->label + "  (" + slot->raw_kind + ")";
    if (slot->is_connected) {
        title += "  [Driven by edge]";
    } else if (!slot->conditionally_active) {
        title += "  [Inactive condition - value preserved]";
    } else if (slot->condition_state == InputConditionState::RuntimeUnknown) {
        title += "  [Dynamic condition]";
    }
    set_window_utf8(insp_slot_label_, title);

    const bool can_edit_val = !synced_read_only_ && slot->editable && (schema_inp != nullptr);
    const HWND focused = ::GetFocus();

    hide_all_editors();

    switch (slot->kind) {
        case InputEditorKind::Number:
        case InputEditorKind::Slider:
        case InputEditorKind::VideoSeek: {
            if (!schema_inp) break;
            show_ctrl(insp_num_edit_, true);
            show_ctrl(insp_num_dec_btn_, true);
            show_ctrl(insp_num_inc_btn_, true);
            enable_ctrl(insp_num_edit_, can_edit_val);
            enable_ctrl(insp_num_dec_btn_, can_edit_val);
            enable_ctrl(insp_num_inc_btn_, can_edit_val);

            std::string hint;
            if (schema_inp->min_value.has_value() || schema_inp->max_value.has_value()) {
                hint += "Range: [" + (schema_inp->min_value.has_value() ? format_js_number(*schema_inp->min_value) : "-inf")
                    + " .. " + (schema_inp->max_value.has_value() ? format_js_number(*schema_inp->max_value) : "+inf") + "]";
            }
            if (!hint.empty()) hint += "   ";
            hint += "Step: " + format_js_number(schema_inp->controls_step);
            if (!schema_inp->unit.empty()) hint += " " + schema_inp->unit;
            set_window_utf8(insp_hint_label_, hint);

            std::string num_str;
            double cur_val = schema_inp->min_value.value_or(0.0);
            if (slot->has_effective_value && slot->effective_value.is_number()) {
                cur_val = slot->effective_value.as_number();
                num_str = slot->display_value;
                if (!schema_inp->unit.empty() && num_str.size() > schema_inp->unit.size()
                    && num_str.compare(num_str.size() - schema_inp->unit.size(), schema_inp->unit.size(), schema_inp->unit) == 0) {
                    num_str.erase(num_str.size() - schema_inp->unit.size());
                }
            }
            if (!(preserve_focused_edit && focused == insp_num_edit_)) {
                set_window_utf8(insp_num_edit_, num_str);
            }

            const bool show_slider = schema_inp->min_value.has_value() && schema_inp->max_value.has_value()
                && (*schema_inp->max_value > *schema_inp->min_value)
                && (slot->kind == InputEditorKind::Slider || (*schema_inp->max_value - *schema_inp->min_value) <= 100000.0);
            show_ctrl(insp_num_slider_, show_slider);
            enable_ctrl(insp_num_slider_, can_edit_val);
            if (show_slider) {
                SCROLLINFO si{};
                si.cbSize = sizeof(si);
                si.fMask = SIF_POS;
                si.nPos = value_to_slider_pos(*schema_inp, cur_val);
                ::SetScrollInfo(insp_num_slider_, SB_CTL, &si, TRUE);
            }
            break;
        }
        case InputEditorKind::Text: {
            if (!schema_inp) break;
            HWND target_edit = schema_inp->multiline ? insp_text_multi_ : insp_text_single_;
            show_ctrl(target_edit, true);
            enable_ctrl(target_edit, can_edit_val);

            std::string hint = schema_inp->multiline ? "Multiline Unicode text" : "Unicode text (Enter to apply)";
            if (schema_inp->min_length.has_value() && *schema_inp->min_length > 0) {
                hint += "  min=" + std::to_string(*schema_inp->min_length);
            }
            if (schema_inp->max_length.has_value()) {
                hint += "  max=" + std::to_string(*schema_inp->max_length);
            }
            set_window_utf8(insp_hint_label_, hint);

            std::string cur_text;
            if (slot->has_effective_value && slot->effective_value.is_string()) {
                cur_text = slot->effective_value.as_string();
            }
            if (!(preserve_focused_edit && focused == target_edit)) {
                set_window_utf8(target_edit, cur_text);
            }
            break;
        }
        case InputEditorKind::Dropdown: {
            if (!schema_inp) break;
            show_ctrl(insp_dropdown_, true);
            enable_ctrl(insp_dropdown_, can_edit_val);

            ::SendMessageW(insp_dropdown_, CB_RESETCONTENT, 0, 0);
            dropdown_combo_items_.clear();
            dropdown_last_valid_combo_idx_ = -1;

            const bool has_labeled_groups = std::any_of(
                schema_inp->dropdown_groups.begin(),
                schema_inp->dropdown_groups.end(),
                [](const DropdownGroup& g) { return !g.label.empty(); }
            );
            auto find_group_starting_at = [&](const JsonValue& opt_val) noexcept -> const DropdownGroup* {
                for (const auto& g : schema_inp->dropdown_groups) {
                    if (g.start_at == opt_val) return &g;
                }
                return nullptr;
            };

            const DropdownGroup* pending_group = nullptr;
            int cur_combo_idx = -1;
            const DropdownOption* selected_opt_ptr = nullptr;
            bool emitted_any_group_row = false;

            for (size_t i = 0; i < schema_inp->options.size(); ++i) {
                const DropdownOption& opt = schema_inp->options[i];
                if (const DropdownGroup* g = find_group_starting_at(opt.value)) {
                    pending_group = g;
                }

                const bool active = (i < slot->option_active.size()) ? slot->option_active[i] : true;
                const bool matches_cur = slot->has_effective_value && (opt.value == slot->effective_value);
                if (!active && !matches_cur) continue;

                // Emit a non-selectable heading / divider only when at least one option in the group is visible.
                if (pending_group != nullptr) {
                    if (!pending_group->label.empty() || !dropdown_combo_items_.empty()) {
                        const std::string hdr_text = !pending_group->label.empty()
                            ? ("\xE2\x94\x80\xE2\x94\x80 " + pending_group->label + " \xE2\x94\x80\xE2\x94\x80")
                            : std::string("\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80\xE2\x94\x80");
                        const std::wstring whdr = utf8_to_wide(hdr_text);
                        const int hidx = static_cast<int>(::SendMessageW(
                            insp_dropdown_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(whdr.c_str())
                        ));
                        if (hidx != CB_ERR) {
                            const size_t item_pos = dropdown_combo_items_.size();
                            dropdown_combo_items_.push_back(DropdownComboItem{false, 0u});
                            ::SendMessageW(
                                insp_dropdown_, CB_SETITEMDATA,
                                static_cast<WPARAM>(hidx), static_cast<LPARAM>(item_pos)
                            );
                            emitted_any_group_row = true;
                        }
                    }
                    pending_group = nullptr;
                }

                std::string label = has_labeled_groups ? ("  " + opt.label) : opt.label;
                if (!active) label += " (inactive)";
                const std::wstring w = utf8_to_wide(label);
                const int idx = static_cast<int>(::SendMessageW(
                    insp_dropdown_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str())
                ));
                if (idx != CB_ERR) {
                    const size_t item_pos = dropdown_combo_items_.size();
                    dropdown_combo_items_.push_back(DropdownComboItem{true, i});
                    ::SendMessageW(
                        insp_dropdown_, CB_SETITEMDATA,
                        static_cast<WPARAM>(idx), static_cast<LPARAM>(item_pos)
                    );
                    if (matches_cur) {
                        cur_combo_idx = idx;
                        selected_opt_ptr = &opt;
                    }
                }
            }

            dropdown_last_valid_combo_idx_ = cur_combo_idx;
            if (cur_combo_idx >= 0) {
                ::SendMessageW(insp_dropdown_, CB_SETCURSEL, static_cast<WPARAM>(cur_combo_idx), 0);
            }

            if (selected_opt_ptr && !selected_opt_ptr->description.empty()) {
                std::string flat = selected_opt_ptr->description;
                for (char& ch : flat) {
                    if (ch == '\r' || ch == '\n') ch = ' ';
                }
                if (flat.size() > 110) flat = flat.substr(0, 107) + "...";
                set_window_utf8(insp_hint_label_, flat);
            } else if (emitted_any_group_row) {
                set_window_utf8(insp_hint_label_, "Select option (group headings are non-selectable)");
            } else {
                set_window_utf8(insp_hint_label_, "Select option (retains exact string/number schema value)");
            }
            break;
        }
        case InputEditorKind::File:
        case InputEditorKind::Directory: {
            if (!schema_inp) break;
            show_ctrl(insp_path_edit_, true);
            show_ctrl(insp_path_browse_btn_, true);
            enable_ctrl(insp_path_edit_, can_edit_val);
            enable_ctrl(insp_path_browse_btn_, can_edit_val);

            std::string hint = (slot->kind == InputEditorKind::File)
                ? "Unicode file path"
                : "Unicode directory path";
            if (!schema_inp->filetypes.empty()) {
                hint += " (";
                for (size_t i = 0; i < schema_inp->filetypes.size() && i < 6; ++i) {
                    if (i > 0) hint += ", ";
                    hint += schema_inp->filetypes[i];
                }
                if (schema_inp->filetypes.size() > 6) hint += ", ...";
                hint += ")";
            }
            set_window_utf8(insp_hint_label_, hint);

            std::string path_str;
            if (slot->has_effective_value && slot->effective_value.is_string()) {
                path_str = slot->effective_value.as_string();
            }
            if (!(preserve_focused_edit && focused == insp_path_edit_)) {
                set_window_utf8(insp_path_edit_, path_str);
            }
            break;
        }
        case InputEditorKind::Color: {
            if (!schema_inp) break;
            show_ctrl(insp_color_swatch_, true);
            show_ctrl(insp_color_mode_, true);
            show_ctrl(insp_color_hex_, true);
            show_ctrl(insp_color_pick_btn_, true);
            enable_ctrl(insp_color_mode_, can_edit_val);
            enable_ctrl(insp_color_hex_, can_edit_val);
            enable_ctrl(insp_color_pick_btn_, can_edit_val);

            ColorValue col{};
            if (slot->has_effective_value && slot->effective_value.is_string()) {
                if (const auto parsed = ColorValue::from_color_json_string(slot->effective_value.as_string());
                    parsed.has_value()) {
                    col = *parsed;
                }
            }
            update_color_swatch_brush(col);

            ::SendMessageW(insp_color_mode_, CB_RESETCONTENT, 0, 0);
            color_mode_kinds_.clear();
            auto maybe_add_mode = [&](int ch, ColorKind ck, const wchar_t* lbl) {
                if (!schema_inp->color_channels.empty()
                    && std::find(schema_inp->color_channels.begin(), schema_inp->color_channels.end(), ch)
                        == schema_inp->color_channels.end()) {
                    return;
                }
                const int idx = static_cast<int>(::SendMessageW(
                    insp_color_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl)
                ));
                if (idx != CB_ERR) {
                    color_mode_kinds_.push_back(ck);
                    if (col.kind == ck) {
                        ::SendMessageW(insp_color_mode_, CB_SETCURSEL, static_cast<WPARAM>(idx), 0);
                    }
                }
            };
            maybe_add_mode(1, ColorKind::Grayscale, L"Grayscale");
            maybe_add_mode(3, ColorKind::Rgb, L"RGB");
            maybe_add_mode(4, ColorKind::Rgba, L"RGBA");
            if (::SendMessageW(insp_color_mode_, CB_GETCURSEL, 0, 0) == CB_ERR && !color_mode_kinds_.empty()) {
                ::SendMessageW(insp_color_mode_, CB_SETCURSEL, 0, 0);
            }

            if (!(preserve_focused_edit && focused == insp_color_hex_)) {
                set_window_utf8(insp_color_hex_, col.to_hex_string());
            }
            set_window_utf8(insp_hint_label_, "Hex (#RRGGBB or #RRGGBBAA) or click Pick...");
            break;
        }
        case InputEditorKind::Generic:
        case InputEditorKind::StaticValue: {
            set_window_utf8(
                insp_hint_label_,
                slot->has_handle
                    ? "Connect an upstream output handle below or drag on the canvas."
                    : "Static schema value (not directly editable)."
            );
            break;
        }
    }

    const bool has_apply_button = can_edit_val && slot->value_editable_kind
        && slot->kind != InputEditorKind::Dropdown;
    const bool can_clear = can_edit_val && slot->value_editable_kind && (
        slot->optional
        || slot->kind == InputEditorKind::File
        || slot->kind == InputEditorKind::Directory
        || (slot->kind == InputEditorKind::Text && schema_inp != nullptr
            && !schema_inp->allow_empty_string && schema_inp->min_length.value_or(0) == 0)
    );
    const bool can_reset = can_edit_val && slot->value_editable_kind;

    enable_ctrl(insp_apply_btn_, has_apply_button);
    enable_ctrl(insp_clear_btn_, can_clear);
    enable_ctrl(insp_reset_btn_, can_reset);

    update_inspector_connection_controls();
}

void AuthoringPanel::update_inspector_connection_controls() {
    ScopedBoolGuard guard(suppress_control_events_);

    const NodeSelectedInputState* slot =
        (selected_input_.has_value() && selected_input_->input_id == selected_input_id_)
            ? &(*selected_input_)
            : nullptr;

    ::SendMessageW(insp_conn_combo_, CB_RESETCONTENT, 0, 0);
    if (!slot || !slot->has_handle) {
        set_window_utf8(insp_conn_label_, "Port Connection: (no input handle)");
        enable_ctrl(insp_conn_combo_, false);
        enable_ctrl(insp_conn_apply_btn_, false);
        enable_ctrl(insp_conn_disc_btn_, false);
        set_window_utf8(insp_conn_apply_btn_, "Connect");
        return;
    }

    if (slot->is_connected) {
        set_window_utf8(
            insp_conn_label_,
            "Port Connection: Connected (output #" + std::to_string(slot->connected_source_output_id) + ")"
        );
        set_window_utf8(insp_conn_apply_btn_, "Rewire");
    } else {
        set_window_utf8(insp_conn_label_, "Port Connection: Not connected");
        set_window_utf8(insp_conn_apply_btn_, "Connect");
    }

    int cur_sel = -1;
    for (size_t i = 0; i < connectable_sources_.size(); ++i) {
        const auto& opt = connectable_sources_[i];
        const std::wstring w = utf8_to_wide(opt.label);
        const int idx = static_cast<int>(::SendMessageW(
            insp_conn_combo_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(w.c_str())
        ));
        if (idx != CB_ERR && slot->is_connected
            && opt.node_id == slot->connected_source_node_id
            && opt.output_id == slot->connected_source_output_id) {
            cur_sel = idx;
        }
    }
    if (cur_sel < 0 && !connectable_sources_.empty()) {
        cur_sel = 0;
    }
    if (cur_sel >= 0) {
        ::SendMessageW(insp_conn_combo_, CB_SETCURSEL, static_cast<WPARAM>(cur_sel), 0);
    }

    const bool editable = !synced_read_only_ && !selected_node_locked_;
    enable_ctrl(insp_conn_combo_, editable && !connectable_sources_.empty());
    enable_ctrl(insp_conn_apply_btn_, editable && !connectable_sources_.empty());
    enable_ctrl(insp_conn_disc_btn_, editable && slot->is_connected);
}

void AuthoringPanel::update_inspector_action_buttons() {
    const bool has_node = !selected_node_id_.empty();
    const bool editable = !synced_read_only_;
    enable_ctrl(insp_add_btn_, editable);
    enable_ctrl(insp_lock_btn_, editable && has_node);
    set_window_utf8(insp_lock_btn_, selected_node_locked_ ? "Unlock" : "Lock");
    enable_ctrl(insp_delete_btn_, editable && has_node && !selected_node_locked_);
    enable_ctrl(insp_undo_btn_, editable && synced_can_undo_);
    enable_ctrl(insp_redo_btn_, editable && synced_can_redo_);
    enable_ctrl(insp_save_btn_, editable && synced_is_dirty_);
}

void AuthoringPanel::set_inspector_feedback(const std::string& text, bool is_error) {
    set_window_utf8(insp_feedback_label_, is_error ? ("Error: " + text) : text);
}

void AuthoringPanel::update_color_swatch_brush(const ColorValue& color) {
    auto to_byte = [](double v) noexcept -> BYTE {
        return static_cast<BYTE>(std::clamp(std::floor(v * 255.0 + 0.5), 0.0, 255.0));
    };
    const BYTE r = to_byte(color.values[0]);
    const BYTE g = (color.kind == ColorKind::Grayscale) ? r : to_byte(color.values[1]);
    const BYTE b = (color.kind == ColorKind::Grayscale) ? r : to_byte(color.values[2]);
    color_swatch_rgb_ = RGB(r, g, b);
    if (color_swatch_brush_) {
        ::DeleteObject(color_swatch_brush_);
    }
    color_swatch_brush_ = ::CreateSolidBrush(color_swatch_rgb_);
    if (insp_color_swatch_) {
        ::InvalidateRect(insp_color_swatch_, nullptr, TRUE);
    }
}

// ---------------------------------------------------------------------------
// Inspector Edit Commits (always validate & emit typed AuthoringActions)
// ---------------------------------------------------------------------------

void AuthoringPanel::commit_inspector_number_text(bool step_delta, int step_sign) {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat,
        target_input_id,
        selected_input_.has_value() ? selected_input_->schema_index : 0u,
        selected_input_.has_value() && selected_input_->input_id == target_input_id && selected_input_->has_schema
    );
    if (!inp) return;

    const std::string text = get_window_utf8(insp_num_edit_);
    if (!step_delta && text.empty() && inp->optional) {
        commit_inspector_clear();
        return;
    }

    auto parsed = parse_number_input_text(*inp, text, true);
    if (!parsed.has_value()) {
        if (step_delta) {
            parsed = inp->has_default && inp->default_value.is_number()
                ? inp->default_value.as_number()
                : inp->min_value.value_or(0.0);
        } else {
            set_inspector_feedback("Enter a valid finite number.", true);
            return;
        }
    }

    double val = *parsed;
    if (step_delta) {
        val = clamp_number_for_input(*inp, val + static_cast<double>(step_sign) * inp->controls_step);
    }

    const InputValueValidation chk = validate_and_canonicalize_input_value(*inp, JsonValue(val));
    if (!chk.ok) {
        set_inspector_feedback(chk.error, true);
        return;
    }

    set_inspector_feedback("Updated " + inp->label + ".");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_set_node_input(target_node_id, target_input_id, chk.canonical_value);
    queue_action(std::move(act));
}

void AuthoringPanel::commit_inspector_slider_pos(int track_pos, bool end_session) {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat,
        target_input_id,
        selected_input_.has_value() ? selected_input_->schema_index : 0u,
        selected_input_.has_value() && selected_input_->input_id == target_input_id && selected_input_->has_schema
    );
    if (!inp) return;

    if (active_slider_coalesce_id_ == 0) {
        active_slider_coalesce_id_ = next_coalesce_id_++;
    }
    const uint64_t cid = active_slider_coalesce_id_;
    if (end_session) {
        active_slider_coalesce_id_ = 0;
    }

    const double val = slider_pos_to_value(*inp, track_pos);
    const InputValueValidation chk = validate_and_canonicalize_input_value(*inp, JsonValue(val));
    if (!chk.ok) {
        set_inspector_feedback(chk.error, true);
        return;
    }

    {
        ScopedBoolGuard guard(suppress_control_events_);
        set_window_utf8(insp_num_edit_, format_number_for_input(*inp, chk.canonical_value.as_number()));
    }

    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_set_node_input(target_node_id, target_input_id, chk.canonical_value, cid);
    queue_action(std::move(act));
}

void AuthoringPanel::commit_inspector_text() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat,
        target_input_id,
        selected_input_.has_value() ? selected_input_->schema_index : 0u,
        selected_input_.has_value() && selected_input_->input_id == target_input_id && selected_input_->has_schema
    );
    if (!inp) return;

    HWND edit_hwnd = inp->multiline ? insp_text_multi_ : insp_text_single_;
    const std::string text = get_window_utf8(edit_hwnd);
    const std::optional<JsonValue> proposed = (text.empty() && !inp->allow_empty_string && inp->min_length.value_or(0) == 0)
        ? std::nullopt
        : std::optional<JsonValue>(JsonValue(text));

    const InputValueValidation chk = validate_and_canonicalize_input_value(*inp, proposed);
    if (!chk.ok) {
        set_inspector_feedback(chk.error, true);
        return;
    }

    set_inspector_feedback("Updated " + inp->label + ".");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = chk.clear_value
        ? AuthoringEdit::make_clear_node_input(target_node_id, target_input_id)
        : AuthoringEdit::make_set_node_input(target_node_id, target_input_id, chk.canonical_value);
    queue_action(std::move(act));
}

void AuthoringPanel::commit_inspector_dropdown() {
    const int nav_dir = dropdown_nav_dir_;
    dropdown_nav_dir_ = 0;

    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const int combo_sel = static_cast<int>(::SendMessageW(insp_dropdown_, CB_GETCURSEL, 0, 0));
    if (combo_sel == CB_ERR || combo_sel < 0) return;

    const LRESULT raw_data = ::SendMessageW(insp_dropdown_, CB_GETITEMDATA, static_cast<WPARAM>(combo_sel), 0);
    if (raw_data == CB_ERR || raw_data < 0) return;
    size_t item_idx = static_cast<size_t>(raw_data);
    if (item_idx >= dropdown_combo_items_.size()) return;

    int target_combo_idx = combo_sel;
    if (!dropdown_combo_items_[item_idx].is_selectable) {
        // Non-selectable group headings / dividers must never become committed values.
        int resolved_idx = -1;
        if (nav_dir != 0) {
            const int count = static_cast<int>(::SendMessageW(insp_dropdown_, CB_GETCOUNT, 0, 0));
            for (int probe = combo_sel + nav_dir; probe >= 0 && probe < count; probe += nav_dir) {
                const LRESULT pdata = ::SendMessageW(insp_dropdown_, CB_GETITEMDATA, static_cast<WPARAM>(probe), 0);
                if (pdata != CB_ERR && pdata >= 0
                    && static_cast<size_t>(pdata) < dropdown_combo_items_.size()
                    && dropdown_combo_items_[static_cast<size_t>(pdata)].is_selectable) {
                    resolved_idx = probe;
                    break;
                }
            }
        }
        if (resolved_idx < 0) {
            ScopedBoolGuard guard(suppress_control_events_);
            ::SendMessageW(
                insp_dropdown_, CB_SETCURSEL,
                static_cast<WPARAM>(dropdown_last_valid_combo_idx_), 0
            );
            return;
        }
        {
            ScopedBoolGuard guard(suppress_control_events_);
            ::SendMessageW(insp_dropdown_, CB_SETCURSEL, static_cast<WPARAM>(resolved_idx), 0);
        }
        if (resolved_idx == dropdown_last_valid_combo_idx_) {
            return;
        }
        target_combo_idx = resolved_idx;
        const LRESULT rdata = ::SendMessageW(insp_dropdown_, CB_GETITEMDATA, static_cast<WPARAM>(resolved_idx), 0);
        if (rdata == CB_ERR || rdata < 0 || static_cast<size_t>(rdata) >= dropdown_combo_items_.size()) {
            return;
        }
        item_idx = static_cast<size_t>(rdata);
        if (!dropdown_combo_items_[item_idx].is_selectable) return;
    }

    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat,
        target_input_id,
        selected_input_.has_value() ? selected_input_->schema_index : 0u,
        selected_input_.has_value() && selected_input_->input_id == target_input_id && selected_input_->has_schema
    );
    if (!inp) return;

    const auto opt_val = dropdown_option_value_at(*inp, dropdown_combo_items_[item_idx].option_index);
    if (!opt_val.has_value()) return;

    dropdown_last_valid_combo_idx_ = target_combo_idx;
    set_inspector_feedback("Updated " + inp->label + ".");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_set_node_input(target_node_id, target_input_id, *opt_val);
    queue_action(std::move(act));
}

bool AuthoringPanel::commit_inspector_path_text() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return false;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat,
        target_input_id,
        selected_input_.has_value() ? selected_input_->schema_index : 0u,
        selected_input_.has_value() && selected_input_->input_id == target_input_id && selected_input_->has_schema
    );
    if (!inp) return false;

    const std::string path_str = get_window_utf8(insp_path_edit_);
    const std::optional<JsonValue> proposed = path_str.empty()
        ? std::nullopt
        : std::optional<JsonValue>(JsonValue(path_str));
    const InputValueValidation chk = validate_and_canonicalize_input_value(*inp, proposed);
    if (!chk.ok) {
        set_inspector_feedback(chk.error, true);
        return false;
    }

    set_inspector_feedback("Updated " + inp->label + ".");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = chk.clear_value
        ? AuthoringEdit::make_clear_node_input(target_node_id, target_input_id)
        : AuthoringEdit::make_set_node_input(target_node_id, target_input_id, chk.canonical_value);
    queue_action(std::move(act));
    return true;
}

void AuthoringPanel::browse_inspector_file_or_directory() {
    if (!inspector_hwnd_ || in_modal_dialog_) return;
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    if (!selected_input_ || selected_input_->input_id != editor_bound_input_id_ || !selected_input_->editable) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat, target_input_id, selected_input_->schema_index, selected_input_->has_schema
    );
    if (!inp) return;

    const bool is_directory = (classify_input_kind(inp->kind) == InputEditorKind::Directory);
    const std::string input_key = selected_node_schema_id_.empty()
        ? std::string{}
        : (selected_node_schema_id_ + "-" + std::to_string(target_input_id));
    const std::string cur_path = get_window_utf8(insp_path_edit_);
    std::string initial_dir;
    if (cur_path.empty() && !input_key.empty() && lookup_input_directory_) {
        initial_dir = lookup_input_directory_(input_key);
    }

    OpenDialogResult picked;
    {
        ScopedBoolGuard modal(in_modal_dialog_);
        picked = browse_node_input_path(
            inspector_hwnd_, *inp, cur_path, initial_dir, open_dialog_session_
        );
    }

    if (!inspector_hwnd_ || !::IsWindow(inspector_hwnd_) || synced_read_only_ || selected_node_locked_
        || editor_bound_node_id_ != target_node_id || editor_bound_input_id_ != target_input_id
        || !selected_input_ || !selected_input_->editable) return;
    if (!picked.error.empty()) {
        set_inspector_feedback(picked.error, true);
        return;
    }
    if (picked.path.empty()) return;
    const auto selected = wide_to_utf8(picked.path.native());
    if (selected.empty()) return;
    {
        ScopedBoolGuard guard(suppress_control_events_);
        set_window_utf8(insp_path_edit_, selected);
    }
    if (commit_inspector_path_text() && !input_key.empty() && remember_input_directory_) {
        remember_input_directory_(input_key, is_directory ? selected : std::string(parent_directory_path(selected, 1)));
    }
}

void AuthoringPanel::commit_inspector_color_fields() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    const SchemaCatalog* cat = active_catalog();
    const InputSchema* inp = resolve_bound_input_schema(
        cat,
        target_input_id,
        selected_input_.has_value() ? selected_input_->schema_index : 0u,
        selected_input_.has_value() && selected_input_->input_id == target_input_id && selected_input_->has_schema
    );
    if (!inp) return;

    ColorKind target_kind = ColorKind::Rgb;
    const int mode_sel = static_cast<int>(::SendMessageW(insp_color_mode_, CB_GETCURSEL, 0, 0));
    if (mode_sel >= 0 && static_cast<size_t>(mode_sel) < color_mode_kinds_.size()) {
        target_kind = color_mode_kinds_[static_cast<size_t>(mode_sel)];
    }

    const std::string hex_str = get_window_utf8(insp_color_hex_);
    const auto parsed = ColorValue::from_hex_string(hex_str, target_kind);
    if (!parsed.has_value()) {
        set_inspector_feedback("Invalid color hex. Use #RRGGBB or #RRGGBBAA.", true);
        return;
    }

    const std::string color_json = parsed->to_color_json_string();
    const InputValueValidation chk = validate_and_canonicalize_input_value(*inp, JsonValue(color_json));
    if (!chk.ok) {
        set_inspector_feedback(chk.error, true);
        return;
    }

    update_color_swatch_brush(*parsed);
    {
        ScopedBoolGuard guard(suppress_control_events_);
        set_window_utf8(insp_color_hex_, parsed->to_hex_string());
    }
    set_inspector_feedback("Updated " + inp->label + " (" + parsed->to_hex_string() + ").");

    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_set_node_input(target_node_id, target_input_id, chk.canonical_value);
    queue_action(std::move(act));
}

void AuthoringPanel::pick_inspector_color_dialog() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;

    ColorKind target_kind = ColorKind::Rgb;
    const int mode_sel = static_cast<int>(::SendMessageW(insp_color_mode_, CB_GETCURSEL, 0, 0));
    if (mode_sel >= 0 && static_cast<size_t>(mode_sel) < color_mode_kinds_.size()) {
        target_kind = color_mode_kinds_[static_cast<size_t>(mode_sel)];
    }

    // Preserve existing alpha channel when picking an RGBA color via ChooseColorW.
    double prev_alpha = 1.0;
    if (const auto existing = ColorValue::from_hex_string(get_window_utf8(insp_color_hex_), target_kind);
        existing.has_value() && target_kind == ColorKind::Rgba) {
        prev_alpha = existing->values[3];
    }

    CHOOSECOLORW cc{};
    cc.lStructSize = sizeof(cc);
    cc.hwndOwner = inspector_hwnd_;
    cc.rgbResult = color_swatch_rgb_;
    cc.lpCustColors = custom_colors_;
    cc.Flags = CC_FULLOPEN | CC_RGBINIT;

    BOOL ok = FALSE;
    {
        ScopedBoolGuard modal(in_modal_dialog_);
        ok = ::ChooseColorW(&cc);
    }
    if (!ok || editor_bound_node_id_ != target_node_id || editor_bound_input_id_ != target_input_id) {
        return;
    }

    ColorValue col{};
    col.kind = ColorKind::Rgba;
    col.values[0] = static_cast<double>(GetRValue(cc.rgbResult)) / 255.0;
    col.values[1] = static_cast<double>(GetGValue(cc.rgbResult)) / 255.0;
    col.values[2] = static_cast<double>(GetBValue(cc.rgbResult)) / 255.0;
    col.values[3] = prev_alpha;
    col = col.converted_to(target_kind);

    {
        ScopedBoolGuard guard(suppress_control_events_);
        set_window_utf8(insp_color_hex_, col.to_hex_string());
    }
    commit_inspector_color_fields();
}

void AuthoringPanel::commit_inspector_clear() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    set_inspector_feedback("Cleared input value.");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_clear_node_input(target_node_id, target_input_id);
    queue_action(std::move(act));
}

void AuthoringPanel::commit_inspector_reset() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    set_inspector_feedback("Reset input to schema default.");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_reset_node_input(target_node_id, target_input_id);
    queue_action(std::move(act));
}

void AuthoringPanel::commit_inspector_connect() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    if (sources_synced_node_id_ != editor_bound_node_id_
        || sources_synced_input_id_ != editor_bound_input_id_) {
        return;
    }
    const int sel = static_cast<int>(::SendMessageW(insp_conn_combo_, CB_GETCURSEL, 0, 0));
    if (sel < 0 || static_cast<size_t>(sel) >= connectable_sources_.size()) return;
    const auto& src = connectable_sources_[static_cast<size_t>(sel)];

    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_connect_ports(
        src.node_id, src.output_id, editor_bound_node_id_, editor_bound_input_id_
    );
    set_inspector_feedback(src.would_rewire ? "Rewired input port." : "Connected input port.");
    queue_action(std::move(act));
}

void AuthoringPanel::commit_inspector_disconnect() {
    if (editor_bound_node_id_.empty() || editor_bound_input_id_ < 0) return;
    const std::string target_node_id = editor_bound_node_id_;
    const int target_input_id = editor_bound_input_id_;
    set_inspector_feedback("Disconnected input port.");
    AuthoringAction act;
    act.kind = AuthoringAction::Kind::ApplyEdit;
    act.edit = AuthoringEdit::make_disconnect_input(target_node_id, target_input_id);
    queue_action(std::move(act));
}

LRESULT CALLBACK AuthoringPanel::inspector_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    AuthoringPanel* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<AuthoringPanel*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<AuthoringPanel*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->inspector_wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT AuthoringPanel::inspector_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_GETMINMAXINFO: {
            auto* mmi = reinterpret_cast<MINMAXINFO*>(lparam);
            mmi->ptMinTrackSize.x = dpi_px(350, inspector_dpi_);
            mmi->ptMinTrackSize.y = dpi_px(460, inspector_dpi_);
            return 0;
        }
        case WM_SIZE:
            layout_inspector();
            return 0;
        case WM_DPICHANGED: {
            inspector_dpi_ = HIWORD(wparam);
            const auto* suggested = reinterpret_cast<const RECT*>(lparam);
            if (suggested) {
                ::SetWindowPos(
                    hwnd, nullptr,
                    suggested->left, suggested->top,
                    suggested->right - suggested->left,
                    suggested->bottom - suggested->top,
                    SWP_NOZORDER | SWP_NOACTIVATE
                );
            }
            update_inspector_font_and_layout();
            return 0;
        }
        case WM_CTLCOLORSTATIC: {
            if (reinterpret_cast<HWND>(lparam) == insp_color_swatch_ && color_swatch_brush_) {
                return reinterpret_cast<LRESULT>(color_swatch_brush_);
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_HSCROLL: {
            if (suppress_control_events_ || reinterpret_cast<HWND>(lparam) != insp_num_slider_) {
                return 0;
            }
            SCROLLINFO si{};
            si.cbSize = sizeof(si);
            si.fMask = SIF_ALL;
            if (!::GetScrollInfo(insp_num_slider_, SB_CTL, &si)) return 0;

            int pos = si.nPos;
            const int req = LOWORD(wparam);
            bool end_session = false;
            switch (req) {
                case SB_LINELEFT:      pos -= 10; break;
                case SB_LINERIGHT:     pos += 10; break;
                case SB_PAGELEFT:      pos -= 50; break;
                case SB_PAGERIGHT:     pos += 50; break;
                case SB_THUMBTRACK:    pos = si.nTrackPos; break;
                case SB_THUMBPOSITION: pos = si.nTrackPos; end_session = true; break;
                case SB_ENDSCROLL:
                    active_slider_coalesce_id_ = 0;
                    return 0;
                default:
                    return 0;
            }
            pos = std::clamp(pos, 0, kSliderRangeMax);
            si.fMask = SIF_POS;
            si.nPos = pos;
            ::SetScrollInfo(insp_num_slider_, SB_CTL, &si, TRUE);
            commit_inspector_slider_pos(pos, end_session);
            return 0;
        }
        case WM_COMMAND: {
            if (suppress_control_events_) return 0;
            const int id = LOWORD(wparam);
            const int code = HIWORD(wparam);

            if (id == kIdInspAddBtn && code == BN_CLICKED) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::OpenPalette;
                queue_action(std::move(act));
                return 0;
            }
            if (id == kIdInspLockBtn && code == BN_CLICKED && !selected_node_id_.empty()) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::ApplyEdit;
                act.edit = AuthoringEdit::make_set_node_locked(selected_node_id_, !selected_node_locked_);
                queue_action(std::move(act));
                return 0;
            }
            if (id == kIdInspDeleteBtn && code == BN_CLICKED && !selected_node_id_.empty()) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::ApplyEdit;
                act.edit = AuthoringEdit::make_delete_nodes({selected_node_id_});
                queue_action(std::move(act));
                return 0;
            }
            if (id == kIdInspUndoBtn && code == BN_CLICKED) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Undo;
                queue_action(std::move(act));
                return 0;
            }
            if (id == kIdInspRedoBtn && code == BN_CLICKED) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Redo;
                queue_action(std::move(act));
                return 0;
            }
            if (id == kIdInspSaveBtn && code == BN_CLICKED) {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::Save;
                queue_action(std::move(act));
                return 0;
            }
            if (id == kIdInspShowInactive && code == BN_CLICKED) {
                show_inactive_inputs_ = (::SendMessageW(insp_show_inactive_chk_, BM_GETCHECK, 0, 0) == BST_CHECKED);
                force_inspector_resync_ = true;
                force_inspector_inputs_resync_ = true;
                if (owner_hwnd_ && notify_message_ != 0 && ::IsWindow(owner_hwnd_)) {
                    ::PostMessageW(owner_hwnd_, notify_message_, 0, 0);
                }
                return 0;
            }
            if (id == kIdInspInputsList && code == LBN_SELCHANGE) {
                const int sel = static_cast<int>(::SendMessageW(insp_inputs_list_, LB_GETCURSEL, 0, 0));
                if (sel != LB_ERR && sel >= 0) {
                    const LRESULT data = ::SendMessageW(insp_inputs_list_, LB_GETITEMDATA, static_cast<WPARAM>(sel), 0);
                    if (data != LB_ERR && data >= 0 && static_cast<size_t>(data) < projected_rows_.size()) {
                        const int next_input_id = projected_rows_[static_cast<size_t>(data)].input_id;
                        if (next_input_id != selected_input_id_) {
                            selected_input_id_ = next_input_id;
                            active_slider_coalesce_id_ = 0;
                            // Unbind editor controls until sync_state loads the newly selected input,
                            // ensuring no edit commit can ever target a different input_id.
                            selected_input_.reset();
                            editor_bound_input_id_ = -1;
                            dropdown_combo_items_.clear();
                            dropdown_last_valid_combo_idx_ = -1;
                            dropdown_nav_dir_ = 0;
                            connectable_sources_.clear();
                            sources_synced_once_ = false;
                            force_inspector_resync_ = true;
                            set_inspector_feedback("");
                            enable_ctrl(insp_apply_btn_, false);
                            enable_ctrl(insp_clear_btn_, false);
                            enable_ctrl(insp_reset_btn_, false);
                            enable_ctrl(insp_conn_apply_btn_, false);
                            enable_ctrl(insp_conn_disc_btn_, false);
                            if (owner_hwnd_ && notify_message_ != 0 && ::IsWindow(owner_hwnd_)) {
                                ::PostMessageW(owner_hwnd_, notify_message_, 0, 0);
                            }
                        }
                    }
                }
                return 0;
            }
            if (id == kIdInspNumDecBtn && code == BN_CLICKED) {
                commit_inspector_number_text(true, -1);
                return 0;
            }
            if (id == kIdInspNumIncBtn && code == BN_CLICKED) {
                commit_inspector_number_text(true, +1);
                return 0;
            }
            if (id == kIdInspDropdown && (code == CBN_DROPDOWN || code == CBN_CLOSEUP)) {
                dropdown_nav_dir_ = 0;
                return 0;
            }
            if (id == kIdInspDropdown && code == CBN_SELCHANGE) {
                commit_inspector_dropdown();
                return 0;
            }
            if (id == kIdInspPathBrowseBtn && code == BN_CLICKED) {
                browse_inspector_file_or_directory();
                return 0;
            }
            if (id == kIdInspColorMode && code == CBN_SELCHANGE) {
                commit_inspector_color_fields();
                return 0;
            }
            if (id == kIdInspColorPickBtn && code == BN_CLICKED) {
                pick_inspector_color_dialog();
                return 0;
            }
            if (id == kIdInspApplyBtn && code == BN_CLICKED) {
                if (selected_input_.has_value()
                    && selected_input_->input_id == editor_bound_input_id_
                    && !editor_bound_node_id_.empty()) {
                    switch (selected_input_->kind) {
                        case InputEditorKind::Number:
                        case InputEditorKind::Slider:
                        case InputEditorKind::VideoSeek:
                            commit_inspector_number_text(false, 0);
                            break;
                        case InputEditorKind::Text:
                            commit_inspector_text();
                            break;
                        case InputEditorKind::File:
                        case InputEditorKind::Directory:
                            commit_inspector_path_text();
                            break;
                        case InputEditorKind::Color:
                            commit_inspector_color_fields();
                            break;
                        default:
                            break;
                    }
                }
                return 0;
            }
            if (id == kIdInspClearBtn && code == BN_CLICKED) {
                commit_inspector_clear();
                return 0;
            }
            if (id == kIdInspResetBtn && code == BN_CLICKED) {
                commit_inspector_reset();
                return 0;
            }
            if (id == kIdInspConnApplyBtn && code == BN_CLICKED) {
                commit_inspector_connect();
                return 0;
            }
            if (id == kIdInspConnDiscBtn && code == BN_CLICKED) {
                commit_inspector_disconnect();
                return 0;
            }
            return 0;
        }
        case WM_CLOSE:
            hide_inspector(true);
            {
                AuthoringAction act;
                act.kind = AuthoringAction::Kind::DismissPanel;
                queue_action(std::move(act));
            }
            return 0;
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

} // namespace cn::app
