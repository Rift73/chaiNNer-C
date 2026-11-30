#pragma once

#include "core/node_card_state.hpp"

#include "authoring/graph_authoring.hpp"
#include "backend/execution_state.hpp"
#include "core/graph_store.hpp"
#include "core/frame_run.hpp"
#include "core/schema_catalog.hpp"
#include "core/settings.hpp"
#include "core/viewport.hpp"
#include "preview/preview_viewport.hpp"
#include "render/font_atlas.hpp"
#include "render/inline_node_fields.hpp"
#include "render/node_widget_resize.hpp"
#include "render/text_shaper.hpp"
#include "render/node_footer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cn::app {

inline constexpr float kTopBarHeight = 42.0f;
inline constexpr float kBottomBarHeight = 28.0f;
inline constexpr float kEdgeHitRadiusDip = 9.0f; // CustomEdge's 18-unit interaction stroke.

enum class ToolbarAction : uint8_t {
    None,
    New,
    Open,
    Example,
    Save,
    SaveAs,
    Run,
    PauseResume,
    Stop,
    Fit,
    DismissError,
};

enum class CanvasControlAction : uint8_t {
    None,
    ZoomIn,
    ZoomOut,
    Fit,
    ToggleInteraction,
    Export,
};

CanvasControlAction hit_test_canvas_controls(
    const preview::PaneRect& canvas,
    float dpi_scale,
    float x,
    float y
) noexcept;

// Zoom in and out stop at the zoom limits; fit and export need a node.
bool canvas_control_enabled(CanvasControlAction action, double logical_zoom, bool has_nodes) noexcept;

preview::PaneRect project_canvas_control(
    const preview::PaneRect& canvas, float dpi_scale, CanvasControlAction action
) noexcept;

preview::PaneRect project_canvas_minimap_bounds(const preview::PaneRect& canvas, float dpi_scale) noexcept;

struct ToolbarButton {
    ToolbarAction action = ToolbarAction::None;
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    std::string label;
    bool enabled = true;
    bool primary = false;
    bool danger = false;
};

struct ConnectionDraftVisual {
    bool active = false;
    PortRef anchor;
    float cursor_x = 0.0f;
    float cursor_y = 0.0f;
    std::shared_ptr<const ConnectionCandidatePorts> compatible_ports;

    bool socket_is_valid(size_t node_index, std::string_view node_id, int port_id,
                         PortDirection direction) const noexcept;
};

struct SelectionMarqueeVisual {
    bool active = false;
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

struct ScenePreviewDraw {
    uint32_t texture_slot = 0u;
    uint64_t generation = 0u;
    preview::PreviewDrawParams params;
};

struct PreviewComparisonControls {
    preview::PaneRect pick_a;
    preview::PaneRect swap;
    preview::PaneRect pick_b;
    preview::PaneRect backdrop;
    preview::PaneRect maximize;
};

struct PreviewComparisonSplit {
    preview::PaneRect hit;
    preview::PaneRect line;
    preview::PaneRect thumb;
    float divider_x = 0.0f;
};

struct PreviewButtonTint {
    float hover = 0.0f;
    float active = 0.0f;
    bool operator==(const PreviewButtonTint&) const noexcept = default;
};

RgbaColor preview_ghost_background(const ThemePalette& theme, bool over_picture, PreviewButtonTint tint);

struct PreviewSelectBorderTint {
    float hover = 0.0f;
    float focus = 0.0f;
    bool operator==(const PreviewSelectBorderTint&) const noexcept = default;
};

struct PreviewSelectTint {
    PreviewSelectBorderTint border;
    float shadow = 0.0f;
};
using PreviewComparisonSelectTints = std::array<PreviewSelectTint, 2>;

struct InlinePreviewVisual {
    size_t node_index = 0;
    int layout_output_id = 0;
    bool loading = false;
    bool stale = false;
    bool has_comparison_pictures = false;
    std::string error;
    std::vector<ScenePreviewDraw> draws;
    PreviewComparisonSplit comparison_split;
    preview::PaneRect maximize_button;
    preview::PaneRect backdrop_button;
    PreviewComparisonControls comparison;
    PreviewButtonTint backdrop_tint;
    PreviewButtonTint maximize_tint;
    PreviewButtonTint swap_tint;
    PreviewComparisonSelectTints select_tints{};
    std::string label_a;
    std::string label_b;
};

struct VsviewCardVisual {
    size_t node_index = 0;
    std::optional<ScenePreviewDraw> draw;
    std::string status;
    bool focused = false;
    bool can_toggle = false;
    bool maximized = false;
    PreviewButtonTint toggle_tint;
};

struct SeekBarLabels {
    std::string set_start = "Set start";
    std::string set_end = "Set end";
    std::string run_this_frame = "Run this frame";
    std::string waiting_for_video = "The seek bar works once the node has read the video.";
    std::string waiting_for_videos = "The seek bar works once the nodes before this one have read their videos.";
    std::string loop_runs_all_items =
        "Run this frame is off here: a loop source without a seek bar (such as Load Images) also feeds this viewer.";

    bool operator==(const SeekBarLabels&) const = default;
};

using PreviewFailures = std::unordered_map<std::string, std::string>;

struct OutputActivity {
    const ExecutionSnapshot* run = nullptr;
    std::span<const std::string> individual_nodes;
    const SeekVideos* seek_videos = nullptr;
    const SeekBarLabels* seek_labels = nullptr;
    uint64_t seek_layout_revision = 0;
    uint64_t seek_labels_revision = 0;
    const PreviewFailures* preview_failures = nullptr;

    bool individually_running(const std::string& node) const noexcept;
    bool loading(const std::string& node) const noexcept;
};

bool has_tagged_output(const NodeSchema& schema) noexcept;

struct UiChromeState {
    // An isolated documentation node uses its example validity and static handles.
    std::optional<bool> documentation_valid;
    const NodeFooterTimes* node_footer_times = nullptr;
    std::optional<size_t> focused_node_footer;
    std::optional<size_t> pressed_node_footer;
    bool node_timing_current = true;
    unsigned node_spinner_step = 0;
    std::vector<std::string> individual_output_sources;
    std::string model_data_unavailable = "Model data not available.";
    std::string image_unavailable = "Image not available.";
    std::string image_outdated = "Outdated";
    std::string optional_input_label = "optional";
    std::string file_input_placeholder = "Click to select a file...";
    std::string directory_input_placeholder = "Click to select...";
    std::string node_progress_eta = "ETA:";
    std::string node_progress_paused = "Paused";
    std::string node_progress_finished = "Finished";
    std::string ui_language = "en";
    std::chrono::steady_clock::time_point progress_sample_time{};

    const SeekBarLabels& seek_labels() const noexcept { return seek_labels_; }
    uint64_t seek_labels_revision() const noexcept { return seek_labels_revision_; }
    bool set_seek_labels(SeekBarLabels labels) {
        if (labels == seek_labels_) return false;
        seek_labels_ = std::move(labels);
        ++seek_labels_revision_;
        return true;
    }

    const SeekVideos& seek_videos() const noexcept { return seek_videos_; }
    uint64_t seek_layout_revision() const noexcept { return seek_layout_revision_; }
    // The frame field's intrinsic width depends on the video's frame count.
    bool set_seek_video(const std::string& node_id, SeekVideo video) {
        const auto [it, inserted] = seek_videos_.try_emplace(node_id, std::move(video));
        const bool layout_changed = inserted || it->second.frame_count != video.frame_count;
        if (!inserted) it->second = std::move(video);
        if (layout_changed) ++seek_layout_revision_;
        return layout_changed;
    }
    bool erase_seek_video(const std::string& node_id) {
        if (seek_videos_.erase(node_id) == 0u) return false;
        ++seek_layout_revision_;
        return true;
    }
    template <typename Pred>
    size_t erase_seek_videos_if(Pred&& pred) {
        const size_t erased = std::erase_if(seek_videos_, std::forward<Pred>(pred));
        if (erased != 0u) ++seek_layout_revision_;
        return erased;
    }
    bool clear_seek_videos() noexcept {
        if (seek_videos_.empty()) return false;
        seek_videos_.clear();
        ++seek_layout_revision_;
        return true;
    }
    bool replace_seek_videos(SeekVideos next) {
        const bool same_layout = next.size() == seek_videos_.size() && std::ranges::all_of(next, [&](const auto& entry) {
            const auto it = seek_videos_.find(entry.first);
            return it != seek_videos_.end() && it->second.frame_count == entry.second.frame_count;
        });
        seek_videos_ = std::move(next);
        if (!same_layout) ++seek_layout_revision_;
        return !same_layout;
    }

    const PreviewFailures& preview_failures() const noexcept { return preview_failures_; }
    void set_preview_failure(const std::string& node_id, std::string message) {
        if (message.empty()) return;
        const auto [it, inserted] = preview_failures_.insert_or_assign(node_id, std::move(message));
        (void)it;
        if (inserted) ++seek_layout_revision_;
    }
    bool erase_preview_failure(const std::string& node_id) {
        if (preview_failures_.erase(node_id) == 0u) return false;
        ++seek_layout_revision_;
        return true;
    }
    void clear_preview_failures() noexcept {
        if (preview_failures_.empty()) return;
        preview_failures_.clear();
        ++seek_layout_revision_;
    }

    OutputActivity output_activity(const ExecutionSnapshot* run = nullptr,
                                   std::span<const std::string> individuals = {}) const noexcept {
        return {run, individuals, &seek_videos_, &seek_labels_,
                seek_layout_revision_, seek_labels_revision_, &preview_failures_};
    }

    ToolbarAction hovered_action = ToolbarAction::None;
    ToolbarAction pressed_action = ToolbarAction::None;
    std::string io_status;    // e.g., "Opening file.chn..." / "Saving file.chn..."
    std::string local_notice; // e.g., transient file open/save error or status
    bool has_local_error = false;

    // Live authoring visuals (all defaulted for compatibility with existing callers)
    // Selected IDs in ascending order for wire elevation and hit testing.
    std::span<const std::string> selected_edge_ids() const noexcept { return selected_edge_ids_; }
    bool is_edge_selected(std::string_view id) const noexcept {
        const auto view = [](const std::string& edge) { return std::string_view(edge); };
        return std::ranges::binary_search(selected_edge_ids_, id, {}, view);
    }
    uint64_t edge_selection_revision() const noexcept { return edge_selection_revision_; }
    void set_selected_edges(std::vector<std::string> ids) {
        std::ranges::sort(ids);
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids == selected_edge_ids_) return;
        selected_edge_ids_ = std::move(ids);
        ++edge_selection_revision_;
    }
    void clear_edge_selection() noexcept {
        if (selected_edge_ids_.empty()) return;
        selected_edge_ids_.clear();
        ++edge_selection_revision_;
    }
    std::string hovered_edge_id;
    std::string hovered_breakpoint_node_id;
    bool hovered_edge_unlink = false;
    std::string colliding_edge_id;
    std::string colliding_node_id;
    struct EdgeCollisionPose {
        size_t edge_index;
        float amount;
    };
    // In-flight collision widths sorted by edge index.
    std::vector<EdgeCollisionPose> edge_collision_poses;
    bool alt_held = false;
    std::optional<PortRef> hovered_port;
    struct SocketHoverPose {
        size_t node_index;
        int port_id;
        PortDirection direction;
        float amount;
    };
    // In-flight enlargement poses sorted by node index. Hit testing uses the fixed hit area.
    std::vector<SocketHoverPose> socket_hover_poses;
    struct SocketValidityPose {
        size_t node_index;
        int port_id;
        PortDirection direction;
        size_t motion_index;
    };
    // Stable until the drag availability changes. Sockets that began the same
    // transition share one sampled grayscale/dimming amount.
    std::vector<SocketValidityPose> socket_validity_poses;
    std::vector<float> socket_invalidity_amounts;
    std::unordered_map<std::string, std::array<PreviewButtonTint, 2>> note_mode_button_tints;
    // Transient poses sorted by node, field and button.
    std::vector<GroupedChoicePose> grouped_choice_poses;
    std::optional<PortRef> hovered_checkbox;
    std::optional<PortRef> hovered_output_eye;
    std::optional<PortRef> pressed_output_eye;
    ConnectionDraftVisual connection_draft;
    SelectionMarqueeVisual selection_marquee;
    std::optional<uint64_t> marquee_selection_revision;
    // Live Appearance preferences & resolved stock theme (all defaulted for compatibility)
    ThemePalette theme = resolve_theme_palette("default-dark", false);
    bool show_minimap = false;
    bool animate_chain = true;
    bool snap_to_grid = false;
    int snap_to_grid_amount = 16;
    int display_grid_spacing() const noexcept { return snap_to_grid && snap_to_grid_amount > 0 ? snap_to_grid_amount : 0; }
    float canvas_right_inset = 0.0f;
    float animation_phase = 0.0f;

    struct NodeSelectionTransition {
        std::chrono::steady_clock::time_point started;
        float from;
        float shortening;
        float amount;
        bool selected;
    };
    // Paint-only amounts for in-flight colors. Hit testing and layer order use graph selection.
    std::unordered_map<std::string, NodeSelectionTransition> node_selection_transitions;
    float presented_node_selection(const NodeRecord& node) const noexcept {
        if (!node_selection_transitions.empty()) {
            const auto it = node_selection_transitions.find(node.id);
            if (it != node_selection_transitions.end()) return it->second.amount;
        }
        return node.selected ? 1.0f : 0.0f;
    }

    // The stock shell supplies the graph's available client-pixel rectangle.
    std::optional<preview::PaneRect> canvas_bounds;
    std::optional<preview::PaneRect> canvas_overlay_bounds;
    float dpi_scale = 1.0f;

    struct InlineSliderDraft {
        uint64_t document_id = 0;
        std::string node_id;
        int input_id = -1;
        // The raw Number(text) for the active EDIT can be NaN or infinity.
        double value = 0.0;
        bool pointer_drag = false;

        bool matches(uint64_t document, std::string_view node, int input) const noexcept {
            return document_id == document && node_id == node && input_id == input;
        }
    };
    std::optional<InlineSliderDraft> inline_slider_draft;
    struct InlineSelectPreview {
        uint64_t document_id;
        std::string node_id;
        int input_id;
        std::optional<JsonValue> provisional;

        bool matches(uint64_t document, std::string_view node, int input) const noexcept {
            return document_id == document && node_id == node && input_id == input;
        }
    };
    std::optional<InlineSelectPreview> inline_select_preview;
    const JsonValue* provisional_select_value(uint64_t document, std::string_view node, int input) const noexcept {
        const auto& preview = inline_select_preview;
        return preview && preview->provisional && preview->matches(document, node, input) ? &*preview->provisional : nullptr;
    }
    struct InlineControlHover {
        uint64_t document_id;
        std::string node_id;
        std::optional<int> input_id; // A frame seek rail has no ordinary input field.
        bool maximized = false;
        bool pointer_drag = false;
        bool is_dropdown = false;
        std::optional<size_t> grouped_choice = std::nullopt;

        bool is_slider() const noexcept { return !is_dropdown && !grouped_choice; }
        bool operator==(const InlineControlHover&) const = default;
    };
    std::optional<InlineControlHover> hovered_inline_control;
    CanvasControlAction hovered_canvas_control = CanvasControlAction::None;
    CanvasControlAction pressed_canvas_control = CanvasControlAction::None;
    bool canvas_interaction_locked = false;
    bool hide_canvas_controls = false;

    struct InvalidNumberDraft {
        using Key = std::tuple<uint64_t, std::string_view, int>;

        uint64_t document_id = 0;
        std::string node_id;
        int input_id = -1;
        JsonValue effective;
        std::string text;
        bool normalized_on_blur = false;

        Key key() const noexcept { return {document_id, node_id, input_id}; }
        bool matches_effective(const JsonValue* value) const {
            return value ? *value == effective : effective.is_null();
        }
    };
    // The video transport owns its separate temporary EDIT draft.
    std::optional<InvalidNumberDraft> inline_invalid_number;
    // Only card inputs with retained drafts occupy storage. Keep keys sorted for paint and UIA lookups.
    std::vector<InvalidNumberDraft> inline_number_drafts;

    const InvalidNumberDraft* find_number_draft(InvalidNumberDraft::Key key) const noexcept {
        if (std::get<2>(key) < 0) {
            return inline_invalid_number && inline_invalid_number->key() == key ? &*inline_invalid_number : nullptr;
        }
        const auto it = std::ranges::lower_bound(inline_number_drafts, key, {}, &InvalidNumberDraft::key);
        return it != inline_number_drafts.end() && it->key() == key ? &*it : nullptr;
    }
    InvalidNumberDraft* find_number_draft(InvalidNumberDraft::Key key) noexcept {
        return const_cast<InvalidNumberDraft*>(std::as_const(*this).find_number_draft(key));
    }
    void retain_number_draft(InvalidNumberDraft draft) {
        if (draft.input_id < 0) {
            inline_invalid_number = std::move(draft);
            return;
        }
        const auto it = std::ranges::lower_bound(inline_number_drafts, draft.key(), {}, &InvalidNumberDraft::key);
        if (it != inline_number_drafts.end() && it->key() == draft.key()) *it = std::move(draft);
        else inline_number_drafts.insert(it, std::move(draft));
    }
    bool erase_number_draft(InvalidNumberDraft::Key key) {
        if (std::get<2>(key) < 0) {
            if (!inline_invalid_number || inline_invalid_number->key() != key) return false;
            inline_invalid_number.reset();
            return true;
        }
        const auto it = std::ranges::lower_bound(inline_number_drafts, key, {}, &InvalidNumberDraft::key);
        if (it == inline_number_drafts.end() || it->key() != key) return false;
        inline_number_drafts.erase(it);
        return true;
    }
    std::string renaming_node_id;
    int renaming_input_id = -1;
    std::string_view renaming_header_id() const noexcept {
        return renaming_input_id < 0 ? std::string_view{renaming_node_id} : std::string_view{};
    }
    std::string editing_note_node_id;
    std::unordered_map<std::string, float> note_scroll_offsets;
    struct NoteLinkRef {
        std::string node_id;
        size_t link_index = 0;
        bool operator==(const NoteLinkRef& other) const noexcept = default;
    };
    std::optional<NoteLinkRef> hovered_note_link;
    std::optional<NoteLinkRef> focused_note_link;
    std::string scrolling_note_node_id;
    std::vector<InlinePreviewVisual> inline_previews;
    std::vector<VsviewCardVisual> vsview_previews;
    std::string focused_seek_node = {};
    struct SeekDraft {
        std::string node;
        int64_t frame = 0;
    };
    std::optional<SeekDraft> seek_draft = std::nullopt;

private:
    std::vector<std::string> selected_edge_ids_;
    uint64_t edge_selection_revision_ = 0;
    SeekBarLabels seek_labels_{};
    uint64_t seek_labels_revision_ = 0;
    SeekVideos seek_videos_{};
    PreviewFailures preview_failures_;
    uint64_t seek_layout_revision_ = 0;
};

// GPU-ready tightly packed primitives matching GLSL shader layouts byte-for-byte.
struct GridPushConstants {
    float viewport_w = 1280.0f;
    float viewport_h = 720.0f;
    float center_x = 0.0f;
    float center_y = 0.0f;
    float pitch = 16.0f;
    float dot_radius = 0.5f;
    float top_bar_h = kTopBarHeight;
    float bottom_bar_h = kBottomBarHeight;
    float bg_rgba[4] = {0.102f, 0.125f, 0.173f, 1.0f};
    float dot_rgba[4] = {145.0f / 255.0f, 145.0f / 255.0f, 154.0f / 255.0f, 1.0f};
    float canvas_bounds[4]{};
    float surround_rgb[3]{};
    float canvas_radius = 0.0f;
};
static_assert(sizeof(GridPushConstants) == 96u, "GridPushConstants must match grid.frag push_constant layout");

struct RectInstance {
    float bounds[4];  // x0, y0, x1, y1
    float fill[4];    // RGBA or mode-specific values
    float border[4];  // RGBA or mode-specific values
    float params[4];  // Radius, border width, softness (or mode-specific values), mode
};

// RGB24 is exactly representable in the rectangle instance's float attributes.
inline float pack_rect_rgb(const RgbaColor& color) noexcept {
    const uint32_t rgb = (static_cast<uint32_t>(color.r8()) << 16u)
        | (static_cast<uint32_t>(color.g8()) << 8u) | static_cast<uint32_t>(color.b8());
    return static_cast<float>(rgb);
}

struct EdgePushConstants {
    float viewport_w = 1280.0f;
    float viewport_h = 720.0f;
    float pad[2] = {0.0f, 0.0f};
    float underlay_rgba[4] = {0.176f, 0.216f, 0.282f, 1.0f}; // theme.bg_700 (var(--bg-700))
};
static_assert(sizeof(EdgePushConstants) == 32u, "EdgePushConstants must match ui_edge push_constant layout");

struct EdgeVertex {
    float pos[2];
    float color[4];
    float metrics[4]; // signed_dist_px, half_width_px, underlay_half_width_px (<=0 => none), px_per_graph (<=0 => solid)
    float dash[4];    // arc_graph, total_len_graph, dash_offset_graph, dash_len_graph
};
static_assert(sizeof(EdgeVertex) == 56u, "EdgeVertex must stay tightly packed for Vulkan vertex input");

struct GlyphInstance {
    float bounds[4]; // x0, y0, x1, y1
    float uv[4];     // u0, v0, u1, v1
    float color[4];  // rgba
};

struct CanvasPreviewInsertion {
    size_t rect_count = 0;
    size_t glyph_count = 0;
    size_t text_run_count = 0;
    size_t first_draw = 0;
    size_t draw_count = 0;
    size_t edge_count = 0;
};

// Native shell surfaces underneath a translucent maximized viewer.
struct ViewerUnderlayBitmap {
    preview::PaneRect bounds;
    std::vector<uint8_t> rgba;
};

struct MaximizedViewerPose {
    preview::PaneRect layout_bounds;
    preview::PaneRect presented_bounds;
    float opacity = 0.0f;
};

struct MaximizedViewerComposition {
    // The viewer is appended as a suffix of the editor scene's previews and chrome.
    CanvasPreviewInsertion viewer_begin;
    MaximizedViewerPose pose;
    std::optional<preview::PaneRect> native_edit_bounds;
    std::vector<ViewerUnderlayBitmap> shell;
};

struct FrameScene {
    std::chrono::steady_clock::time_point next_progress_change = std::chrono::steady_clock::time_point::max();
    uint32_t viewport_width = 0;
    uint32_t viewport_height = 0;
    GridPushConstants grid_pc{};
    EdgePushConstants edge_pc{};

    std::vector<EdgeVertex> canvas_edges;
    std::vector<RectInstance> canvas_rects;
    std::vector<GlyphInstance> canvas_glyphs;
    std::vector<TextRun> canvas_text_runs;
    std::vector<CanvasPreviewInsertion> canvas_preview_insertions;
    std::vector<ScenePreviewDraw> preview_draws;
    // Monotonic draw boundaries for the wire layers, cards, and inline previews.
    std::vector<CanvasPreviewInsertion> canvas_z_layers;

    std::vector<RectInstance> chrome_rects;
    std::vector<GlyphInstance> chrome_glyphs;
    std::vector<TextRun> chrome_text_runs;
    // Clipped chrome prefix for graph controls and minimap when the canvas scrolls.
    std::optional<CanvasPreviewInsertion> canvas_chrome_end;
    // Monotonic z-order boundaries for chrome overlays (e.g. error banner beneath docked or
    // maximized preview modal backdrop).
    std::vector<CanvasPreviewInsertion> chrome_z_layers;
    std::optional<preview::PaneRect> canvas_bounds;
    std::optional<MaximizedViewerComposition> maximized_viewer;
    float window_bg_rgba[4] = {23.0f / 255.0f, 25.0f / 255.0f, 35.0f / 255.0f, 1.0f};
    bool draw_canvas_grid = true;
};

// One tile of an offscreen viewport export rendered on the single Vulkan owner thread using
// the existing FrameScene builder and VulkanRenderer pipelines (including inline preview textures).
struct OffscreenCaptureTile {
    uint32_t dst_x = 0;
    uint32_t dst_y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    FrameScene scene;
};

// Rich typography style for the shared UI text entry point (consumable by FrameBuilder,
// PreviewDock, inline_node_fields, shell/sidebar, cards, and stock dialogs).
struct UiTextStyle {
    TextFontRole role = TextFontRole::Body;
    TextWeight weight = TextWeight::Regular;
    TextStyle style = TextStyle::Normal;
    TextAlign align = TextAlign::Left;
    TextEllipsisMode ellipsis = TextEllipsisMode::End;
    float max_width = -1.0f; // <= 0: unconstrained; > 0: ellipsize or hard-clip to max_width px
    float scroll_x = 0.0f;   // Horizontal scroll offset in physical px (>= 0, for scrolled text fields)
    bool has_clip_rect = false;
    float clip_rect[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // Optional hard screen-space clip [x0, y0, x1, y1]
};

TextParagraphLayout layout_ui_text_paragraph(std::string_view text, float font_px, float available_width,
                                             size_t max_paragraph_bytes = 2048u);

// Primary shared single-line UI text display primitive.
// Routes every string (including default English ASCII, CJK, combining marks, BiDi/RTL, and Emoji)
// through the render-worker DirectWrite + bundled Open Sans / Roboto Mono / Noto Emoji + Windows
// system fallback path so stock font geometry and weights apply uniformly across shell, cards,
// inline controls, preview dock, and dialogs.
void append_ui_text(
    std::vector<GlyphInstance>& out_ascii_glyphs,
    std::vector<TextRun>& out_shaped_runs,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    const UiTextStyle& style
);

// Backwards-compatible convenience overload (Body / Regular / Normal / End ellipsis).
void append_ui_text(
    std::vector<GlyphInstance>& out_ascii_glyphs,
    std::vector<TextRun>& out_shaped_runs,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    float max_width = -1.0f,
    TextAlign align = TextAlign::Left
);

// Scene-targeted helpers for cards/inline controls (canvas pass) and shell/sidebar/dialogs (chrome pass).
void append_canvas_text(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    const UiTextStyle& style = {}
);

void append_chrome_text(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    const UiTextStyle& style = {}
);

void append_connection_error_tooltip(
    FrameScene& scene, const FontAtlas& font, const ThemePalette& theme, float scale,
    const preview::PaneRect& viewport, const preview::PaneRect& anchor, std::string_view text
);

PreviewComparisonControls layout_preview_comparison_controls(
    const preview::PaneRect& toolbar, float scale, bool inline_card
) noexcept;

PreviewComparisonSplit layout_preview_comparison_split(
    const preview::PaneRect& picture, const preview::PaneRect& clip, float divider_x, float scale
) noexcept;

void append_preview_comparison_split(
    FrameScene& scene, const PreviewComparisonSplit& split, float scale, bool inline_card, float opacity = 1.0f
);

bool append_preview_comparison_captions(
    FrameScene& scene, const FontAtlas& font, const preview::PreviewDrawParams& primary,
    std::string_view label_a, std::string_view label_b, float scale, bool inline_card, float opacity = 1.0f
);

void append_preview_comparison_controls(
    FrameScene& scene, const FontAtlas& font, const PreviewComparisonControls& controls,
    std::string_view label_a, std::string_view label_b, float scale, float css_scale, bool inline_card,
    const ThemePalette& theme, float alpha, PreviewButtonTint backdrop_tint, PreviewButtonTint swap_tint,
    const PreviewComparisonSelectTints& select_tints
);

inline constexpr double kNodeMinWidth = 240.0;

struct NodeWorldBox {
    size_t node_index = 0;
    double x = 0.0;
    double y = 0.0;
    double width = kNodeMinWidth;
    double height = 160.0;
    double header_h = 34.0;
};

enum class InputFieldPresentation : uint8_t { Regular, GroupedIcons, ConversionPair };

struct NodeGeometryPort {
    int port_id = 0;
    uint32_t schema_port_index = ~0u; // index into NodeSchema::inputs/outputs, or ~0u in offline fallback
    bool has_handle = true;
    bool is_connected = false;
    float anchor_y = 0.0f; // CSS-pixel offset from the card's top edge
    preview::PaneRect row{};
    preview::PaneRect label{};
    preview::PaneRect field{};
    InputFieldPresentation field_presentation = InputFieldPresentation::Regular;
    bool grouped_row_follower = false;
    bool icon_set_left_border = true;
    float icon_set_border = 0.0f;
    float slider_unit_width = 0.0f;
    uint8_t icon_set_corners = 15u;
};

// Positions an image output within the card in unscaled CSS pixels.
void layout_large_image_output_row(NodeGeometryPort& port, float width, float top, float card_border,
    NodeWidgetSize size, bool has_image_comparison = false) noexcept;
NodeGeometryPort layout_node_slider_row(const InputSchema& input, float width, float number_width, float css_scale);

struct NodeGeometryEntry {
    NodeWorldBox box;
    uint32_t input_begin = 0;
    uint32_t input_count = 0;
    uint32_t output_begin = 0;
    uint32_t output_count = 0;
    bool is_collapsed = false;
    bool is_breakpoint = false;
    bool has_progress_row = false;
    bool seek_with_range = false;
    bool seek_has_status = false;
    bool has_image_comparison = false;
    float card_border = 1.0f; // CSS pixels, snapped before graph zoom.
    float control_border = 1.0f; // CSS pixels for the snapped Chakra 1px outline.
    uint32_t optional_button_begin = 0;
    uint32_t optional_button_count = 0;
    uint32_t input_group_button_begin = 0;
    uint32_t input_group_button_count = 0;
    preview::PaneRect seek_rows{};
    preview::PaneRect vsview_pane{};
    preview::PaneRect seek_run{};
    float seek_range_start_width = 0.0f;
    float seek_range_end_width = 0.0f;
    float seek_number_width = 0.0f;
};

enum class FrameSeekControl : uint8_t {
    None, Slider, First, BackSecond, Prev, Next, ForwardSecond, Last, Number, SetStart, SetEnd, Run, Read
};

struct FrameSeekControlLayout {
    preview::PaneRect slider;
    std::array<preview::PaneRect, 6> steps;
    preview::PaneRect number;
    preview::PaneRect timecode;
    preview::PaneRect range_start;
    preview::PaneRect range_end;
    preview::PaneRect run;
    preview::PaneRect status;

    FrameSeekControl hit(float x, float y, bool read) const noexcept;
};

struct InlineSliderDisplay {
    double value;
    std::string_view invalid_number;
    bool has_draft = false;
    bool pointer_drag = false;
};

InlineSliderDisplay resolve_inline_slider_display(const UiChromeState& chrome, uint64_t document_id,
    std::string_view node_id, const InputSchema& input, const JsonValue* effective, bool editable);
void append_inline_slider_focus(FrameScene& scene, const InputSchema& input, double display_value,
    const preview::PaneRect& track, float zoom);
preview::PaneRect slider_thumb_bounds(const preview::PaneRect& track, double fraction, float zoom,
    bool pointer_drag) noexcept;
bool slider_thumb_may_hit(const preview::PaneRect& track, float zoom, float x, float y) noexcept;
bool hit_slider_thumb(const preview::PaneRect& track, double fraction, float zoom, bool pointer_drag,
    float x, float y) noexcept;

FrameSeekControlLayout project_frame_seek_controls(const NodeGeometryEntry& node, const Viewport& viewport) noexcept;
bool should_read_video_source(const FrameSeekTarget& target, BackendLifecycle lifecycle) noexcept;

struct NodeOptionalInputButton {
    int group_id = 0;
    uint32_t revealed = 0;
    uint32_t before_input_row = 0;
    preview::PaneRect row{};
    preview::PaneRect button{};
};

struct NodeInputGroupButton {
    uint32_t schema_index = 0;
    bool all_connected = false;
    preview::PaneRect row{};
    preview::PaneRect button{};
};

inline constexpr float kLinkedInputGutter = 24.0f;

struct LinkedInputState {
    bool linked = false;
    int last_used_input = -1;
};

LinkedInputState initial_linked_input_state(
    const NodeSchema& schema, const InputGroupControlSchema& group, const JsonValue& input_data);

preview::PaneRect project_input_group_button(
    const NodeGeometryEntry& node, const NodeInputGroupButton& button, const Viewport& viewport
) noexcept;

// The tooltip on an input group's button: SeedGroup.tsx's, or LinkedInputsGroup.tsx's for the link state,
// with the input names joined as an English list.
std::string input_group_button_tip(
    const NodeSchema& schema, const InputGroupControlSchema& group, bool linked, const I18nTranslator& translator);

preview::PaneRect project_optional_input_button(
    const NodeGeometryEntry& node, const NodeOptionalInputButton& button, const Viewport& viewport
) noexcept;

struct NodeHeaderScreenLayout {
    preview::PaneRect chevron;
    preview::PaneRect icon;
    preview::PaneRect title;
    preview::PaneRect rename;
    preview::PaneRect key_info;

    preview::PaneRect caption_bounds() const noexcept {
        return {icon.x0, title.y0, key_info.valid() ? key_info.x1 : title.x1, title.y1};
    }
};

inline constexpr float kNodeTitleTextSize = 16.0f;
inline constexpr float kNodeKeyInfoTextSize = 14.0f;

struct NodeProgressText {
    std::string value;
    std::string status;
    std::chrono::steady_clock::time_point next_change = std::chrono::steady_clock::time_point::max();
};

NodeProgressText node_progress_text(const NodeProgressInfo& progress, const ExecutionSnapshot& run,
    const UiChromeState& chrome, std::chrono::steady_clock::time_point sample);
preview::PaneRect project_node_progress_row(const NodeGeometryEntry& node, const Viewport& viewport) noexcept;

std::string node_header_name(const NodeRecord& node, const NodeSchema* schema);
std::string node_header_label(const NodeRecord& node, const NodeSchema* schema);
float measure_node_header_text_width(
    std::string_view label, float font_px, const FontAtlas& font, TextWeight weight = TextWeight::Bold,
    TextStyle style = TextStyle::Normal
);
// The node header's fill at screen x, for a header spanning left..right on screen.
RgbaColor node_header_color_at(const SchemaCatalog& catalog, const NodeRecord& node, bool disabled,
    const ThemePalette& theme, float left, float right, float x);
NodeHeaderScreenLayout project_node_header_layout(
    const NodeGeometryEntry& node, const Viewport& viewport, float title_width, bool renaming = false,
    float key_info_width = 0.0f
) noexcept;

struct NodeInputScreenLayout {
    preview::PaneRect row;
    preview::PaneRect label;
    preview::PaneRect field;
    float icon_set_border_px = 0.0f;
    bool icon_set_left_border = true;
    float slider_unit_width = 0.0f;
    float control_border_px = 0.0f;
    uint8_t icon_set_corners = 15u;
};

struct MaximizedSeekCompanion {
    int input_id = -1;
    bool connected = false;
    bool inactive = false;
    NodeInputScreenLayout layout;
};

struct MaximizedFrameSeekLayout {
    FrameSeekControlLayout controls;
    preview::PaneRect footer;
    std::array<MaximizedSeekCompanion, 3> companions;

    const MaximizedSeekCompanion* find_companion(int input_id) const noexcept;
};

MaximizedFrameSeekLayout layout_maximized_frame_seek_controls(
    const preview::PaneRect& bounds, float scale, const GraphStore& store, size_t index,
    const NodeSchema& schema, const NodeCardState& state, const FrameSeekTarget& target, const UiChromeState& chrome
);
void append_maximized_frame_seek_controls(
    FrameScene& scene, const FontAtlas& font, const MaximizedFrameSeekLayout& layout, const FrameSeekTarget& target,
    const UiChromeState& chrome, const ExecutionSnapshot& exec, const GraphStore& store,
    const SchemaCatalog& catalog, size_t index, bool readable, float scale
);

// All three rectangles are in client pixels. An invalid field rectangle has no inline control.
struct NodeInputCaption {
    std::string_view text;
    bool hint = false;
};

NodeInputCaption node_input_caption(const NodeSchema& schema, const NodeRecord& node, const NodeGeometryPort& port,
    const NodeInputScreenLayout& layout);
NodeInputScreenLayout project_node_input_layout(
    const NodeGeometryEntry& node,
    const NodeGeometryPort& port,
    const Viewport& screen_viewport
) noexcept;

preview::PaneRect project_generic_input_caption(
    const FontAtlas& font, preview::PaneRect bounds, const InputSchema& input, const NodeCardState::Input& facts,
    std::string_view label, std::string_view optional_text, float zoom, bool editing
);

struct EdgeGeometryEntry {
    uint32_t edge_index = 0;
    uint32_t src_node_index = ~0u;
    uint32_t dst_node_index = ~0u;
    int32_t src_row = -1; // -1 => vertical midpoint fallback
    int32_t dst_row = -1; // -1 => vertical midpoint fallback
    double sx = 0.0;      // world-space source port X
    double sy = 0.0;      // world-space source port Y
    double c1x = 0.0;     // world-space cubic Bezier control point 1 X
    double c1y = 0.0;     // world-space cubic Bezier control point 1 Y
    double c2x = 0.0;     // world-space cubic Bezier control point 2 X
    double c2y = 0.0;     // world-space cubic Bezier control point 2 Y
    double tx = 0.0;      // world-space target port X
    double ty = 0.0;      // world-space target port Y
    double center_x = 0.0; // world-space curve midpoint X (unlink button anchor)
    double center_y = 0.0; // world-space curve midpoint Y (unlink button anchor)
    double control_offset = 0.0; // world-space max horizontal control-point span
    double min_x = 0.0;   // conservative cubic Bezier world X bounds
    double max_x = 0.0;
    double min_y = 0.0;   // exact cubic Bezier world Y bounds
    double max_y = 0.0;
    bool is_straight = false; // true for BreakPoint -> BreakPoint straight segment
};

// Shared value-safe world-space geometry cache keyed by authoritative store/catalog revisions.
// Geometry is flat and owns no store/catalog pointers. Optional input groups maintain sparse
// presentation-only reveal counts beside the geometry, scoped to the current document.
//   - Unchanged state (hover/selection/save/pan/zoom): O(1) no-op
//   - MoveNodes or display grid change: O(N + E) numeric-only position/endpoint update
//   - Topology/input/catalog change: O(N + E) flat CSR + precomputed schema rebuild
class GraphSceneGeometry {
public:
    void sync(const GraphStore& store, const SchemaCatalog& catalog, int display_grid = 0,
        const OutputActivity& activity = {}, float css_scale = 1.0f, std::string_view renaming_node = {});
    void clear() noexcept;

    bool empty() const noexcept { return nodes_.empty(); }
    size_t node_count() const noexcept { return nodes_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }

    const std::vector<NodeGeometryEntry>& nodes() const noexcept { return nodes_; }
    std::span<const size_t> vsview_nodes() const noexcept { return vsview_nodes_; }
    const std::vector<size_t>& node_paint_order() const noexcept { return node_paint_order_; }
    const std::vector<NodeGeometryPort>& input_ports() const noexcept { return input_ports_; }
    const std::vector<NodeGeometryPort>& output_ports() const noexcept { return output_ports_; }
    const std::vector<EdgeGeometryEntry>& edges() const noexcept { return edges_; }
    bool has_loading_outputs(const GraphStore& store, const OutputActivity& activity) const noexcept;
    const NodeCardState& card_state(size_t node_index) const noexcept { return card_states_.at(node_index); }
    const std::vector<NodeOptionalInputButton>& optional_input_buttons() const noexcept { return optional_inputs_; }
    bool reveal_optional_input(std::string_view node_id, const NodeOptionalInputButton& button);
    void set_widget_resize(std::optional<NodeWidgetResizeDraft> draft);
    void set_image_comparison_nodes(std::vector<std::string> node_ids);
    const std::vector<NodeInputGroupButton>& input_group_buttons() const noexcept { return input_group_buttons_; }
    LinkedInputState* linked_input_state(const std::string& node_id, int group_id);
    const LinkedInputState* linked_input_state(const std::string& node_id, int group_id) const;

    double bounds_min_x() const noexcept { return bounds_min_x_; }
    double bounds_min_y() const noexcept { return bounds_min_y_; }
    double bounds_max_x() const noexcept { return bounds_max_x_; }
    double bounds_max_y() const noexcept { return bounds_max_y_; }

    uint64_t synced_store_instance_id() const noexcept { return synced_store_instance_id_; }
    uint64_t synced_document_id() const noexcept { return synced_doc_id_; }
    uint64_t synced_geometry_revision() const noexcept { return synced_geometry_rev_; }
    uint64_t synced_layout_revision() const noexcept { return synced_layout_rev_; }
    uint64_t synced_catalog_generation() const noexcept { return synced_catalog_gen_; }
    uint64_t progress_layout_revision() const noexcept { return progress_layout_revision_; }

private:
    void rebuild_full(const GraphStore& store, const SchemaCatalog& catalog, const OutputActivity& activity);
    void append_schema_input_rows(const NodeRecord& node, const NodeSchema& schema, const NodeCardState& state,
        const std::vector<int>& connected_ids, std::vector<uint8_t>& grouped_inputs,
        std::vector<NodeGeometryPort>& ports, std::vector<NodeOptionalInputButton>& buttons);
    bool card_layout_changed(const GraphStore& store, const SchemaCatalog& catalog,
        std::span<const size_t> candidates);
    void refresh_positions_only(const GraphStore& store);
    void update_edge_world_coords() noexcept;
    void update_world_bounds() noexcept;

    bool has_synced_ = false;
    uint64_t synced_store_instance_id_ = 0;
    uint64_t synced_doc_id_ = 0;
    uint64_t synced_geometry_rev_ = 0;
    uint64_t synced_layout_rev_ = 0;
    uint64_t synced_catalog_gen_ = 0;
    uint64_t synced_selection_rev_ = 0;
    uint64_t synced_tagged_output_rev_ = 0;
    uint64_t synced_tagged_exec_rev_ = 0;
    std::vector<std::string> synced_tagged_individuals_;
    bool synced_progress_active_ = false;
    uint64_t synced_progress_membership_rev_ = 0;
    uint64_t synced_progress_doc_rev_ = 0;
    bool has_progress_rows_ = false;
    uint64_t progress_layout_revision_ = 0;
    int display_grid_ = 0;
    float css_scale_ = 1.0f;
    std::string synced_renaming_node_;

    std::vector<NodeGeometryEntry> nodes_;
    std::vector<size_t> node_paint_order_;
    NodeCardStates card_states_;
    std::vector<NodeGeometryPort> input_ports_;
    std::vector<NodeGeometryPort> output_ports_;
    struct TaggedPort {
        size_t node_index;
        uint32_t output_index;
        bool loading;
    };
    std::vector<TaggedPort> tagged_ports_;
    uint64_t synced_topology_rev_ = 0;
    const SeekVideos* synced_seek_videos_ptr_ = nullptr;
    uint64_t synced_seek_layout_rev_ = 0;
    const SeekBarLabels* synced_seek_labels_ptr_ = nullptr;
    uint64_t synced_seek_labels_rev_ = 0;
    bool has_seek_candidates_ = false;
    std::vector<size_t> image_preview_nodes_;
    std::vector<size_t> vsview_nodes_;
    std::vector<std::string> image_comparison_nodes_;
    std::vector<EdgeGeometryEntry> edges_;
    std::vector<NodeOptionalInputButton> optional_inputs_;
    std::unordered_map<std::string, std::unordered_map<int, uint32_t>> optional_revealed_;
    std::vector<NodeInputGroupButton> input_group_buttons_;
    std::unordered_map<std::string, std::unordered_map<int, LinkedInputState>> linked_input_states_;
    std::optional<NodeWidgetResizeDraft> widget_resize_draft_;
    bool transient_layout_dirty_ = false;

    double bounds_min_x_ = 0.0;
    double bounds_min_y_ = 0.0;
    double bounds_max_x_ = 0.0;
    double bounds_max_y_ = 0.0;
};

struct CanvasMinimapLayout {
    preview::PaneRect bounds;
    preview::PaneRect main_view;
    Viewport world_to_minimap;
    double world_units_per_dip = 0.0;
};

CanvasMinimapLayout project_canvas_minimap(
    const GraphSceneGeometry& geometry, const Viewport& screen_viewport,
    const preview::PaneRect& canvas, float dpi_scale
) noexcept;

preview::PaneRect project_selected_nodes_bounds(
    const GraphSceneGeometry& geometry, const GraphStore& store, const Viewport& viewport
) noexcept;

struct InlinePreviewLayout {
    size_t node_index = 0;
    int layout_output_id = 0;
    preview::PaneRect pane;
    preview::PaneRect maximize_button;
    preview::PaneRect compare_toolbar;
    preview::PaneRect backdrop_button;
};

struct VsviewCardLayout {
    preview::PaneRect pane;
    preview::PaneRect status;
    preview::PaneRect toggle;
};

VsviewCardLayout project_vsview_card(const NodeGeometryEntry& node, const Viewport& viewport) noexcept;

InlinePreviewLayout project_inline_preview_layout(
    const NodeGeometryEntry& node, const NodeGeometryPort& port, const Viewport& screen_viewport
) noexcept;

// View Image comparison outputs share the first large-image rectangle.
std::optional<InlinePreviewLayout> resolve_inline_preview_layout(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& screen_viewport,
    std::string_view node_id,
    std::optional<int> output_id
) noexcept;

// Pure geometry & hit-testing shared by FrameBuilder and Win32 input translation.
std::vector<NodeWorldBox> compute_node_world_boxes(
    const GraphStore& store,
    const SchemaCatalog& catalog
);
preview::PaneRect project_output_eye(const NodeGeometryEntry& node, const NodeGeometryPort& port,
                                    const Viewport& screen_viewport) noexcept;

struct OutputTagHit {
    int port_id;
    size_t tag_index;
    preview::PaneRect bounds;
    std::string_view hint;
};
std::vector<OutputTagHit> project_documentation_tag_hints(const NodeGeometryEntry& entry, const NodeGeometryPort& port,
    const OutputSchema& output, const NodeCardState::Output& data, const Viewport& viewport, const FontAtlas& font);
std::optional<OutputTagHit> hit_test_output_tag(const GraphSceneGeometry& geometry, const NodeSchema& schema,
    size_t node_index, const Viewport& viewport, const FontAtlas& font, float x, float y);

std::vector<ToolbarButton> compute_toolbar_buttons(
    float viewport_w,
    float viewport_h,
    const GraphStore& store,
    const ExecutionSnapshot& exec,
    const UiChromeState& chrome
);

ToolbarAction hit_test_toolbar(
    const std::vector<ToolbarButton>& buttons,
    float mouse_x,
    float mouse_y
) noexcept;

struct PortHitResult {
    size_t node_index = 0;
    std::string node_id;
    int port_id = -1; // semantic schema input/output ID
    PortDirection direction = PortDirection::Output;
    double world_x = 0.0;
    double world_y = 0.0;
};

struct EdgeHitResult {
    size_t edge_index = 0;
    std::string edge_id;
    float distance_px = 0.0f;
    bool elevated = false;
    bool unlink_button = false;
};

struct CanvasHitResult {
    enum class Kind : uint8_t {
        None,
        Port,
        Node,
        Edge,
    };

    Kind kind = Kind::None;
    PortHitResult port;
    size_t node_index = 0;
    EdgeHitResult edge;
};

// Geometry-only node and socket hits, also used for file drops and connection snapping.
std::optional<size_t> hit_test_node(
    const GraphSceneGeometry& geometry,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h
) noexcept;

std::optional<size_t> hit_test_visible_node(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    const UiChromeState& chrome
);

// Inside the card, an input's field wins over a connection point's box for the pointer, the greyed field of a
// connected input too; a connection being dropped reaches a connected input's point across its whole box.
enum class PortHitUse : uint8_t { Pointer, ConnectionDrop };

std::optional<PortHitResult> hit_test_port(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    PortHitUse use = PortHitUse::Pointer
);

// Connection-drag fallback after a direct handle miss. The result can be incompatible.
std::optional<PortHitResult> find_nearby_connection_port(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    const PortRef& anchor,
    const ConnectionCandidatePorts* compatible_ports
);

std::optional<EdgeHitResult> hit_test_edge(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    float edge_hit_radius_dip = kEdgeHitRadiusDip
);

std::optional<EdgeHitResult> hit_test_edge_unlink_button(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const UiChromeState& chrome,
    float mouse_x,
    float mouse_y,
    float viewport_h
);

// Topmost interactive graph item, in the same order as the canvas draw layers.
CanvasHitResult hit_test_canvas(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    std::span<const std::string> selected_edges = {},
    float edge_hit_radius_dip = kEdgeHitRadiusDip
);

// Pointer hits include the CSS-sized unlink button even before its hover paint appears.
CanvasHitResult hit_test_canvas(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const UiChromeState& chrome,
    float mouse_x,
    float mouse_y,
    float viewport_h
);

CanvasHitResult hit_test_canvas(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    std::span<const std::string> selected_edges = {},
    float edge_hit_radius_dip = kEdgeHitRadiusDip
);

std::optional<std::pair<float, float>> resolve_port_screen_position(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const PortRef& port
) noexcept;

// Stateless convenience wrappers (build a temporary GraphSceneGeometry; hot host paths
// should pass their explicitly-owned GraphSceneGeometry via the overloads above).
std::optional<size_t> hit_test_node(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h
);

std::optional<PortHitResult> hit_test_port(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h
);

std::optional<EdgeHitResult> hit_test_edge(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    float edge_hit_radius_dip = kEdgeHitRadiusDip
);

std::optional<std::pair<float, float>> resolve_port_screen_position(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    const PortRef& port
);

Viewport compute_fit_viewport(
    const GraphSceneGeometry& geometry,
    float viewport_w,
    float viewport_h,
    float top_inset = kTopBarHeight,
    float bottom_inset = kBottomBarHeight
) noexcept;

Viewport compute_fit_viewport(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    float viewport_w,
    float viewport_h
);

// Pure function: computes the entire Vulkan frame strictly from read-only references.
// Neither this builder nor the Vulkan renderer ever writes to GraphStore or Viewport.
FrameScene build_frame_scene(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const ExecutionSnapshot& exec,
    const UiChromeState& chrome,
    const FontAtlas& font,
    uint32_t viewport_w,
    uint32_t viewport_h
);

FrameScene build_frame_scene(
    const GraphStore& store,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const ExecutionSnapshot& exec,
    const UiChromeState& chrome,
    const FontAtlas& font,
    uint32_t viewport_w,
    uint32_t viewport_h
);

} // namespace cn::app
