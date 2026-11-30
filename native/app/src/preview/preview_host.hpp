#pragma once

#include "backend/backend_manager.hpp"
#include "core/graph_store.hpp"
#include "core/schema_catalog.hpp"
#include "preview/preview_types.hpp"
#include "preview/preview_viewport.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app::preview {

// Result of a non-blocking UI-thread poll for GPU texture updates.
struct PreviewPollResult {
    // Committed dock texture (slot 0) — never overwritten or cleared by interim seek frames.
    bool clear_texture = false;
    std::optional<DecodedPreviewImage> upload_image;
    std::string error;

    // Short-lived provisional overlay for the docked view (slot kProvisionalDockTextureSlot).
    // Uploads only while an interim seek frame is shown in the dock; clears on discard/cancel/
    // nav-away or atomically alongside a committed full terminal upload.
    bool clear_provisional_texture = false;
    std::optional<DecodedPreviewImage> upload_provisional_image;
    uint32_t provisional_slot = kProvisionalDockTextureSlot;

    // True when the shared provisional inline slot (kProvisionalInlineTextureSlot) was cleared
    // outside an inline slot update (e.g. document switch, preview clear, cancel/restore, or
    // source invalidation). Idempotent if the caller already cleared that slot.
    bool clear_provisional_inline_texture = false;
    uint32_t provisional_inline_slot = kProvisionalInlineTextureSlot;
};

// Slot 0 remains the independent docked viewer. A keyed card can retain its decoded
// texture while offscreen by keeping its key and setting visible to false.
enum class InlinePreviewExport : uint8_t { None, Loading, Capturing };

struct InlinePreviewRequest {
    std::string node_id;
    int output_id = 0;
    float width_px = 0.0f; // 0 requests the largest eligible tier for the maximized viewer
    bool visible = false;
    InlinePreviewExport export_state = InlinePreviewExport::None;
    uint32_t contain_in_slot = 0u; // B's inline or export request is contained in A's aspect ratio.
};

struct InlinePreviewFrame {
    // Committed card texture (slot i in 1..256) — never overwritten or cleared by interim seek frames.
    PreviewTextureMetadata texture;
    uint32_t source_width = 0u;
    uint32_t source_height = 0u;
    bool loading = false;
    bool clear_texture = false;
    std::optional<DecodedPreviewImage> upload;
    std::string error;

    // Short-lived provisional overlay for this slot when showing an interim seek frame
    // (slot kProvisionalInlineTextureSlot). Committed `texture` in slot i stays intact underneath.
    PreviewTextureMetadata provisional_texture;
    uint32_t provisional_slot = kProvisionalInlineTextureSlot;
    bool clear_provisional_texture = false;
    std::optional<DecodedPreviewImage> upload_provisional;
};

using InlinePreviewRequests = std::vector<InlinePreviewRequest>;
using InlinePreviewFrames = std::vector<InlinePreviewFrame>;

struct NodePreviewInventory {
    std::string node_id;
    std::vector<int> outputs;
};

struct InlinePreviewSource {
    PreviewProducerIdentity producer;
    uint32_t source_width = 0u;
    uint32_t source_height = 0u;
};

// Authorizes transient interim seek-preview broadcasts for one shown node.
// Arm once before queueing a seek gesture (run_revision == 0, source_ticket == 0) to accept
// that gesture's owning runs or current source tickets without re-arming, or pass an exact
// run_revision / source_ticket to pin a single request.
struct SizedPreviewTarget {
    std::string node_id;
    uint64_t document_revision = 0; // must match PreviewHost::document_revision()
    uint64_t run_revision = 0;      // 0 = prequeue arm across the gesture's owning runs; non-zero = exact run
    uint64_t source_ticket = 0;     // 0 = /run (or current expect_automatic_source ticket when run_revision == 0); non-zero = exact ticket
    std::optional<int> output_id = std::nullopt; // optional output choice (e.g. View Image side A); nullopt allows any non-null output
};

// Lightweight display metadata for painting pane headers/status (zero pixel or base64 copies).
struct PreviewDisplayInfo {
    bool visible = true;
    bool has_image = false;
    bool auto_follow = true;
    std::string target_node_id;         // empty when auto_follow == true
    std::string node_id;                // currently displayed or active broadcasting node ID
    int output_id = 0;                  // currently selected/displayed integer output #
    std::vector<int> available_outputs; // sorted integer output IDs observed for active node in current run
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint32_t source_channels = 0;
    uint32_t texture_width = 0;
    uint32_t texture_height = 0;
    bool has_alpha = false;
    PreviewZoomMode zoom_mode = PreviewZoomMode::Fit;
    int zoom_percent = 100;
    PreviewBackdrop backdrop = PreviewBackdrop::Theme;
    std::string last_error;

    // Lazy handle-v1 state & honest source-vs-texture resolution reporting.
    bool user_hidden = false;            // true when user deliberately hid pane (downloads paused)
    bool has_available_preview = false;  // true when current run has preview metadata (even while hidden/loading)
    bool is_loading = false;             // true while a lazy fetch or decode is queued/in-flight
    bool is_upgrading = false;           // true while upgrading to a higher tier with lower-res texture still shown
    bool is_handle_transport = false;    // true when active output uses lazy handle-v1 transport
    bool source_tier_available = false;  // true when an eligible full source-dimension tier exists
    bool showing_full_resolution = false;// true when displayed texture matches true source dimensions
    uint32_t max_available_tier_width = 0;
    uint32_t max_available_tier_height = 0;
    std::string preview_unavailable;     // human-readable reason when no preview tier is available
    std::string resolution_reason;       // honest explanation when texture < source/requested or upgrading/410
    std::optional<PreviewProducerIdentity> displayed_producer;

    // Active provisional overlay metadata when the dock is currently displaying an interim seek frame.
    // Committed slot 0 remains untouched underneath (reported via displayed_producer when present).
    bool showing_provisional = false;
    uint32_t provisional_slot = kProvisionalDockTextureSlot;
    std::optional<PreviewProducerIdentity> provisional_producer;
};

// Pure-CPU Win32-ready preview controller bridging BackendManager SSE node-broadcasts,
// a single persistent on-demand PreviewWorker (supporting both lazy handle-v1 HTTP fetches
// and legacy inline data URLs), zoom/pan viewport state, and VulkanRenderer.
//
// Guarantees:
//   - Zero Vulkan or Win32 header dependencies (lives in chainner_app_core).
//   - Zero raw BackendManager references (receives immutable loopback port + run token via NodeBroadcastEventView).
//   - Zero worker threads or GPU allocations on idle (starts worker on demand).
//   - Never performs blocking I/O, base64 copies, or WIC decode on the UI or SSE thread.
//   - Preserves all 10+ View Image output metadata entries independently of pixel/URL budgets with zero eager sibling fetches.
//   - Keeps previously valid lower-res texture visible while upgrading the same output to a higher tier.
//   - Safe teardown in any order via std::weak_ptr<NodeBroadcastListener> and explicit shutdown().
//   - Callbacks are never invoked while holding internal mutexes.
class PreviewHost {
public:
    using NotifyCallback = std::function<void()>;
    // Optional off-UI release hook (e.g. [&backend](std::string tok) { backend.release_preview_run(tok); }).
    // BackendManager::invalidate_run_correlation() and request_stop() also release automatically and deduplicate.
    using ReleaseRunCallback = std::function<void(std::string token)>;

    PreviewHost();
    ~PreviewHost();
    PreviewHost(const PreviewHost&) = delete;
    PreviewHost& operator=(const PreviewHost&) = delete;

    // Lifetime-safe weak listener for BackendManager::set_broadcast_listener().
    std::weak_ptr<NodeBroadcastListener> broadcast_listener() const noexcept;

    // Invoked off-UI-thread (with zero internal locks held) whenever a decoded image,
    // metadata update, clear, or preview error becomes ready. Cleared automatically in shutdown().
    void set_notify_callback(NotifyCallback cb);

    // Optional binding to notify the backend to POST /preview/release for an old matching run token
    // when on_document_changed(), on_run_stopped(), or clear_preview() runs (never called under locks).
    void set_release_callback(ReleaseRunCallback cb);

    // Caps decode dimensions to the active GPU's maxImageDimension2D (e.g. VulkanRenderer::max_preview_texture_dimension()).
    void set_max_texture_dimension(uint32_t max_dim);

    // Fallback fit target width (physical px) used when the pane is initially collapsed (!pane_rect.valid())
    // waiting to auto-show on the first broadcast. Default: 512 px (clamped to [256, 4096]).
    void set_default_fit_width_px(uint32_t width_px);
    uint32_t default_fit_width_px() const;

    // Cancels any in-flight fetch, stops the persistent worker, clears callbacks and state. Idempotent.
    void shutdown();

    // Document & run correlation lifecycle (pair with BackendManager::start_run(..., document_revision())).
    uint64_t on_document_changed();
    uint64_t document_revision() const noexcept;
    uint64_t run_revision() const;
    // Pass retain_preview_session = payload.retain_preview_session for isolated gesture renders
    // (InterimSeek and TerminalSeek) so prior committed handle-v1 tokens/ports remain usable.
    void on_run_started(uint64_t run_revision, bool frame_preview = false, bool retain_preview_session = false,
                        const AutomaticSourceTickets* adopted_sources = nullptr);
    void expect_automatic_source(const std::string& node, uint64_t ticket);
    // Revoke the old source's broadcasts and transient frames. Already committed images can
    // remain visible with their original input signature while a replacement is loading.
    uint64_t invalidate_source_preview(const std::string& node, bool keep_committed = false);
    // Authorizes transient interim seek broadcasts for the single shown node in `target`.
    // Arm once before queueing a seek gesture (not re-armed per frame); interim frames render
    // into a short-lived provisional overlay slot without mutating committed metadata/textures.
    bool expect_sized_preview(SizedPreviewTarget target);
    // Close interim ingress and retain an already accepted interim for this exact run until the
    // terminal update takes over. The terminal backend request can start immediately.
    bool retain_sized_preview_for_terminal(
        std::string_view node_id, uint64_t document_revision, uint64_t interim_run_revision);
    // Revoke interim ingress and pending reduced work for this target (or any target if empty).
    // An admitted overlay stays visible until replaced, restored, or no longer in view.
    void clear_sized_preview(std::string_view node_id = {});
    // Discards any provisional overlay and pending staged terminal update for `node_id` so the
    // untouched committed GPU texture (or initial empty state) is shown again. Call on gesture
    // cancel, terminal failure, or navigation away.
    bool restore_sized_preview(std::string_view node_id, uint64_t document_revision);
    // Stop can finish the one already-requested visible inline frame whose handle was published.
    std::string pending_inline_stop_handle(uint64_t run_revision) const;
    void on_run_stopped(std::string_view pending_inline_handle);
    void clear_preview();

    // Node & integer output selection:
    //   - Empty target_node_id enables auto-follow (follows latest broadcasting image node).
    //   - sync_selection_from_graph() pins a selected View/large-image node, or auto-follows when none is selected.
    bool set_selected_target(std::string_view node_id, std::optional<int> output_id = std::nullopt);
    bool sync_selection_from_graph(const GraphStore& store, const SchemaCatalog& catalog);
    bool set_selected_output(int output_id);
    bool cycle_selected_output(int delta = 1);

    // Pane geometry, visibility, deliberate user-hide, zoom/pan, and RGBA backdrop controls.
    // Note: Win32 hosts passing physical client coordinates should pass dpi_scale = 1.0.
    bool set_pane_rect(const PaneRect& rect, double dpi_scale = 1.0);
    PaneRect pane_rect() const;

    // Controls rendering of the preview pane (auto-show collapsed panes may leave user_hidden == false).
    bool set_visible(bool visible);
    bool is_visible() const;

    // Separate indication for a deliberately user-hidden pane:
    //   - When true: suppresses handle-v1 downloads and cancels any in-flight fetch while STILL
    //     recording all available outputs and setting display_info().has_available_preview = true.
    //   - When changed back to false: immediately triggers a lazy fetch for the selected output.
    bool set_user_hidden(bool hidden);
    bool is_user_hidden() const;

    bool set_fit();
    bool set_actual_size_1to1();
    bool zoom_at(double cursor_x, double cursor_y, double factor);
    bool pan_by(double dx, double dy);
    bool set_backdrop(PreviewBackdrop backdrop);
    PreviewBackdrop cycle_backdrop();
    void set_draw_style(
        PreviewLayer layer,
        float corner_radius_px = 0.0f,
        float border_width_px = 1.0f,
        bool draw_empty_background = true,
        bool apply_scissor = true
    );

    // Lock-free monotonic revision for host dirty tracking.
    uint64_t ui_revision() const noexcept;

    // Non-blocking UI-thread poll: drains any ready decoded image, clear, or decode error for VulkanRenderer.
    PreviewPollResult poll_for_renderer();

    // Refreshes the requested slot keys and drains any decoded card image without waiting.
    // A nonempty return is the completed or abandoned Stop lease to release.
    std::string update_inline_previews(const InlinePreviewRequests& requests, InlinePreviewFrames& frames);
    // Copy node/output keys only when a broadcast changes the retained inventory.
    void refresh_image_inventory(uint64_t& revision, std::vector<NodePreviewInventory>& inventory) const;
    // Inspect a committed image that ordinary inline loading could fetch.
    std::optional<InlinePreviewSource> committed_inline_source(const std::string& node_id, int output_id) const;

    // Builds PreviewDrawParams for the current frame. Returns false if hidden, pane invalid, or no image uploaded.
    // Guards 1:1 full-resolution draws by snapping image_rect to exact physical integer pixel edges.
    bool build_draw_params(
        uint32_t viewport_width,
        uint32_t viewport_height,
        PreviewDrawParams& out_params,
        const PreviewProducerIdentity* expected = nullptr
    ) const;

    // Lightweight metadata snapshot for pane header/footer UI (zero pixel/base64 copies).
    PreviewDisplayInfo display_info() const;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace cn::app::preview
