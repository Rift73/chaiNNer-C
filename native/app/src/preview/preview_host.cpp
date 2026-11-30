#include "preview/preview_host.hpp"

#include "preview/preview_payload.hpp"
#include "preview/preview_worker.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace cn::app::preview {
namespace {

constexpr size_t kMaxLegacyCachedOutputs = 16u;
constexpr size_t kMaxCachedUrlBytes = 16u * 1024u * 1024u;
constexpr size_t kMaxSingleCachedEntryBytes = 8u * 1024u * 1024u;
constexpr size_t kMaxMetadataNodes = kFirstVsviewTextureSlot + 4u; // Retain focused and in-flight image producers too.
constexpr size_t kMaxMetadataOutputsPerNode = 32u;
// Bounded per-run tombstone histories for previously evicted opaque handles (resident handles retain
// their own terminal 410 and per-tier 422 directly until replaced, independent of these caps).
constexpr size_t kMaxEvictedHandleHistory = 128u;
constexpr size_t kMaxRejectedTierHistory = 256u;
constexpr uint32_t kDefaultCollapsedFitWidthPx = 512u;
constexpr uint64_t kInlineResidentPixels = 64u * 1024u * 1024u; // 256 MiB of live RGBA card images

uint64_t texture_pixels(const PreviewTextureMetadata& texture) noexcept {
    return texture.valid ? static_cast<uint64_t>(texture.texture_width) * texture.texture_height : 0u;
}

bool is_view_or_preview_schema(const NodeRecord& node, const SchemaCatalog& catalog) noexcept {
    if (node.schema_id == "chainner:image:view") {
        return true;
    }
    if (const NodeSchema* schema = catalog.find(node.schema_id)) {
        for (const auto& out : schema->outputs) {
            if (out.kind == "large-image") {
                return true;
            }
        }
    }
    return false;
}

std::string dims_str(uint32_t w, uint32_t h) {
    return std::to_string(w) + "x" + std::to_string(h);
}

std::string format_410_with_lower_res(std::string_view factual_reason, uint32_t tex_w, uint32_t tex_h) {
    std::string_view detail = factual_reason;
    while (!detail.empty() && (detail.back() == '.' || detail.back() == ' ')) {
        detail.remove_suffix(1);
    }
    if (detail.empty()) {
        return "Higher-resolution preview tier is no longer cached on backend (HTTP 410); showing "
            + dims_str(tex_w, tex_h) + " preview.";
    }
    return "Higher-resolution preview tier unavailable ("
        + std::string(detail)
        + "); showing " + dims_str(tex_w, tex_h) + " preview.";
}

} // namespace

class PreviewHost::Impl final
    : public NodeBroadcastListener
    , public std::enable_shared_from_this<PreviewHost::Impl> {
public:
    struct RejectedTierRecord {
        uint32_t width = 0;
        uint32_t height = 0;
        std::string reason;
    };

    // Compact per-output metadata preserved independently of any pixel/URL byte budget
    // (guarantees all 10+ outputs of View Image remain enumerable and switchable).
    // Resident immutable handles retain terminal 410 and per-tier 422 directly until replaced.
    struct OutputMetadataEntry {
        std::string node_id;
        int output_id = 0;
        PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
        uint32_t source_width = 0;
        uint32_t source_height = 0;
        uint32_t source_channels = 0;
        std::string preview_handle;
        std::vector<PreviewTierDescriptor> tiers;
        std::string preview_unavailable;
        uint64_t run_revision = 0;
        uint64_t output_version = 0;
        uint64_t first_output_version = 0;
        uint64_t input_signature = 0;
        uint64_t last_touched_seq = 0;
        bool handle_evicted_410 = false;
        bool handle_retired = false;
        // Original owning session coordinates for HandleV1 entries (preserved across
        // isolated retainPreviewSession seek gestures so unfetched siblings remain usable).
        std::string run_token;
        uint16_t backend_port = 0;
        std::string evicted_reason;
        std::vector<RejectedTierRecord> rejected_tiers_422;
    };

    struct NodeMetadataBucket {
        std::vector<OutputMetadataEntry> outputs;
        uint64_t last_touched_seq = 0;
    };

    struct EvictedHandleEntry {
        std::string preview_handle;
        std::string reason;
    };

    struct RejectedTierHistoryEntry {
        std::string preview_handle;
        uint32_t width = 0;
        uint32_t height = 0;
        std::string reason;
    };

    struct UpsertMetaResult {
        bool replayed_same_handle = false;
        uint64_t output_version = 0;
    };

    struct LegacyCachedTier {
        PreviewTierDescriptor descriptor;
        std::shared_ptr<const std::string> data_url;

        size_t payload_bytes() const noexcept {
            return data_url ? data_url->size() : 0u;
        }
    };

    struct PreparedOutput {
        int output_id = 0;
        PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
        uint32_t source_width = 0;
        uint32_t source_height = 0;
        uint32_t source_channels = 0;
        // HandleV1 cheap immutable metadata (zero pixel/base64 copies):
        std::string preview_handle;
        std::vector<PreviewTierDescriptor> tiers;
        std::string preview_unavailable;
        // LegacyDataUrl fallback:
        uint32_t legacy_tier_width = 0;
        uint32_t legacy_tier_height = 0;
        PreviewImageFormat legacy_format = PreviewImageFormat::Png;
        std::shared_ptr<const std::string> legacy_data_url;
        std::vector<LegacyCachedTier> legacy_tiers;
        bool legacy_tier_too_large = false;
    };

    struct ActiveSizedPreview {
        std::string node_id;
        uint64_t document_revision = 0;
        uint64_t run_revision = 0;
        uint64_t min_run_revision = 0;
        uint64_t latest_gesture_run_rev = 0;
        uint64_t source_ticket = 0;
        std::optional<int> output_id;
    };

    struct LegacyCachedOutput {
        std::string node_id;
        int output_id = 0;
        uint64_t output_version = 0;
        mutable uint64_t lru_seq = 0;
        size_t bytes = 0;
        std::vector<LegacyCachedTier> tiers;

        const LegacyCachedTier* find(const PreviewTierDescriptor& descriptor) const noexcept {
            const auto tier = std::ranges::find(tiers, descriptor, &LegacyCachedTier::descriptor);
            return tier == tiers.end() ? nullptr : &*tier;
        }
    };

    // Single latest interim seek broadcast held strictly outside committed metadata/legacy cache.
    struct ProvisionalOutput {
        int output_id = 0;
        uint32_t source_width = 0;
        uint32_t source_height = 0;
        uint32_t source_channels = 0;
        uint64_t input_signature = 0;
        std::vector<LegacyCachedTier> tiers;
        bool has_one_shot_tiers = false;
    };

    struct ProvisionalBroadcast {
        std::string node_id;
        uint64_t document_revision = 0;
        uint64_t run_revision = 0;
        uint64_t source_ticket = 0;
        uint64_t version = 0;
        bool retained_for_terminal = false;
        std::vector<ProvisionalOutput> outputs;
    };

    // Full terminal seek broadcast staged until WIC decode & admission succeed so a failed or
    // cancelled terminal update never mutates committed metadata, GPU slots, or unfetched handles.
    struct StagedTerminalNode {
        std::string node_id;
        uint64_t document_revision = 0;
        uint64_t run_revision = 0;
        uint64_t source_ticket = 0;
        uint64_t input_signature = 0;
        uint64_t staged_version = 0;
        std::vector<PreparedOutput> outputs;
        std::vector<int> cleared_output_ids;
    };

    struct VisibleInlineTarget {
        size_t slot = 0;
        std::string node_id;
        int output_id = 0;
        float width_px = 0.0f;
        uint64_t pixel_budget = UINT64_MAX;
        size_t compare_anchor = 0u;
        bool live_view = false;
    };

    struct SeekDecodeViews {
        bool dock = false;
        bool primary = false;
        bool secondary = false;

        bool inline_view() const noexcept { return primary || secondary; }
        bool any() const noexcept { return dock || inline_view(); }
    };

    struct ProvisionalWorkerJob {
        enum class Kind : uint8_t {
            None,
            InterimDock,
            InterimInline,
            TerminalDock,
            TerminalInline,
        };
        Kind kind = Kind::None;
        uint64_t job_seq = 0;
        std::string node_id;
        int output_id = 0;
        uint64_t source_version = 0;
        uint64_t owner_run_revision = 0;
        PreviewTierDescriptor tier;
        SeekDecodeViews one_shot_views{};
        bool follows_terminal_admission = false;
    };

    // One body for the active seek decode, outside the reusable small URL cache.
    // The mailbox takes ownership as soon as it can submit the decode.
    struct OneShotSeekDecode {
        std::string node_id;
        int output_id = 0;
        uint64_t version = 0;
        uint64_t run_revision = 0;
        uint32_t source_width = 0;
        uint32_t source_height = 0;
        uint32_t source_channels = 0;
        bool terminal = false;
        SeekDecodeViews views;
        LegacyCachedTier tier;
        bool follows_terminal_admission = false;
    };

    struct SeekDecodeSelection {
        const ParsedImageOutputView* output = nullptr;
        const ParsedPreviewTierView* tier = nullptr;
        bool operator==(const SeekDecodeSelection&) const noexcept = default;
    };
    using SeekDecodeSelections = std::array<SeekDecodeSelection, 3>; // dock, comparison A, comparison B

    struct ReadyOverlayUpload {
        DecodedPreviewImage image;
        uint64_t input_signature = 0;
    };

    struct ActiveFetchState {
        bool active = false;
        std::string node_id;
        int output_id = 0;
        uint64_t output_version = 0;
        std::string preview_handle;
        uint32_t tier_width = 0;
        uint32_t tier_height = 0;
        PreviewImageFormat format = PreviewImageFormat::Png;
    };

    struct InlineFetch {
        size_t slot = 0u;
        PreviewProducerIdentity producer;
        PreviewTierDescriptor tier;
        std::string error = {};
    };

    void attach_worker_callback() {
        const std::weak_ptr<Impl> weak = shared_from_this();
        const auto notify = [weak]() {
            if (auto self = weak.lock()) {
                self->on_worker_notify();
            }
        };
        worker_.set_notify_callback(notify);
        inline_worker_.set_notify_callback(notify);
        provisional_worker_.set_notify_callback(notify);
    }

    void set_notify_callback(NotifyCallback cb) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            notify_cb_ = nullptr;
            return;
        }
        notify_cb_ = std::move(cb);
    }

    void set_release_callback(ReleaseRunCallback cb) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            release_cb_ = nullptr;
            return;
        }
        release_cb_ = std::move(cb);
    }

    void set_max_texture_dimension(uint32_t max_dim) {
        if (max_dim == 0u) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return;
        }
        const uint32_t clamped = std::clamp(max_dim, 256u, 8192u);
        limits_.max_decode_dimension = clamped;
        const uint64_t max_pixels = std::min<uint64_t>(
            static_cast<uint64_t>(clamped) * static_cast<uint64_t>(clamped),
            67108864ULL
        );
        limits_.max_decode_pixels = max_pixels;
        limits_.max_decoded_bytes = max_pixels * 4ULL;
        worker_.set_limits(limits_);
        inline_worker_.set_limits(limits_);
        provisional_worker_.set_limits(limits_);
        maybe_request_active_tier_locked(true);
    }

    void set_default_fit_width_px(uint32_t width_px) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return;
        }
        const uint32_t clamped = std::clamp(width_px, 256u, 4096u);
        if (default_fit_width_px_ == clamped) {
            return;
        }
        default_fit_width_px_ = clamped;
        if (!pane_rect_.valid()) {
            sync_worker_context_locked();
            maybe_request_active_tier_locked(true);
        }
    }

    uint32_t default_fit_width_px() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return default_fit_width_px_;
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return;
            }
            shutting_down_ = true;
            notify_cb_ = nullptr;
            release_cb_ = nullptr;
            clear_current_run_state_locked();
            displayed_meta_ = PreviewTextureMetadata{};
            pending_gpu_clear_ = false;
            pending_provisional_dock_gpu_clear_ = false;
            pending_provisional_inline_gpu_clear_ = false;
            has_unreported_error_ = false;
            last_error_.clear();
        }
        // Always cancel/stop/join workers outside mutex_ to prevent any deadlock with on_worker_notify().
        worker_.stop();
        inline_worker_.stop();
        provisional_worker_.stop();
    }

    uint64_t on_document_changed() {
        std::string token_to_release;
        ReleaseRunCallback rel_cb;
        uint64_t next_doc = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return doc_rev_atomic_.load(std::memory_order_acquire);
            }
            token_to_release = std::move(committed_handle_token_);
            committed_handle_token_.clear();
            committed_handle_port_ = 0u;
            rel_cb = release_cb_;

            ++current_doc_rev_;
            doc_rev_atomic_.store(current_doc_rev_, std::memory_order_release);
            next_doc = current_doc_rev_;
            current_run_rev_ = 0;
            revoked_run_rev_ = 0;
            committed_handle_run_rev_ = 0;
            revoked_ordinary_run_rev_ = 0;
            dock_worker_run_rev_ = 0;
            source_gates_.clear();
            ++selection_rev_;
            target_node_id_.clear();
            target_output_id_.reset();
            discard_all_provisional_state_locked(/*emit_gpu_clear=*/true);
            clear_current_run_state_locked();
            displayed_meta_ = PreviewTextureMetadata{};
            viewport_.reset_fit();
            pending_gpu_clear_ = true;
            has_unreported_error_ = false;
            last_error_.clear();
            worker_.clear_pending_and_ready();
            sync_worker_context_locked();
            bump_ui_revision_locked();
        }
        if (rel_cb && !token_to_release.empty()) {
            rel_cb(std::move(token_to_release));
        }
        return next_doc;
    }

    uint64_t document_revision() const noexcept {
        return doc_rev_atomic_.load(std::memory_order_acquire);
    }

    uint64_t run_revision() const {
        std::lock_guard lock(mutex_);
        return current_run_rev_;
    }

    void expect_automatic_source(const std::string& node, uint64_t ticket) {
        std::lock_guard lock(mutex_);
        if (!shutting_down_) {
            auto& gate = source_gates_[node];
            gate.ticket = ticket;
            gate.adopted_run = 0;
        }
    }

    uint64_t invalidate_source_preview(const std::string& node, bool keep_committed) {
        std::lock_guard lock(mutex_);
        auto& gate = source_gates_[node];
        gate.ticket = 0;
        gate.revoked_run = std::max(gate.revoked_run, current_run_rev_);
        discard_provisional_for_node_locked(node, /*emit_gpu_clear=*/true);
        if (sized_preview_ && sized_preview_->node_id == node) {
            sized_preview_.reset();
        }
        if (!keep_committed) {
            if (const auto entry = output_meta_by_node_.find(node); entry != output_meta_by_node_.end()) {
                for (const auto& output : entry->second.outputs) erase_legacy_cached_output_locked(node, output.output_id);
                output_meta_by_node_.erase(entry);
                image_inventory_revision_.fetch_add(1u, std::memory_order_release);
            }
            if (latest_broadcast_node_id_ == node) {
                latest_broadcast_node_id_.clear();
                latest_broadcast_output_id_.reset();
            }
            if (active_fetch_.node_id == node) active_fetch_ = {};
            if (displayed_meta_.valid && displayed_meta_.producer.node_id == node) {
                displayed_meta_ = {};
                pending_gpu_clear_ = true;
            }
            if (active_node_id_ == node) {
                active_node_id_.clear();
                active_output_id_.reset();
            }
        }
        const auto revoked = gate.revoked_run;
        if (revoked == 0) source_gates_.erase(node);
        bump_ui_revision_locked();
        return revoked;
    }

    bool expect_sized_preview(SizedPreviewTarget target) {
        if (target.node_id.empty()) {
            return false;
        }
        if (target.output_id.has_value() && *target.output_id < 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_ || target.document_revision != current_doc_rev_) {
            return false;
        }
        // Release the visible overlay when the new arm changes its target.
        if (provisional_broadcast_
            && (provisional_broadcast_->node_id != target.node_id
                || (target.output_id.has_value()
                    && std::ranges::none_of(provisional_broadcast_->outputs, [&](const ProvisionalOutput& o) {
                        return o.output_id == *target.output_id;
                    })))) {
            discard_all_provisional_state_locked(/*emit_gpu_clear=*/true);
            bump_ui_revision_locked();
        } else if ((provisional_dock_meta_.valid && (provisional_dock_meta_.producer.node_id != target.node_id
                        || (target.output_id.has_value() && provisional_dock_meta_.producer.output_id != *target.output_id)))
                   || (provisional_inline_meta_.valid && (provisional_inline_meta_.producer.node_id != target.node_id
                        || (target.output_id.has_value() && provisional_inline_meta_.producer.output_id != *target.output_id)))) {
            discard_all_provisional_state_locked(/*emit_gpu_clear=*/true);
            bump_ui_revision_locked();
        } else if (provisional_broadcast_ && provisional_broadcast_->retained_for_terminal) {
            discard_pending_interim_locked();
            bump_ui_revision_locked();
        }
        // Any stale un-admitted staged terminal decode for the newly armed node is superseded by this gesture.
        if (staged_terminals_.erase(target.node_id) > 0u
            && provisional_job_.has_value()
            && provisional_job_->node_id == target.node_id
            && (provisional_job_->kind == ProvisionalWorkerJob::Kind::TerminalDock
                || provisional_job_->kind == ProvisionalWorkerJob::Kind::TerminalInline)) {
            provisional_worker_.clear_pending_and_ready();
            provisional_job_.reset();
        }

        ActiveSizedPreview next{};
        next.node_id = std::move(target.node_id);
        next.document_revision = target.document_revision;
        next.source_ticket = target.source_ticket;
        next.output_id = target.output_id;
        if (next.source_ticket != 0u) {
            next.run_revision = 0u;
            next.min_run_revision = 0u;
            next.latest_gesture_run_rev = 0u;
            auto& gate = source_gates_[next.node_id];
            gate.ticket = next.source_ticket;
            gate.adopted_run = 0;
        } else {
            next.run_revision = target.run_revision;
            next.min_run_revision = (target.run_revision != 0u)
                ? target.run_revision
                : (std::max(current_run_rev_, revoked_run_rev_) + 1u);
            next.latest_gesture_run_rev = 0u;
        }
        sized_preview_ = std::move(next);
        return true;
    }

    bool retain_sized_preview_for_terminal(
        std::string_view node_id, uint64_t document_revision, uint64_t interim_run_revision
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_ || document_revision != current_doc_rev_
            || interim_run_revision == 0u || interim_run_revision != current_run_rev_
            || !matches_sized_preview_locked(node_id, false, interim_run_revision, 0u)) {
            return false;
        }

        // A broadcast still parsing outside this lock will fail its second ingress check.
        sized_preview_.reset();
        if (!provisional_broadcast_ || provisional_broadcast_->node_id != node_id
            || provisional_broadcast_->document_revision != document_revision
            || provisional_broadcast_->run_revision != interim_run_revision) {
            return false;
        }

        provisional_broadcast_->retained_for_terminal = true;
        // An older frame may already be visible. Keep it until this decode or Full takes over.
        const auto discard_older = [version = provisional_broadcast_->version](std::optional<ReadyOverlayUpload>& pending) {
            if (pending && pending->image.producer.output_version != version) {
                pending.reset();
            }
        };
        discard_older(pending_provisional_dock_upload_);
        discard_older(pending_provisional_inline_upload_);
        return true;
    }

    void clear_sized_preview(std::string_view node_id) {
        NotifyCallback cb_to_call;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (sized_preview_ && (node_id.empty() || sized_preview_->node_id == node_id)) {
                sized_preview_.reset();
            }
            if (provisional_broadcast_ && (node_id.empty() || provisional_broadcast_->node_id == node_id)) {
                discard_pending_interim_locked();
                maybe_submit_provisional_decode_locked();
                bump_ui_revision_locked();
                cb_to_call = notify_cb_;
            }
        }
        if (cb_to_call) cb_to_call();
    }

    bool restore_sized_preview(std::string_view node_id, uint64_t document_revision) {
        if (node_id.empty()) {
            return false;
        }
        NotifyCallback cb_to_call;
        bool restored_any = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_ || document_revision != current_doc_rev_) {
                return false;
            }
            if (sized_preview_ && sized_preview_->node_id == node_id) {
                sized_preview_.reset();
            }
            const std::string node_id_str(node_id);
            restored_any = discard_provisional_for_node_locked(node_id_str, /*emit_gpu_clear=*/true);
            if (!restored_any) {
                return false;
            }

            // Prior committed GPU texture in slot 0 / slots 1..N and prior committed HandleV1
            // metadata (including unfetched siblings) were never mutated; re-check dock tier
            // only if the viewport changed while the provisional overlay was shown.
            const bool dock_watches_node =
                (displayed_meta_.valid && displayed_meta_.producer.node_id == node_id_str)
                || target_node_id_ == node_id_str
                || (target_node_id_.empty() && active_node_id_ == node_id_str);
            if (dock_watches_node) {
                maybe_request_active_tier_locked(true);
            }

            bump_ui_revision_locked();
            cb_to_call = notify_cb_;
        }
        if (cb_to_call) {
            cb_to_call();
        }
        return restored_any;
    }

    void on_run_started(uint64_t run_revision, bool frame_preview, bool retain_preview_session,
                        const AutomaticSourceTickets* adopted_sources) {
        if (run_revision == 0u) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return;
        }
        // Resuming a paused run or receiving an already auto-advanced verified broadcast
        // keeps the same run_revision; do not discard live data for the same run.
        if (run_revision <= current_run_rev_) {
            return;
        }
        advance_run_locked(run_revision, frame_preview, retain_preview_session, adopted_sources);
    }

    void advance_run_locked(uint64_t run_revision, bool frame_preview, bool retain_preview_session,
                            const AutomaticSourceTickets* adopted_sources) {
        const bool matches_armed_run = sized_preview_.has_value()
            && sized_preview_->source_ticket == 0u
            && ((sized_preview_->run_revision != 0u && run_revision == sized_preview_->run_revision)
                || (sized_preview_->run_revision == 0u && run_revision >= sized_preview_->min_run_revision));
        const bool effective_retain = retain_preview_session || (frame_preview && matches_armed_run);

        current_run_rev_ = run_revision;
        frame_preview_run_ = frame_preview;
        queued_seek_decodes_.clear();

        if (effective_retain) {
            if (!stopped_inline_preview_token_.empty()) {
                inline_worker_.clear_pending_and_ready();
                inline_fetch_.reset();
            }
            // Isolated retainPreviewSession gesture render (interim or full terminal):
            // NEVER retire or revoke prior committed HandleV1 metadata, unfetched siblings,
            // committed_handle_token_/port_, or in-flight committed fetches.
            if (sized_preview_) {
                if (sized_preview_->source_ticket != 0u
                    || (sized_preview_->run_revision != 0u && sized_preview_->run_revision < run_revision)) {
                    sized_preview_.reset();
                } else if (sized_preview_->run_revision == 0u && run_revision >= sized_preview_->min_run_revision) {
                    sized_preview_->latest_gesture_run_rev = std::max(
                        sized_preview_->latest_gesture_run_rev, run_revision);
                }
            }
            has_unreported_error_ = false;
            last_error_.clear();
            bump_ui_revision_locked();
            return;
        }

        // Ordinary non-retained run supersedes prior handles and clears any active provisional overlay.
        discard_all_provisional_state_locked(/*emit_gpu_clear=*/true);
        sized_preview_.reset();
        committed_handle_run_rev_ = run_revision;
        dock_worker_run_rev_ = run_revision;
        for (auto it = source_gates_.begin(); it != source_gates_.end();) {
            auto& [node, gate] = *it;
            if (adopted_sources && gate.ticket != 0u) {
                const auto adopted = adopted_sources->find(node);
                if (adopted != adopted_sources->end() && adopted->second == gate.ticket) {
                    gate.adopted_run = run_revision;
                    ++it;
                    continue;
                }
            }
            if (gate.revoked_run < run_revision) {
                it = source_gates_.erase(it);
            } else {
                gate.ticket = 0;
                ++it;
            }
        }
        // Keep fully admitted visible pixels and latest valid metadata on screen until the
        // new run broadcasts replacement frames (matching stock outputDataMap retention),
        // while immediately cancelling outstanding fetches and retiring old backend handles.
        retire_active_run_keep_admitted_locked(nullptr);
        has_unreported_error_ = false;
        last_error_.clear();
        sync_worker_context_locked();
        const auto& dock_node = target_node_id_.empty() ? active_node_id_ : target_node_id_;
        if (has_adopted_source_gate_locked(dock_node)) maybe_request_active_tier_locked(true);
        bump_ui_revision_locked();
    }

    bool has_adopted_source_gate_locked(const std::string& node) const noexcept {
        const auto gate = source_gates_.find(node);
        return gate != source_gates_.end() && gate->second.ticket != 0u
            && gate->second.adopted_run != 0u && gate->second.adopted_run == current_run_rev_;
    }

    std::string pending_inline_stop_handle(uint64_t run_revision) const {
        std::lock_guard lock(mutex_);
        if (!inline_fetch_ || committed_handle_token_.empty()) return {};
        const auto slot = inline_fetch_->slot;
        const auto& producer = inline_fetch_->producer;
        const auto* meta = find_output_meta_locked(producer.node_id, producer.output_id);
        if (!meta || producer.run_revision != run_revision || producer.preview_handle.empty()
            || !inline_lease_matches_locked(producer, meta) || !can_fetch_entry_locked(*meta)) {
            return {};
        }
        const auto target = std::ranges::find(visible_inline_targets_, slot, &VisibleInlineTarget::slot);
        if (target == visible_inline_targets_.end() || !target->live_view
            || target->node_id != producer.node_id || target->output_id != producer.output_id) {
            return {};
        }
        if (slot < inline_textures_.size()) {
            const auto& texture = inline_textures_[slot];
            if (texture.valid && (inline_lease_matches_locked(texture.producer, meta)
                || keeps_previous_frame_locked(texture.producer, meta))) {
                return {};
            }
        }
        return producer.preview_handle;
    }

    void on_run_stopped(std::string_view pending_inline_handle) {
        std::string token_to_release;
        ReleaseRunCallback rel_cb;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return;
            }
            rel_cb = release_cb_;

            revoked_run_rev_ = std::max(revoked_run_rev_, current_run_rev_);
            revoked_ordinary_run_rev_ = std::max(revoked_ordinary_run_rev_, committed_handle_run_rev_);
            frame_preview_run_ = false;
            discard_all_provisional_state_locked(/*emit_gpu_clear=*/true);
            sized_preview_.reset();
            for (auto& [_, gate] : source_gates_) gate.ticket = 0;
            const bool keep_pending = !pending_inline_handle.empty() && inline_fetch_
                && inline_fetch_->producer.preview_handle == pending_inline_handle
                && inline_lease_matches_locked(inline_fetch_->producer,
                    find_output_meta_locked(inline_fetch_->producer.node_id, inline_fetch_->producer.output_id));
            // Reject late broadcasts. The one matching pending visible fetch can finish
            // against the stopped server handle; all resident pixels keep their usual leases.
            retire_active_run_keep_admitted_locked(&token_to_release,
                keep_pending ? pending_inline_handle : std::string_view{});
            if (keep_pending) stopped_inline_preview_token_ = std::exchange(token_to_release, {});
            has_unreported_error_ = false;
            last_error_.clear();
            sync_worker_context_locked();
            bump_ui_revision_locked();
        }
        if (rel_cb && !token_to_release.empty()) {
            rel_cb(std::move(token_to_release));
        }
    }

    void clear_preview() {
        std::string token_to_release;
        ReleaseRunCallback rel_cb;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return;
            }
            token_to_release = std::move(committed_handle_token_);
            committed_handle_token_.clear();
            committed_handle_port_ = 0u;
            rel_cb = release_cb_;

            revoked_run_rev_ = std::max(revoked_run_rev_, current_run_rev_);
            revoked_ordinary_run_rev_ = std::max(revoked_ordinary_run_rev_, committed_handle_run_rev_);
            dock_worker_run_rev_ = current_run_rev_;
            for (auto& [_, gate] : source_gates_) gate.ticket = 0;
            discard_all_provisional_state_locked(/*emit_gpu_clear=*/true);
            clear_current_run_state_locked();
            displayed_meta_ = PreviewTextureMetadata{};
            viewport_.reset_fit();
            pending_gpu_clear_ = true;
            has_unreported_error_ = false;
            last_error_.clear();
            worker_.clear_pending_and_ready();
            sync_worker_context_locked();
            bump_ui_revision_locked();
        }
        if (rel_cb && !token_to_release.empty()) {
            rel_cb(std::move(token_to_release));
        }
    }

    bool set_selected_target(std::string_view node_id, std::optional<int> output_id) {
        if (output_id.has_value() && *output_id < 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return false;
        }
        if (target_node_id_ == node_id && target_output_id_ == output_id) {
            return false;
        }
        target_node_id_ = std::string(node_id);
        target_output_id_ = output_id;
        return apply_selection_change_locked();
    }

    bool sync_selection_from_graph(const GraphStore& store, const SchemaCatalog& catalog) {
        std::string desired_node_id;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return false;
            }
            for (const NodeRecord& n : store.nodes()) {
                if (!n.selected) {
                    continue;
                }
                if (is_view_or_preview_schema(n, catalog)
                    || output_meta_by_node_.find(n.id) != output_meta_by_node_.end()) {
                    desired_node_id = n.id;
                    break;
                }
            }
            // If the selected View node did not change, preserve any explicit output # selection.
            if (desired_node_id == target_node_id_) {
                return false;
            }
            target_node_id_ = std::move(desired_node_id);
            target_output_id_.reset();
            return apply_selection_change_locked();
        }
    }

    bool set_selected_output(int output_id) {
        if (output_id < 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return false;
        }
        if (target_output_id_.has_value() && *target_output_id_ == output_id) {
            return false;
        }
        target_output_id_ = output_id;
        return apply_selection_change_locked();
    }

    bool cycle_selected_output(int delta) {
        if (delta == 0) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return false;
        }
        const std::string& focus_node = !target_node_id_.empty()
            ? target_node_id_
            : (!active_node_id_.empty() ? active_node_id_ : latest_broadcast_node_id_);
        if (focus_node.empty()) {
            return false;
        }
        const auto it = output_meta_by_node_.find(focus_node);
        if (it == output_meta_by_node_.end() || it->second.outputs.size() <= 1u) {
            return false;
        }
        const auto& outs = it->second.outputs;
        int cur_id = outs.front().output_id;
        if (target_output_id_.has_value()) {
            cur_id = *target_output_id_;
        } else if (displayed_meta_.valid && displayed_meta_.producer.node_id == focus_node) {
            cur_id = displayed_meta_.producer.output_id;
        } else if (active_output_id_.has_value()) {
            cur_id = *active_output_id_;
        }

        size_t cur_idx = 0;
        for (size_t i = 0; i < outs.size(); ++i) {
            if (outs[i].output_id == cur_id) {
                cur_idx = i;
                break;
            }
        }
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(outs.size());
        std::ptrdiff_t next = (static_cast<std::ptrdiff_t>(cur_idx) + static_cast<std::ptrdiff_t>(delta)) % n;
        if (next < 0) {
            next += n;
        }
        const int next_id = outs[static_cast<size_t>(next)].output_id;
        if (target_output_id_.has_value() && *target_output_id_ == next_id) {
            return false;
        }
        target_output_id_ = next_id;
        return apply_selection_change_locked();
    }

    bool set_pane_rect(const PaneRect& rect, double dpi_scale) {
        const double safe_dpr = (std::isfinite(dpi_scale) && dpi_scale > 0.0) ? dpi_scale : 1.0;
        std::lock_guard<std::mutex> lock(mutex_);
        if (pane_rect_ == rect && std::abs(dpi_scale_ - safe_dpr) <= 1e-6) {
            return false;
        }
        pane_rect_ = rect;
        dpi_scale_ = safe_dpr;
        sync_worker_context_locked();
        // Resize may require a higher tier; keep previously valid lower-res texture visible during upgrade.
        if (!refresh_provisional_dock_tier_locked()) {
            maybe_request_active_tier_locked(true);
        }
        bump_ui_revision_locked();
        return true;
    }

    PaneRect pane_rect() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pane_rect_;
    }

    bool set_visible(bool visible) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (visible_ == visible) {
            return false;
        }
        visible_ = visible;
        if (!visible_) {
            clear_provisional_dock_overlay_locked(/*emit_gpu_clear=*/true);
            prune_unshown_seek_decodes_locked();
        } else if (!user_hidden_) {
            if (!refresh_provisional_dock_tier_locked()) {
                maybe_request_active_tier_locked(true);
            }
        }
        bump_ui_revision_locked();
        return true;
    }

    bool is_visible() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return visible_;
    }

    bool set_user_hidden(bool hidden) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (user_hidden_ == hidden) {
            return false;
        }
        user_hidden_ = hidden;
        if (user_hidden_) {
            // Suppress downloads and abort any in-flight fetch immediately while preserving
            // all output metadata entries so available outputs stay represented.
            active_fetch_ = ActiveFetchState{};
            worker_.clear_pending_and_ready();
            clear_provisional_dock_overlay_locked(/*emit_gpu_clear=*/true);
            prune_unshown_seek_decodes_locked();
        } else {
            // Pane unhidden: keep previously valid texture ONLY if it still matches the latest
            // immutable output version/handle; otherwise clear stale frame before fetching.
            const OutputMetadataEntry* focused = resolve_focused_meta_locked();
            const bool keep_current = displayed_meta_.valid && focused != nullptr
                && displayed_meta_.producer.document_revision == current_doc_rev_
                && ((displayed_meta_.producer.run_revision == focused->run_revision
                        && displayed_meta_.producer.node_id == focused->node_id
                        && displayed_meta_.producer.output_id == focused->output_id
                        && displayed_meta_.producer.output_version == focused->output_version
                        && (focused->transport != PreviewTransportKind::HandleV1
                            || displayed_meta_.producer.preview_handle == focused->preview_handle))
                    || (focused->handle_retired
                        && keeps_previous_frame_locked(displayed_meta_.producer, focused)));
            if (!keep_current && displayed_meta_.valid) {
                displayed_meta_ = PreviewTextureMetadata{};
                pending_gpu_clear_ = true;
            }
            if (!refresh_provisional_dock_tier_locked()) {
                maybe_request_active_tier_locked(keep_current);
            }
        }
        bump_ui_revision_locked();
        return true;
    }

    bool is_user_hidden() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return user_hidden_;
    }

    bool set_fit() {
        std::lock_guard<std::mutex> lock(mutex_);
        const PreviewViewport before = viewport_;
        viewport_.reset_fit();
        const bool viewport_changed = (viewport_ != before);
        if (viewport_changed) {
            sync_worker_context_locked();
        }
        // Same-mode Fit allows deliberate retry after transient 503/timeout while
        // still coalescing live in-flight fetches, already-displayed tiers, and 410/422 tombstones.
        const bool queued = refresh_provisional_dock_tier_locked()
            ? true
            : maybe_request_active_tier_locked(true);
        if (!viewport_changed && !queued) {
            return false;
        }
        if (queued) {
            last_error_.clear();
            has_unreported_error_ = false;
        }
        bump_ui_revision_locked();
        return true;
    }

    bool set_actual_size_1to1() {
        std::lock_guard<std::mutex> lock(mutex_);
        uint32_t src_w = 0;
        uint32_t src_h = 0;
        if (!resolve_active_source_dims_locked(src_w, src_h) || !pane_rect_.valid()) {
            return false;
        }
        const bool viewport_changed = viewport_.set_actual_size_1to1(pane_rect_, src_w, src_h, dpi_scale_);
        if (viewport_changed) {
            sync_worker_context_locked();
        }
        // 1:1 requests original lossless dimensions when available while keeping lower-res texture visible;
        // same-mode 1:1 also allows deliberate retry after transient 503/timeout while coalescing live/permanent states.
        const bool queued = refresh_provisional_dock_tier_locked()
            ? true
            : maybe_request_active_tier_locked(true);
        if (!viewport_changed && !queued) {
            return false;
        }
        if (queued) {
            last_error_.clear();
            has_unreported_error_ = false;
        }
        bump_ui_revision_locked();
        return true;
    }

    bool zoom_at(double cursor_x, double cursor_y, double factor) {
        std::lock_guard<std::mutex> lock(mutex_);
        uint32_t src_w = 0;
        uint32_t src_h = 0;
        if (!resolve_active_source_dims_locked(src_w, src_h) || !pane_rect_.valid()) {
            return false;
        }
        if (!viewport_.zoom_at(pane_rect_, src_w, src_h, cursor_x, cursor_y, factor, dpi_scale_)) {
            return false;
        }
        sync_worker_context_locked();
        // Coalesces continuous wheel zooms; keeps previously valid lower-res texture visible during upgrade.
        if (!refresh_provisional_dock_tier_locked()) {
            maybe_request_active_tier_locked(true);
        }
        bump_ui_revision_locked();
        return true;
    }

    bool pan_by(double dx, double dy) {
        std::lock_guard<std::mutex> lock(mutex_);
        uint32_t src_w = 0;
        uint32_t src_h = 0;
        if (!resolve_active_source_dims_locked(src_w, src_h) || !pane_rect_.valid()) {
            return false;
        }
        if (!viewport_.pan_by(pane_rect_, src_w, src_h, dx, dy, dpi_scale_)) {
            return false;
        }
        // Panning never changes scale, so zero HTTP traffic is issued.
        bump_ui_revision_locked();
        return true;
    }

    bool set_backdrop(PreviewBackdrop backdrop) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (backdrop_ == backdrop) {
            return false;
        }
        backdrop_ = backdrop;
        bump_ui_revision_locked();
        return true;
    }

    PreviewBackdrop cycle_backdrop() {
        std::lock_guard<std::mutex> lock(mutex_);
        backdrop_ = next_preview_backdrop(backdrop_);
        bump_ui_revision_locked();
        return backdrop_;
    }

    void set_draw_style(
        PreviewLayer layer,
        float corner_radius_px,
        float border_width_px,
        bool draw_empty_background,
        bool apply_scissor
    ) {
        std::lock_guard<std::mutex> lock(mutex_);
        draw_layer_ = layer;
        corner_radius_px_ = std::max(corner_radius_px, 0.0f);
        border_width_px_ = std::max(border_width_px, 0.0f);
        draw_empty_background_ = draw_empty_background;
        apply_scissor_ = apply_scissor;
        bump_ui_revision_locked();
    }

    uint64_t ui_revision() const noexcept {
        return ui_rev_atomic_.load(std::memory_order_acquire);
    }

    // Invoked on BackendManager's sse_thread_ with ZERO BackendManager mutexes held.
    void on_node_broadcast(const NodeBroadcastEventView& ev) override {
        if (ev.payload == nullptr) {
            return;
        }
        const bool automatic = ev.source_ticket != 0;
        const auto* event_node = ev.payload->find("nodeId");
        const auto* preview_sizes_v = ev.payload->find("previewSizes");
        const bool marked_sizes = ev.sized_preview || (preview_sizes_v != nullptr && !preview_sizes_v->is_null());
        const bool is_interim = ev.interim_seek
            || ev.preview_mode == BackendPreviewMode::InterimSeek
            || marked_sizes;
        const bool is_retained = ev.retain_preview_session
            || ev.preview_mode != BackendPreviewMode::Ordinary
            || is_interim;
        const bool is_terminal_retained = !is_interim
            && (ev.terminal_seek || ev.preview_mode == BackendPreviewMode::TerminalSeek || ev.retain_preview_session);
        const auto* wire_token = ev.payload->find("token");
        const bool explicit_seek = !automatic && ev.preview_mode != BackendPreviewMode::Ordinary
            && !ev.run_token.empty() && wire_token && wire_token->is_string()
            && wire_token->as_string() == ev.run_token;
        const auto check_source_gate_locked = [&](bool crossed_run = false) {
            if (!event_node || !event_node->is_string()) return !automatic && !crossed_run;
            const auto gate = source_gates_.find(event_node->as_string());
            if (automatic) {
                // The exact source may be adopted while its sole LegacyDataUrl event is parsed.
                return gate != source_gates_.end() && gate->second.ticket == ev.source_ticket
                    && (!crossed_run || (!is_retained && gate->second.adopted_run == current_run_rev_));
            }
            return !crossed_run && (gate == source_gates_.end() || ev.run_revision > gate->second.revoked_run);
        };

        PreviewLimits lim;
        uint32_t legacy_target_w = kDefaultCollapsedFitWidthPx;
        uint64_t snapshot_doc = 0;
        uint64_t snapshot_run = 0;
        std::optional<int> snapshot_sized_output_id;
        std::string snapshot_target_node;
        std::optional<int> snapshot_target_out;

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return;
            }
            if (ev.document_revision != current_doc_rev_) {
                return;
            }
            if (!check_source_gate_locked()) return;
            if (!automatic && (ev.run_revision == 0u
                || ev.run_revision <= revoked_run_rev_
                || ev.run_revision < current_run_rev_)) {
                return;
            }
            if (is_interim) {
                if (!event_node || !event_node->is_string()
                    || !matches_sized_preview_locked(
                        event_node->as_string(), automatic, ev.run_revision, ev.source_ticket)) {
                    return;
                }
                snapshot_sized_output_id = sized_preview_->output_id;
            }
            // If a token-verified broadcast for a strictly newer run arrives before the UI
            // thread's on_run_started() runs, apply the same transition on either thread.
            if (!automatic && ev.run_revision > current_run_rev_) {
                advance_run_locked(ev.run_revision, ev.frame_preview || is_retained, is_retained, ev.adopted_sources.get());
            }

            // Only non-retained ordinary /run broadcasts own the HandleV1 preview session.
            // Never overwrite committed_handle_token_/port_ with an isolated gesture token.
            if (!automatic && !is_retained) {
                if (ev.backend_port != 0u) {
                    committed_handle_port_ = ev.backend_port;
                }
                if (!ev.run_token.empty()) {
                    committed_handle_token_.assign(ev.run_token);
                }
            }

            lim = limits_;
            legacy_target_w = desired_tier_width_locked();
            snapshot_doc = current_doc_rev_;
            snapshot_run = current_run_rev_;
            snapshot_target_node = target_node_id_;
            snapshot_target_out = target_output_id_;
        }

        // Zero-copy view parse completely outside mutex_.
        const ParsedNodeBroadcastView view = parse_node_broadcast_view(*ev.payload, lim);
        if (!view.valid_envelope) {
            return;
        }
        if (view.outputs.empty() && view.cleared_output_ids.empty() && view.rejected_url_count == 0u) {
            return; // Non-image node broadcast (text/number/metadata-only ImageOutput).
        }
        if (is_interim && view.outputs.empty()) {
            return; // Interim seek broadcasts preserve earlier outputs; never clear on empty image data.
        }

        const bool likely_target = snapshot_target_node.empty() || view.node_id == snapshot_target_node;
        const ParsedImageOutputView* likely_primary = likely_target
            ? select_broadcast_output_view(view, snapshot_target_out)
            : nullptr;

        std::vector<PreparedOutput> prepared;
        prepared.reserve(view.outputs.size());
        size_t prepared_url_bytes = 0u;
        for (const ParsedImageOutputView& ov : view.outputs) {
            // /run/individual and retainPreviewSession gesture renders send self-contained
            // legacy previews so they never borrow or disturb the retained HandleV1 session.
            if ((automatic || is_retained) && ov.transport != PreviewTransportKind::LegacyDataUrl) continue;
            if (is_interim && snapshot_sized_output_id.has_value() && ov.output_id != *snapshot_sized_output_id) continue;
            PreparedOutput po{};
            po.output_id = ov.output_id;
            po.transport = ov.transport;
            po.source_width = ov.source_width;
            po.source_height = ov.source_height;
            po.source_channels = ov.source_channels;

            if (ov.transport == PreviewTransportKind::HandleV1) {
                po.preview_handle.assign(ov.preview_handle);
                po.preview_unavailable.assign(ov.preview_unavailable);
                po.tiers.reserve(ov.tiers.size());
                for (const auto& tv : ov.tiers) {
                    po.tiers.push_back(PreviewTierDescriptor{tv.width, tv.height, tv.format});
                }
            } else {
                const ParsedPreviewTierView* tier = select_preview_tier_view(ov, legacy_target_w, lim);
                if (tier == nullptr) {
                    po.legacy_tier_too_large = true;
                    po.preview_unavailable = "No preview tier satisfies configured decode dimension/memory limits.";
                } else {
                    po.legacy_tier_width = tier->width;
                    po.legacy_tier_height = tier->height;
                    po.legacy_format = tier->format;
                    std::vector<const ParsedPreviewTierView*> eligible;
                    for (const auto& choice : ov.tiers) {
                        if (!is_tier_within_limits(choice.width, choice.height, choice.data_url.size(), lim)) continue;
                        po.tiers.push_back({choice.width, choice.height, choice.format});
                        eligible.push_back(&choice);
                    }
                    std::ranges::sort(eligible, {}, [](const auto* choice) { return choice->width; });
                    size_t output_url_bytes = 0u;
                    const auto keep = [&](const ParsedPreviewTierView* choice) {
                        const auto bytes = choice->data_url.size();
                        if (bytes > kMaxSingleCachedEntryBytes - output_url_bytes
                            || bytes > kMaxCachedUrlBytes - prepared_url_bytes) return;
                        const PreviewTierDescriptor descriptor{choice->width, choice->height, choice->format};
                        if (std::ranges::find(po.legacy_tiers, descriptor, &LegacyCachedTier::descriptor)
                            != po.legacy_tiers.end()) return;
                        auto url = std::make_shared<const std::string>(choice->data_url);
                        if (choice == tier) po.legacy_data_url = url;
                        po.legacy_tiers.push_back({descriptor, std::move(url)});
                        output_url_bytes += bytes;
                        prepared_url_bytes += bytes;
                    };
                    // Keep normal inline, focused, and maximized choices before
                    // the intermediate widths, all within the existing URL limits.
                    keep(eligible.front());
                    keep(tier);
                    for (auto it = eligible.rbegin(); it != eligible.rend(); ++it) keep(*it);
                    if (!explicit_seek && likely_primary == &ov && !po.legacy_data_url) {
                        po.legacy_data_url = std::make_shared<const std::string>(tier->data_url);
                    }
                }
            }
            prepared.push_back(std::move(po));
        }

        SeekDecodeSelections selected_seek{};
        if (explicit_seek) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_ || snapshot_doc != current_doc_rev_ || snapshot_run != current_run_rev_
                || !check_source_gate_locked()
                || (is_interim && !matches_sized_preview_locked(view.node_id, false, ev.run_revision, 0u))) {
                return;
            }
            selected_seek = select_seek_decodes_locked(view, snapshot_sized_output_id, is_terminal_retained);
            // Release superseded queued bodies before copying a new selection out of the SSE envelope.
            const SeekDecodeViews replacing{selected_seek[0].tier != nullptr, selected_seek[1].tier != nullptr,
                selected_seek[2].tier != nullptr};
            supersede_queued_seek_decodes_locked(view.node_id, replacing);
        }
        auto live_decodes = prepare_seek_decodes(view.node_id, ev.run_revision, is_terminal_retained, selected_seek, prepared);
        NotifyCallback cb_to_call;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_
                || snapshot_doc != current_doc_rev_
                || (!automatic && snapshot_run <= revoked_run_rev_)
                || !check_source_gate_locked(snapshot_run != current_run_rev_)) {
                return;
            }

            const std::string node_id_str(view.node_id);
            if (!live_decodes.empty()
                && selected_seek != select_seek_decodes_locked(view, snapshot_sized_output_id, is_terminal_retained)) {
                live_decodes.clear();
            }

            // 1. Interim seek broadcast: render strictly into bounded provisional overlay slot(s)
            //    for the shown view(s). NEVER mutate committed metadata, legacy_cache_, or slots 0..256.
            if (is_interim) {
                if (!matches_sized_preview_locked(node_id_str, automatic, ev.run_revision, ev.source_ticket)
                    || sized_preview_->output_id != snapshot_sized_output_id
                    || prepared.empty()) {
                    return;
                }
                ProvisionalBroadcast pb{};
                pb.node_id = node_id_str;
                pb.document_revision = current_doc_rev_;
                pb.run_revision = automatic ? 0u : ev.run_revision;
                pb.source_ticket = ev.source_ticket;
                pb.version = ++next_provisional_version_;
                pb.outputs.reserve(prepared.size());
                for (auto& po : prepared) {
                    const auto selected = std::ranges::find(live_decodes, po.output_id, &OneShotSeekDecode::output_id);
                    if (po.legacy_tier_too_large || (selected == live_decodes.end() && po.legacy_tiers.empty())) continue;
                    ProvisionalOutput out{};
                    out.output_id = po.output_id;
                    out.source_width = po.source_width;
                    out.source_height = po.source_height;
                    out.source_channels = po.source_channels;
                    out.input_signature = ev.input_signature;
                    out.tiers = std::move(po.legacy_tiers);
                    out.has_one_shot_tiers = selected != live_decodes.end();
                    pb.outputs.push_back(std::move(out));
                }
                if (pb.outputs.empty()) {
                    return;
                }

                if (staged_terminals_.erase(node_id_str) > 0u
                    && provisional_job_.has_value()
                    && provisional_job_->node_id == node_id_str
                    && (provisional_job_->kind == ProvisionalWorkerJob::Kind::TerminalDock
                        || provisional_job_->kind == ProvisionalWorkerJob::Kind::TerminalInline)) {
                    provisional_worker_.clear_pending_and_ready();
                    provisional_job_.reset();
                }

                const bool had_provisional_inv = provisional_adds_inventory_locked();
                provisional_broadcast_ = std::move(pb);
                provisional_dock_failed_version_ = 0u;
                provisional_inline_failed_version_ = 0u;
                const bool has_provisional_inv = provisional_adds_inventory_locked();
                if (had_provisional_inv || has_provisional_inv) {
                    image_inventory_revision_.fetch_add(1u, std::memory_order_release);
                }

                const bool dock_wants = find_provisional_output_for_dock_locked() != nullptr;
                const bool inline_wants = find_provisional_output_for_inline_locked(nullptr) != nullptr;
                const bool direct_dock = std::ranges::any_of(live_decodes, [](const auto& item) { return item.views.dock; });
                const bool direct_inline = std::ranges::any_of(live_decodes, [](const auto& item) { return item.views.primary; });
                provisional_dock_dirty_ = dock_wants || direct_dock;
                provisional_inline_dirty_ = inline_wants || direct_inline;
                if (!provisional_dock_dirty_ && provisional_dock_meta_.valid) {
                    clear_provisional_dock_overlay_locked(/*emit_gpu_clear=*/true);
                }
                install_seek_decodes_locked(node_id_str, provisional_broadcast_->version, std::move(live_decodes));
                maybe_submit_provisional_decode_locked();
                if (dock_wants || inline_wants || direct_dock || direct_inline || has_provisional_inv) {
                    bump_ui_revision_locked();
                    cb_to_call = notify_cb_;
                }
            } else if (is_terminal_retained) {
                // 2. Full terminal seek broadcast (retainPreviewSession: true, all tiers):
                //    Stage and decode before committing so only an ADMITTED full update can
                //    supersede committed metadata/textures, preserving prior HandleV1 siblings
                //    intact if decode fails or is cancelled.
                const bool has_decodable_output = !live_decodes.empty() || std::ranges::any_of(prepared, [](const PreparedOutput& po) {
                    return !po.legacy_tier_too_large && !po.legacy_tiers.empty();
                });
                if (!has_decodable_output && view.cleared_output_ids.empty()) {
                    if (view.rejected_url_count > 0u || !prepared.empty()) {
                        last_error_ = !view.first_rejection_reason.empty()
                            ? view.first_rejection_reason
                            : (!prepared.empty() && !prepared.front().preview_unavailable.empty()
                                ? prepared.front().preview_unavailable
                                : std::string("Terminal preview broadcast contained no decodable tiers."));
                        has_unreported_error_ = true;
                        discard_provisional_for_node_locked(node_id_str, /*emit_gpu_clear=*/true);
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    }
                } else {
                    StagedTerminalNode staged{};
                    staged.node_id = node_id_str;
                    staged.document_revision = current_doc_rev_;
                    staged.run_revision = automatic ? 0u : ev.run_revision;
                    staged.source_ticket = ev.source_ticket;
                    staged.input_signature = ev.input_signature;
                    staged.staged_version = ++next_provisional_version_;
                    staged.outputs = std::move(prepared);
                    staged.cleared_output_ids = view.cleared_output_ids;

                    const bool dock_watches = has_decodable_output && staged_terminal_matches_dock_locked(staged, nullptr);
                    const bool inline_watches = has_decodable_output
                        && staged_terminal_matches_inline_locked(staged, nullptr, nullptr);
                    const bool has_provisional =
                        (provisional_broadcast_ && provisional_broadcast_->node_id == node_id_str)
                        || (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str)
                        || (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id_str);

                    if (has_decodable_output && (!live_decodes.empty() || dock_watches || inline_watches)) {
                        install_seek_decodes_locked(node_id_str, staged.staged_version, std::move(live_decodes));
                        staged_terminals_.insert_or_assign(node_id_str, std::move(staged));
                        maybe_submit_provisional_decode_locked();
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    } else if (!has_decodable_output && !staged.cleared_output_ids.empty()) {
                        // Explicit null output clear on terminal broadcast.
                        commit_terminal_node_metadata_locked(std::move(staged), std::nullopt, nullptr, false);
                        if (has_provisional) {
                            discard_provisional_for_node_locked(node_id_str, /*emit_gpu_clear=*/true);
                        }
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    } else {
                        // Valid all-tiers terminal broadcast for an offscreen/hidden node:
                        // commit self-contained LegacyDataUrl tiers without eager decode or
                        // disturbing any other node's retained HandleV1 session.
                        commit_terminal_node_metadata_locked(std::move(staged), std::nullopt, nullptr, false);
                        if (has_provisional) {
                            discard_provisional_for_node_locked(node_id_str, /*emit_gpu_clear=*/true);
                        }
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    }
                }
            } else {
                // 3. Ordinary committed broadcast (/run with handle-v1, or non-gesture /run/individual).
                if ((provisional_broadcast_ && provisional_broadcast_->node_id == node_id_str)
                    || (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str)
                    || (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id_str)
                    || staged_terminals_.contains(node_id_str)) {
                    discard_provisional_for_node_locked(node_id_str, /*emit_gpu_clear=*/true);
                }
                if (sized_preview_ && sized_preview_->node_id == node_id_str) {
                    const bool supersedes_sized =
                        (!automatic && (sized_preview_->source_ticket != 0u
                            || ev.run_revision >= sized_preview_->min_run_revision))
                        || (automatic && ((sized_preview_->source_ticket != 0u
                                && ev.source_ticket >= sized_preview_->source_ticket)
                            || (sized_preview_->source_ticket == 0u
                                && sized_preview_->run_revision == 0u)));
                    if (supersedes_sized) {
                        sized_preview_.reset();
                    }
                }

                // Remove explicitly cleared outputs from metadata and legacy cache on complete broadcasts.
                bool any_meta_updated = false;
                if (!view.cleared_output_ids.empty()) {
                    for (int cid : view.cleared_output_ids) {
                        erase_legacy_cached_output_locked(node_id_str, cid);
                        any_meta_updated |= erase_output_meta_locked(node_id_str, cid);
                    }
                }

                // Determine target focus and chosen output BEFORE upserts so the incoming primary/pinned
                // output is protected if a single broadcast exceeds kMaxMetadataOutputsPerNode.
                const bool matches_node = node_id_str == target_node_id_ || (target_node_id_.empty()
                    && (!automatic || active_node_id_.empty() || active_node_id_ == node_id_str));
                const PreparedOutput* chosen = nullptr;
                if (matches_node && !prepared.empty()) {
                    if (target_output_id_.has_value()) {
                        for (const auto& po : prepared) {
                            if (po.output_id == *target_output_id_) {
                                chosen = &po;
                                break;
                            }
                        }
                    } else {
                        chosen = &prepared.front();
                    }
                }
                const std::optional<int> batch_priority_out = chosen != nullptr
                    ? std::optional<int>(chosen->output_id)
                    : (!prepared.empty() ? std::optional<int>(prepared.front().output_id) : std::nullopt);

                // Record ALL outputs (including all 10 View Image outputs & unavailable entries) into
                // cheap per-output metadata without issuing any network fetches for unselected siblings.
                // Replaying metadata for the same run + immutable handle preserves output_version,
                // in-flight request matching, and terminal 410 / per-tier 422 tombstones.
                const uint64_t owner_run_rev = automatic ? 0u : ev.run_revision;
                const std::string_view owner_token = (!automatic && !ev.run_token.empty())
                    ? ev.run_token
                    : std::string_view(committed_handle_token_);
                const uint16_t owner_port = (!automatic && ev.backend_port != 0u)
                    ? ev.backend_port
                    : committed_handle_port_;
                if (!prepared.empty()) {
                    const uint64_t batch_touch = ++meta_touch_clock_;
                    for (auto& po : prepared) {
                        const UpsertMetaResult up = upsert_output_meta_locked(
                            node_id_str,
                            po.output_id,
                            po.transport,
                            po.source_width,
                            po.source_height,
                            po.source_channels,
                            po.preview_handle,
                            po.tiers,
                            po.preview_unavailable,
                            ev.input_signature,
                            owner_run_rev,
                            po.transport == PreviewTransportKind::HandleV1 ? owner_token : std::string_view{},
                            po.transport == PreviewTransportKind::HandleV1 ? owner_port : 0u,
                            batch_touch,
                            batch_priority_out
                        );
                        if (!up.replayed_same_handle) {
                            any_meta_updated = true;
                        }
                        replace_legacy_cached_output_locked(node_id_str, po.output_id, up.output_version,
                            std::move(po.legacy_tiers));
                    }
                    if (!automatic || latest_broadcast_node_id_.empty() || latest_broadcast_node_id_ == node_id_str) {
                        latest_broadcast_node_id_ = node_id_str;
                        latest_broadcast_output_id_ = prepared.front().output_id;
                    }
                }
                if (any_meta_updated) image_inventory_revision_.fetch_add(1u, std::memory_order_release);

                if (!matches_node) {
                    if (any_meta_updated) {
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    }
                } else if (chosen != nullptr) {
                    const bool focus_changed = (active_node_id_ != node_id_str)
                        || (!active_output_id_.has_value() || *active_output_id_ != chosen->output_id);
                    active_node_id_ = node_id_str;
                    active_output_id_ = chosen->output_id;

                    if (chosen->transport == PreviewTransportKind::HandleV1) {
                        if (user_hidden_) {
                            // Pane is deliberately hidden: represent all available outputs in metadata,
                            // notify UI that previews exist, and issue ZERO HTTP downloads or decodes.
                            if (any_meta_updated || focus_changed) {
                                bump_ui_revision_locked();
                                cb_to_call = notify_cb_;
                            }
                        } else {
                            const OutputMetadataEntry* meta = find_output_meta_locked(node_id_str, chosen->output_id);
                            if (meta != nullptr && (!meta->preview_unavailable.empty() || meta->tiers.empty())) {
                                // Explicitly unavailable output: clear stale texture from any prior version/output
                                // and surface honest source dims + backend reason (avoid churn on unchanged replays).
                                const std::string unavail_reason = !meta->preview_unavailable.empty()
                                    ? meta->preview_unavailable
                                    : "Backend reported no available preview tiers for this output.";
                                const bool needs_update = any_meta_updated
                                    || focus_changed
                                    || displayed_meta_.valid
                                    || active_fetch_.active
                                    || last_error_ != unavail_reason;
                                if (needs_update) {
                                    if (displayed_meta_.valid) {
                                        displayed_meta_ = PreviewTextureMetadata{};
                                        pending_gpu_clear_ = true;
                                    }
                                    if (active_fetch_.active) {
                                        active_fetch_ = ActiveFetchState{};
                                        worker_.clear_pending_and_ready();
                                    }
                                    last_error_ = unavail_reason;
                                    has_unreported_error_ = false; // surfaced cleanly via display_info().preview_unavailable
                                    bump_ui_revision_locked();
                                    cb_to_call = notify_cb_;
                                }
                            } else {
                                // Keep existing lower-res/previous-frame texture for the same output visible
                                // while fetching the newest version/tier (zero blank flicker).
                                const bool same_output = displayed_meta_.valid
                                    && displayed_meta_.producer.node_id == node_id_str
                                    && displayed_meta_.producer.output_id == chosen->output_id;
                                const bool queued = maybe_request_active_tier_locked(same_output);
                                if (queued || any_meta_updated || focus_changed || has_unreported_error_) {
                                    bump_ui_revision_locked();
                                    cb_to_call = notify_cb_;
                                }
                            }
                        }
                    } else {
                        // Legacy data-URL fallback path.
                        if (user_hidden_) {
                            bump_ui_revision_locked();
                            cb_to_call = notify_cb_;
                        } else {
                            std::shared_ptr<const std::string> url_ptr;
                            if (!chosen->legacy_tier_too_large) {
                                url_ptr = chosen->legacy_data_url;
                                if (!url_ptr) {
                                    if (const ParsedImageOutputView* ov = select_broadcast_output_view(view, chosen->output_id)) {
                                        if (const ParsedPreviewTierView* tv = select_preview_tier_view(*ov, legacy_target_w, lim)) {
                                            url_ptr = std::make_shared<const std::string>(tv->data_url);
                                        }
                                    }
                                }
                            }

                            if (!url_ptr) {
                                // Oversize / limit-rejected legacy tier is terminal for this version:
                                // clear any superseded in-flight fetch and stale GPU texture so nothing orphans.
                                if (displayed_meta_.valid) {
                                    displayed_meta_ = PreviewTextureMetadata{};
                                    pending_gpu_clear_ = true;
                                }
                                active_fetch_ = ActiveFetchState{};
                                worker_.clear_pending_and_ready();
                                last_error_ = !chosen->preview_unavailable.empty()
                                    ? chosen->preview_unavailable
                                    : "No preview tier satisfies configured decode dimension/memory limits.";
                                has_unreported_error_ = true;
                                bump_ui_revision_locked();
                                cb_to_call = notify_cb_;
                            } else {
                                const OutputMetadataEntry* meta = find_output_meta_locked(node_id_str, chosen->output_id);
                                const bool same_output = displayed_meta_.valid
                                    && displayed_meta_.producer.node_id == node_id_str
                                    && displayed_meta_.producer.output_id == chosen->output_id;
                                if (!same_output && displayed_meta_.valid) {
                                    displayed_meta_ = PreviewTextureMetadata{};
                                    pending_gpu_clear_ = true;
                                }

                                const uint64_t req_run_rev = meta ? meta->run_revision : owner_run_rev;
                                dock_worker_run_rev_ = req_run_rev;
                                sync_worker_context_locked();

                                PreviewDecodeRequest req;
                                req.transport = PreviewTransportKind::LegacyDataUrl;
                                req.producer.node_id = node_id_str;
                                req.producer.output_id = chosen->output_id;
                                req.producer.document_revision = current_doc_rev_;
                                req.producer.run_revision = req_run_rev;
                                req.producer.selection_revision = selection_rev_;
                                req.producer.output_version = meta ? meta->output_version : 0u;
                                req.source_width = chosen->source_width;
                                req.source_height = chosen->source_height;
                                req.source_channels = chosen->source_channels;
                                req.tier_width = chosen->legacy_tier_width;
                                req.tier_height = chosen->legacy_tier_height;
                                req.format = chosen->legacy_format;
                                req.data_url = std::move(url_ptr);

                                const uint64_t req_version = req.producer.output_version;
                                const uint32_t req_tw = req.tier_width;
                                const uint32_t req_th = req.tier_height;
                                const PreviewImageFormat req_fmt = req.format;
                                const PreviewSubmitStatus st = worker_.submit_request(std::move(req));
                                if (st == PreviewSubmitStatus::Queued) {
                                    active_fetch_.active = true;
                                    active_fetch_.node_id = node_id_str;
                                    active_fetch_.output_id = chosen->output_id;
                                    active_fetch_.output_version = req_version;
                                    active_fetch_.preview_handle.clear();
                                    active_fetch_.tier_width = req_tw;
                                    active_fetch_.tier_height = req_th;
                                    active_fetch_.format = req_fmt;
                                    bump_ui_revision_locked();
                                } else {
                                    // Never orphan active_fetch_ if worker rejected/dropped submission.
                                    active_fetch_ = ActiveFetchState{};
                                    worker_.clear_pending_and_ready();
                                    if (st == PreviewSubmitStatus::RejectedTooLarge
                                        || st == PreviewSubmitStatus::RejectedInvalidPayload) {
                                        last_error_ = (st == PreviewSubmitStatus::RejectedTooLarge)
                                            ? "No preview tier satisfies configured decode dimension/memory limits."
                                            : "Legacy preview broadcast payload was rejected by worker.";
                                        has_unreported_error_ = true;
                                        bump_ui_revision_locked();
                                        cb_to_call = notify_cb_;
                                    }
                                }
                            }
                        }
                    }
                } else if (!prepared.empty()) {
                    // Focused node broadcast sibling outputs (e.g. View Image outputs other than target_output_id_):
                    // metadata was recorded above with zero eager fetches; refresh UI available_outputs if changed.
                    if (any_meta_updated) {
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    }
                } else if (!view.cleared_output_ids.empty()) {
                    bool cleared_watched = false;
                    if (target_output_id_.has_value()) {
                        cleared_watched = std::find(
                            view.cleared_output_ids.begin(),
                            view.cleared_output_ids.end(),
                            *target_output_id_
                        ) != view.cleared_output_ids.end();
                    } else if (displayed_meta_.valid && displayed_meta_.producer.node_id == node_id_str) {
                        cleared_watched = std::find(
                            view.cleared_output_ids.begin(),
                            view.cleared_output_ids.end(),
                            displayed_meta_.producer.output_id
                        ) != view.cleared_output_ids.end();
                    } else if (!target_node_id_.empty() && node_id_str == target_node_id_) {
                        cleared_watched = true;
                    }
                    if (cleared_watched) {
                        displayed_meta_ = PreviewTextureMetadata{};
                        pending_gpu_clear_ = true;
                        active_fetch_ = ActiveFetchState{};
                        worker_.clear_pending_and_ready();
                    }
                    if (cleared_watched || any_meta_updated) {
                        bump_ui_revision_locked();
                        cb_to_call = notify_cb_;
                    }
                } else if (view.rejected_url_count > 0u) {
                    last_error_ = view.first_rejection_reason.empty()
                        ? "Preview broadcast contained only invalid or disallowed preview entries."
                        : view.first_rejection_reason;
                    has_unreported_error_ = true;
                    bump_ui_revision_locked();
                    cb_to_call = notify_cb_;
                }
            }
        }

        if (cb_to_call) {
            cb_to_call();
        }
    }

    PreviewPollResult poll_for_renderer() {
        PreviewPollResult res{};
        std::lock_guard<std::mutex> lock(mutex_);
        if (shutting_down_) {
            return res;
        }

        drain_provisional_worker_locked();

        auto attach_provisional_updates = [&]() {
            if (pending_provisional_dock_upload_.has_value()) {
                ReadyOverlayUpload ready = std::move(*pending_provisional_dock_upload_);
                pending_provisional_dock_upload_.reset();
                const bool still_valid = visible_ && !user_hidden_
                    && ready.image.valid()
                    && ready.image.producer.document_revision == current_doc_rev_
                    && dock_matches_provisional_locked(ready.image.producer.node_id, ready.image.producer.output_id);
                if (still_valid) {
                    provisional_dock_meta_.valid = true;
                    provisional_dock_meta_.transport = ready.image.transport;
                    provisional_dock_meta_.format = ready.image.format;
                    provisional_dock_meta_.texture_width = ready.image.decoded_width;
                    provisional_dock_meta_.texture_height = ready.image.decoded_height;
                    provisional_dock_meta_.source_width = ready.image.source_width;
                    provisional_dock_meta_.source_height = ready.image.source_height;
                    provisional_dock_meta_.source_channels = ready.image.source_channels;
                    provisional_dock_meta_.has_alpha = ready.image.has_alpha;
                    ++provisional_dock_meta_.texture_generation;
                    provisional_dock_meta_.producer = ready.image.producer;
                    provisional_dock_meta_.input_signature = ready.input_signature;
                    pending_provisional_dock_gpu_clear_ = false;
                    res.clear_provisional_texture = false;
                    res.upload_provisional_image = std::move(ready.image);
                    bump_ui_revision_locked();
                } else if (provisional_dock_meta_.valid) {
                    provisional_dock_meta_ = PreviewTextureMetadata{};
                    provisional_dock_clear_on_committed_ver_ = 0u;
                    pending_provisional_dock_gpu_clear_ = true;
                }
            }
            if (!res.upload_provisional_image.has_value() && pending_provisional_dock_gpu_clear_) {
                pending_provisional_dock_gpu_clear_ = false;
                provisional_dock_meta_ = PreviewTextureMetadata{};
                provisional_dock_clear_on_committed_ver_ = 0u;
                res.clear_provisional_texture = true;
            }
            if (pending_provisional_inline_gpu_clear_
                && !pending_provisional_inline_upload_.has_value()
                && !provisional_inline_meta_.valid) {
                pending_provisional_inline_gpu_clear_ = false;
                res.clear_provisional_inline_texture = true;
            }
        };

        // Admitted full terminal dock update takes priority and atomically clears any dock provisional overlay.
        if (pending_committed_dock_upload_.has_value()) {
            ReadyOverlayUpload ready = std::move(*pending_committed_dock_upload_);
            pending_committed_dock_upload_.reset();
            if (ready.image.valid() && ready.image.producer.document_revision == current_doc_rev_ && !user_hidden_) {
                const bool same_target_and_size = displayed_meta_.valid
                    && displayed_meta_.producer.node_id == ready.image.producer.node_id
                    && displayed_meta_.producer.output_id == ready.image.producer.output_id
                    && displayed_meta_.source_width == ready.image.source_width
                    && displayed_meta_.source_height == ready.image.source_height;
                if (!same_target_and_size) {
                    viewport_.reset_fit();
                }
                displayed_meta_.valid = true;
                displayed_meta_.transport = ready.image.transport;
                displayed_meta_.format = ready.image.format;
                displayed_meta_.texture_width = ready.image.decoded_width;
                displayed_meta_.texture_height = ready.image.decoded_height;
                displayed_meta_.source_width = ready.image.source_width;
                displayed_meta_.source_height = ready.image.source_height;
                displayed_meta_.source_channels = ready.image.source_channels;
                displayed_meta_.has_alpha = ready.image.has_alpha;
                ++displayed_meta_.texture_generation;
                displayed_meta_.producer = ready.image.producer;
                displayed_meta_.input_signature = ready.input_signature;
                active_node_id_ = ready.image.producer.node_id;
                active_output_id_ = ready.image.producer.output_id;
                pending_gpu_clear_ = false;
                has_unreported_error_ = false;
                last_error_.clear();
                if (provisional_dock_meta_.valid
                    && provisional_dock_meta_.producer.node_id == displayed_meta_.producer.node_id) {
                    provisional_dock_meta_ = PreviewTextureMetadata{};
                    provisional_dock_clear_on_committed_ver_ = 0u;
                    pending_provisional_dock_gpu_clear_ = true;
                    pending_provisional_dock_upload_.reset();
                }
                res.upload_image = std::move(ready.image);
                attach_provisional_updates();
                bump_ui_revision_locked();
                return res;
            }
        }

        const PreviewContext expected = build_worker_context_locked();
        PreviewReadyUpdate upd = worker_.poll_update(expected);

        if (upd.kind == PreviewReadyUpdate::Kind::ImageReady && upd.image.valid()) {
            // Strict consumer-side verification against live committed metadata, exact advertised
            // tier dimensions (before claiming 1:1), and same-run generator version / immutable handle.
            const bool exact_tier_dims_ok =
                (upd.image.tier_width == 0u || upd.image.decoded_width == upd.image.tier_width)
                && (upd.image.tier_height == 0u || upd.image.decoded_height == upd.image.tier_height);
            OutputMetadataEntry* live_meta = find_output_meta_locked(
                upd.image.producer.node_id,
                upd.image.producer.output_id
            );
            const bool handle_version_matches = (live_meta != nullptr)
                && upd.image.producer.run_revision == live_meta->run_revision
                && (upd.image.producer.output_version == 0u
                    || upd.image.producer.output_version == live_meta->output_version)
                && (upd.image.transport != PreviewTransportKind::HandleV1
                    || live_meta->preview_handle == upd.image.producer.preview_handle)
                && can_admit_committed_update_locked(*live_meta);

            const bool out_of_order_same_handle = displayed_meta_.valid
                && displayed_meta_.producer.node_id == upd.image.producer.node_id
                && displayed_meta_.producer.output_id == upd.image.producer.output_id
                && displayed_meta_.producer.output_version == upd.image.producer.output_version
                && displayed_meta_.producer.preview_handle == upd.image.producer.preview_handle
                && upd.image.producer.broadcast_sequence < displayed_meta_.producer.broadcast_sequence;

            if (user_hidden_ || !handle_version_matches || out_of_order_same_handle) {
                // Stale same-run generator version or out-of-order fetch: drop without orphaning active_fetch_.
                if (matches_active_fetch_locked(upd.image.producer)) {
                    active_fetch_ = ActiveFetchState{};
                }
                if (pending_gpu_clear_) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = false;
                    res.clear_texture = true;
                }
                attach_provisional_updates();
                return res;
            }
            if (!exact_tier_dims_ok) {
                // Defense-in-depth: never accept or claim 1:1 on decoded dimensions that mismatch
                // the requested/advertised tier. Clear matching in-flight state and report error.
                if (matches_active_fetch_locked(upd.image.producer)) {
                    active_fetch_ = ActiveFetchState{};
                }
                last_error_ = "Decoded preview image dimensions ("
                    + dims_str(upd.image.decoded_width, upd.image.decoded_height)
                    + ") do not match advertised tier ("
                    + dims_str(upd.image.tier_width, upd.image.tier_height) + ").";
                res.error = last_error_;
                has_unreported_error_ = false;
                if (pending_gpu_clear_) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = false;
                    res.clear_texture = true;
                }
                attach_provisional_updates();
                bump_ui_revision_locked();
                return res;
            }
            touch_output_meta_locked(upd.image.producer.node_id, upd.image.producer.output_id);

            if (matches_active_fetch_locked(upd.image.producer)
                && active_fetch_.tier_width == upd.image.tier_width
                && active_fetch_.tier_height == upd.image.tier_height) {
                active_fetch_ = ActiveFetchState{};
            }

            const bool same_target_and_size = displayed_meta_.valid
                && displayed_meta_.producer.node_id == upd.image.producer.node_id
                && displayed_meta_.producer.output_id == upd.image.producer.output_id
                && displayed_meta_.source_width == upd.image.source_width
                && displayed_meta_.source_height == upd.image.source_height;
            if (!same_target_and_size) {
                viewport_.reset_fit();
            }

            displayed_meta_.valid = true;
            displayed_meta_.transport = upd.image.transport;
            displayed_meta_.format = upd.image.format;
            displayed_meta_.texture_width = upd.image.decoded_width;
            displayed_meta_.texture_height = upd.image.decoded_height;
            displayed_meta_.source_width = upd.image.source_width;
            displayed_meta_.source_height = upd.image.source_height;
            displayed_meta_.source_channels = upd.image.source_channels;
            displayed_meta_.has_alpha = upd.image.has_alpha;
            ++displayed_meta_.texture_generation;
            displayed_meta_.producer = upd.image.producer;
            const auto* meta = find_output_meta_locked(upd.image.producer.node_id, upd.image.producer.output_id);
            displayed_meta_.input_signature = meta && meta->output_version == upd.image.producer.output_version
                ? meta->input_signature : 0u;

            if (provisional_dock_meta_.valid
                && provisional_dock_clear_on_committed_ver_ > 0u
                && displayed_meta_.producer.node_id == provisional_dock_meta_.producer.node_id
                && displayed_meta_.producer.output_id == provisional_dock_meta_.producer.output_id
                && displayed_meta_.producer.output_version >= provisional_dock_clear_on_committed_ver_) {
                provisional_dock_meta_ = PreviewTextureMetadata{};
                provisional_dock_clear_on_committed_ver_ = 0u;
                pending_provisional_dock_gpu_clear_ = true;
                pending_provisional_dock_upload_.reset();
            }

            active_node_id_ = upd.image.producer.node_id;
            active_output_id_ = upd.image.producer.output_id;
            pending_gpu_clear_ = false;
            has_unreported_error_ = false;
            last_error_.clear();

            res.upload_image = std::move(upd.image);
            attach_provisional_updates();
            bump_ui_revision_locked();
            return res;
        }

        if (upd.kind == PreviewReadyUpdate::Kind::OutputCleared) {
            active_fetch_ = ActiveFetchState{};
            displayed_meta_ = PreviewTextureMetadata{};
            pending_gpu_clear_ = false;
            res.clear_texture = true;
            attach_provisional_updates();
            bump_ui_revision_locked();
            return res;
        }

        if (upd.kind == PreviewReadyUpdate::Kind::DecodeError) {
            // Verify error still belongs to the active output version before surfacing it.
            OutputMetadataEntry* live_meta = find_output_meta_locked(
                upd.producer.node_id,
                upd.producer.output_id
            );
            const bool active_match = matches_active_fetch_locked(upd.producer);
            const bool version_matches = (live_meta != nullptr)
                ? ((upd.producer.output_version == 0u || upd.producer.output_version == live_meta->output_version)
                    && (upd.producer.preview_handle.empty()
                        || live_meta->preview_handle == upd.producer.preview_handle))
                : (active_match || upd.producer.output_version == 0u);
            if (!version_matches) {
                if (active_match) {
                    active_fetch_ = ActiveFetchState{};
                }
                attach_provisional_updates();
                return res;
            }

            active_fetch_ = ActiveFetchState{};

            const bool keeping_lower_res = displayed_meta_.valid
                && displayed_meta_.producer.node_id == upd.producer.node_id
                && displayed_meta_.producer.output_id == upd.producer.output_id
                && displayed_meta_.producer.output_version == upd.producer.output_version
                && displayed_meta_.producer.preview_handle == upd.producer.preview_handle;

            if (upd.expired_410 || upd.http_status == 410) {
                // HTTP 410 applies to the handle as a whole (terminal tombstone for this run).
                // Store only the factual 410 reason; compose display-specific wording dynamically when applied.
                const std::string handle_id = !upd.producer.preview_handle.empty()
                    ? upd.producer.preview_handle
                    : (live_meta ? live_meta->preview_handle : std::string{});
                const std::string factual_reason = upd.error.empty()
                    ? "Preview image is no longer cached on the backend (expired or evicted, HTTP 410)."
                    : upd.error;
                if (!handle_id.empty()) {
                    mark_handle_evicted_410_locked(handle_id, factual_reason);
                }
                if (keeping_lower_res) {
                    last_error_ = format_410_with_lower_res(
                        factual_reason,
                        displayed_meta_.texture_width,
                        displayed_meta_.texture_height
                    );
                    has_unreported_error_ = false;
                    // Keep valid lower-res texture on GPU; do NOT clear it.
                    attach_provisional_updates();
                    bump_ui_revision_locked();
                    return res;
                }
                last_error_ = factual_reason;
                res.error = last_error_;
                has_unreported_error_ = false;
                if (pending_gpu_clear_) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = false;
                    res.clear_texture = true;
                }
                attach_provisional_updates();
                bump_ui_revision_locked();
                return res;
            }

            if (upd.http_status == 422 && live_meta != nullptr
                && live_meta->transport == PreviewTransportKind::HandleV1
                && !live_meta->preview_handle.empty()
                && upd.failed_tier_width > 0u && upd.failed_tier_height > 0u) {
                // HTTP 422 applies ONLY to the requested tier (width, height), NOT to the handle as a whole.
                const std::string tier_reason = upd.error.empty()
                    ? ("Preview tier " + dims_str(upd.failed_tier_width, upd.failed_tier_height)
                        + " rejected by backend (HTTP 422).")
                    : upd.error;
                mark_tier_rejected_422_locked(
                    live_meta->preview_handle,
                    upd.failed_tier_width,
                    upd.failed_tier_height,
                    tier_reason
                );
                // If another non-tombstoned eligible tier can serve this active view, request it
                // (bounded by remaining tiers; never retries tombstoned tier or prefetches siblings).
                const bool queued_fallback = maybe_request_active_tier_locked(keeping_lower_res);
                if (keeping_lower_res) {
                    last_error_ = tier_reason;
                    has_unreported_error_ = false;
                    attach_provisional_updates();
                    bump_ui_revision_locked();
                    return res;
                }
                if (queued_fallback) {
                    last_error_.clear();
                    has_unreported_error_ = false;
                    attach_provisional_updates();
                    bump_ui_revision_locked();
                    return res;
                }
                last_error_ = tier_reason;
                res.error = last_error_;
                has_unreported_error_ = false;
                if (pending_gpu_clear_) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = false;
                    res.clear_texture = true;
                }
                attach_provisional_updates();
                bump_ui_revision_locked();
                return res;
            }

            if (live_meta != nullptr && live_meta->transport == PreviewTransportKind::LegacyDataUrl) {
                // Corrupt/un-decodable inline legacy payload is permanent for this version:
                // drop from bounded cache so same-mode Fit/1:1 will not spin re-decoding it.
                erase_legacy_cached_output_locked(live_meta->node_id, live_meta->output_id);
            }
            if (provisional_dock_meta_.valid
                && provisional_dock_clear_on_committed_ver_ > 0u
                && provisional_dock_meta_.producer.node_id == upd.producer.node_id) {
                provisional_dock_meta_ = PreviewTextureMetadata{};
                provisional_dock_clear_on_committed_ver_ = 0u;
                pending_provisional_dock_gpu_clear_ = true;
                pending_provisional_dock_upload_.reset();
            }
            last_error_ = std::move(upd.error);
            res.error = last_error_;
            has_unreported_error_ = false;
            if (pending_gpu_clear_) {
                displayed_meta_ = PreviewTextureMetadata{};
                pending_gpu_clear_ = false;
                res.clear_texture = true;
            }
            attach_provisional_updates();
            bump_ui_revision_locked();
            return res;
        }

        if (pending_gpu_clear_) {
            displayed_meta_ = PreviewTextureMetadata{};
            pending_gpu_clear_ = false;
            res.clear_texture = true;
        }
        if (has_unreported_error_) {
            has_unreported_error_ = false;
            res.error = last_error_;
        }
        attach_provisional_updates();
        return res;
    }

    std::string update_inline_previews(const InlinePreviewRequests& requests, InlinePreviewFrames& frames) {
        if (requests.size() <= 1u && frames.size() <= 1u) {
            std::lock_guard<std::mutex> lock(mutex_);
            visible_inline_targets_.clear();
            prune_unshown_seek_decodes_locked();
            if (provisional_inline_meta_.valid) {
                clear_provisional_inline_metadata_locked();
                pending_provisional_inline_gpu_clear_ = true;
                pending_provisional_inline_upload_.reset();
                cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind::InterimInline);
            }
            if (!stopped_inline_preview_token_.empty()) {
                inline_worker_.clear_pending_and_ready();
                inline_fetch_.reset();
            }
            return std::exchange(stopped_inline_preview_token_, {});
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t slot_count = std::clamp<size_t>(requests.size(), 1u, kMaxInlinePreviewTextureSlots);
        frames.resize(std::max(slot_count, inline_textures_.size()));
        std::fill(frames.begin(), frames.end(), InlinePreviewFrame{});
        if (shutting_down_) return {};
        for (size_t i = slot_count; i < inline_textures_.size(); ++i) {
            frames[i].clear_texture = inline_textures_[i].valid;
        }
        inline_textures_.resize(slot_count);
        inline_failed_.resize(slot_count);

        std::array<const OutputMetadataEntry*, kMaxInlinePreviewTextureSlots> metadata{};
        uint64_t visible_outputs = 0u;
        bool viewer_has_priority = false;
        for (size_t i = 1u; i < slot_count; ++i) {
            const auto& request = requests[i];
            auto& frame = frames[i];
            auto& texture = inline_textures_[i];
            const auto* meta = find_output_meta_locked(request.node_id, request.output_id);
            metadata[i] = meta;
            if (request.export_state == InlinePreviewExport::Capturing) {
                if (inline_lease_matches_locked(texture.producer, meta)) {
                    frame.texture = texture;
                    frame.source_width = texture.source_width;
                    frame.source_height = texture.source_height;
                }
                continue;
            }
            if (meta) {
                frame.source_width = meta->source_width;
                frame.source_height = meta->source_height;
                if (request.visible && !meta->tiers.empty() && meta->preview_unavailable.empty()) {
                    ++visible_outputs;
                    viewer_has_priority |= request.width_px == 0.0f;
                }
            }
            if (texture.valid && !inline_lease_matches_locked(texture.producer, meta)
                && !keeps_previous_frame_locked(texture.producer, meta)) {
                texture = {};
                frame.clear_texture = true;
            }
            if (inline_failed_[i] && !inline_lease_matches_locked(inline_failed_[i]->producer, meta)) {
                inline_failed_[i].reset();
            }
        }

        const uint64_t fair_pixels = kInlineResidentPixels / std::max<uint64_t>(visible_outputs, 1u);

        // Snapshot actual shown inline targets so SSE broadcasts and provisional decodes remain
        // strictly bounded by visible non-capturing views.
        visible_inline_targets_.clear();
        for (size_t i = 1u; i < slot_count; ++i) {
            const auto& request = requests[i];
            if (!request.visible || request.export_state == InlinePreviewExport::Capturing || request.node_id.empty()) {
                continue;
            }
            visible_inline_targets_.push_back(VisibleInlineTarget{
                i, request.node_id, request.output_id, request.width_px, fair_pixels,
                request.contain_in_slot, request.export_state == InlinePreviewExport::None});
        }
        prune_unshown_seek_decodes_locked();

        drain_provisional_worker_locked();

        // Refresh metadata pointers in case drain_provisional_worker_locked() just admitted a staged terminal node.
        for (size_t i = 1u; i < slot_count; ++i) {
            const auto* meta = find_output_meta_locked(requests[i].node_id, requests[i].output_id);
            metadata[i] = meta;
            if (meta && requests[i].export_state != InlinePreviewExport::Capturing) {
                frames[i].source_width = meta->source_width;
                frames[i].source_height = meta->source_height;
            }
        }

        const auto requested_inline_width = [&](size_t slot, const OutputMetadataEntry& meta) {
            const auto& request = requests[slot];
            float width = request.width_px;
            const auto anchor = request.contain_in_slot;
            if (width > 0.0f && anchor > 0u && anchor < slot_count && metadata[anchor]
                && requests[anchor].node_id == request.node_id) {
                const auto& reference = *metadata[anchor];
                width = inline_comparison_width_px(width, reference.source_width, reference.source_height,
                    meta.source_width, meta.source_height);
            }
            return width > 0.0f ? static_cast<uint32_t>(std::clamp(std::ceil(width), 1.0f, 65536.0f)) : 0u;
        };

        const auto make_inline_room = [&](size_t slot, uint64_t desired, uint64_t& resident_pixels) {
            const uint64_t current_pixels = texture_pixels(inline_textures_[slot]);
            // Keep all visible cards. Retire offscreen pixels only when a visible replacement needs them.
            for (size_t i = 1u; i < slot_count && resident_pixels - current_pixels + desired > kInlineResidentPixels; ++i) {
                if (requests[i].visible || !inline_textures_[i].valid) continue;
                resident_pixels -= texture_pixels(inline_textures_[i]);
                inline_textures_[i] = {};
                frames[i].clear_texture = true;
                frames[i].upload.reset();
            }
            return resident_pixels - current_pixels + desired <= kInlineResidentPixels;
        };
        const auto find_admitted_seek = [&](const PreviewProducerIdentity& producer) {
            return std::ranges::find_if(admitted_seek_inline_, [&](const auto& admitted) {
                return admitted && admitted->same_output(producer);
            });
        };

        // Consume any admitted full terminal inline upload directly into its committed slot.
        if (pending_committed_inline_upload_.has_value()) {
            ReadyOverlayUpload ready = std::move(*pending_committed_inline_upload_);
            pending_committed_inline_upload_.reset();
            for (size_t i = 1u; i < slot_count; ++i) {
                const auto& request = requests[i];
                if (!request.visible || request.export_state == InlinePreviewExport::Capturing) continue;
                if (request.node_id != ready.image.producer.node_id
                    || request.output_id != ready.image.producer.output_id) continue;
                const auto* meta = metadata[i];
                if (!inline_lease_matches_locked(ready.image.producer, meta)) break;
                const auto admitted_seek = find_admitted_seek(ready.image.producer);
                if (admitted_seek != admitted_seek_inline_.end()) {
                    const auto width = requested_inline_width(i, *meta);
                    const auto* requested = select_preview_tier_descriptor(meta->tiers, width, limits_, fair_pixels);
                    const PreviewTierDescriptor decoded{ready.image.decoded_width, ready.image.decoded_height, ready.image.format};
                    if (requested && *requested != decoded
                        && requested == select_eligible_tier_for_entry_locked(*meta, width, fair_pixels)) {
                        // The view changed during decoding and the new exact tier is fetchable.
                        admitted_seek->reset();
                        break;
                    }
                    const auto& overlay = provisional_inline_meta_;
                    const bool replaces_overlay = overlay.producer.node_id == request.node_id
                        && overlay.producer.output_id == request.output_id;
                    uint64_t resident_pixels = replaces_overlay ? 0u : texture_pixels(overlay);
                    for (const auto& resident : inline_textures_) resident_pixels += texture_pixels(resident);
                    const uint64_t desired = static_cast<uint64_t>(ready.image.decoded_width) * ready.image.decoded_height;
                    if (!make_inline_room(i, desired, resident_pixels)) {
                        admitted_seek->reset();
                        break;
                    }
                }

                if (inline_fetch_ && inline_fetch_->slot == i) {
                    inline_worker_.clear_pending_and_ready();
                    inline_fetch_.reset();
                }
                auto& texture = inline_textures_[i];
                texture.valid = true;
                texture.transport = ready.image.transport;
                texture.format = ready.image.format;
                texture.texture_width = ready.image.decoded_width;
                texture.texture_height = ready.image.decoded_height;
                texture.source_width = ready.image.source_width;
                texture.source_height = ready.image.source_height;
                texture.source_channels = ready.image.source_channels;
                texture.has_alpha = ready.image.has_alpha;
                texture.producer = ready.image.producer;
                texture.input_signature = ready.input_signature;
                frames[i].upload = std::move(ready.image);
                frames[i].clear_texture = false;
                inline_failed_[i].reset();
                if (provisional_inline_meta_.valid
                    && provisional_inline_meta_.producer.node_id == texture.producer.node_id
                    && provisional_inline_meta_.producer.output_id == texture.producer.output_id) {
                    clear_provisional_inline_metadata_locked();
                    pending_provisional_inline_gpu_clear_ = false;
                    pending_provisional_inline_upload_.reset();
                    frames[i].clear_provisional_texture = true;
                }
                break;
            }
        }

        const auto desired_tier = [&](size_t slot) -> const PreviewTierDescriptor* {
            const auto* meta = metadata[slot];
            if (!meta) return nullptr;
            const auto& request = requests[slot];
            const auto width = requested_inline_width(slot, *meta);
            if (request.export_state == InlinePreviewExport::None) {
                const auto& texture = inline_textures_[slot];
                const bool showing_seek_tier = texture.valid && inline_lease_matches_locked(texture.producer, meta)
                    && texture_pixels(texture) <= fair_pixels && find_admitted_seek(texture.producer) != admitted_seek_inline_.end();
                const auto* pending = pending_seek_inline_tier_locked(*meta);
                if (showing_seek_tier || pending) {
                    const auto* requested = select_preview_tier_descriptor(meta->tiers, width, limits_, fair_pixels);
                    if (showing_seek_tier && requested && requested->width == texture.texture_width
                        && requested->height == texture.texture_height && requested->format == texture.format) {
                        // The resident tier remains the stock choice even if there is no URL left for it.
                        return requested;
                    }
                    if (pending && requested) {
                        const auto* cached = select_eligible_tier_for_entry_locked(*meta, width, fair_pixels);
                        return *requested == *pending || cached != requested ? nullptr : cached;
                    }
                }
            }
            return select_eligible_tier_for_entry_locked(*meta, width, fair_pixels);
        };
        if (inline_fetch_) {
            const size_t slot = inline_fetch_->slot;
            const auto* wanted = slot < slot_count && requests[slot].visible ? desired_tier(slot) : nullptr;
            const bool finishing_stop = !stopped_inline_preview_token_.empty();
            if (slot >= slot_count || requests[slot].export_state == InlinePreviewExport::Capturing
                || ((viewer_has_priority || finishing_stop) && !requests[slot].visible)
                || (wanted && *wanted != inline_fetch_->tier)
                || !inline_lease_matches_locked(inline_fetch_->producer, metadata[slot])) {
                inline_worker_.clear_pending_and_ready();
                inline_fetch_.reset();
            } else {
                auto result = inline_worker_.poll_update(inline_worker_.context());
                if (result.kind != PreviewReadyUpdate::Kind::None) {
                    auto finished = std::exchange(inline_fetch_, std::nullopt);
                    if (result.kind == PreviewReadyUpdate::Kind::ImageReady
                        && inline_lease_matches_locked(result.image.producer, metadata[slot])
                        && result.image.valid() && result.image.decoded_width == finished->tier.width
                        && result.image.decoded_height == finished->tier.height) {
                        auto& image = result.image;
                        auto& texture = inline_textures_[slot];
                        texture.valid = true;
                        texture.transport = image.transport;
                        texture.format = image.format;
                        texture.texture_width = image.decoded_width;
                        texture.texture_height = image.decoded_height;
                        texture.source_width = image.source_width;
                        texture.source_height = image.source_height;
                        texture.source_channels = image.source_channels;
                        texture.has_alpha = image.has_alpha;
                        texture.producer = image.producer;
                        texture.input_signature = metadata[slot]->input_signature;
                        frames[slot].upload = std::move(image);
                        frames[slot].clear_texture = false;
                        inline_failed_[slot].reset();
                        if (provisional_inline_meta_.valid
                            && provisional_inline_clear_on_committed_ver_ > 0u
                            && texture.producer.node_id == provisional_inline_meta_.producer.node_id
                            && texture.producer.output_id == provisional_inline_meta_.producer.output_id
                            && texture.producer.output_version >= provisional_inline_clear_on_committed_ver_) {
                            clear_provisional_inline_metadata_locked();
                            pending_provisional_inline_gpu_clear_ = false;
                            pending_provisional_inline_upload_.reset();
                            frames[slot].clear_provisional_texture = true;
                        }
                    } else if (finishing_stop) {
                        // An abandoned Stop snapshot must not leave a transport error on the card.
                        inline_failed_[slot].reset();
                    } else if (result.expired_410 || result.http_status == 410) {
                        mark_handle_evicted_410_locked(finished->producer.preview_handle, result.error);
                    } else if (result.http_status == 422) {
                        mark_tier_rejected_422_locked(finished->producer.preview_handle,
                            finished->tier.width, finished->tier.height, result.error);
                    } else {
                        finished->error = result.error.empty() ? "The preview did not match its advertised image."
                            : std::move(result.error);
                        inline_failed_[slot] = std::move(finished);
                    }
                }
            }
        }
        auto release_stopped_preview = inline_fetch_ ? std::string{} : std::exchange(stopped_inline_preview_token_, {});
        if (slot_count == 1u) {
            if (provisional_inline_meta_.valid) {
                clear_provisional_inline_metadata_locked();
                pending_provisional_inline_gpu_clear_ = true;
                pending_provisional_inline_upload_.reset();
                cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind::InterimInline);
            }
            return release_stopped_preview;
        }

        // Round robin only orders acquisition. Every admitted card keeps its own texture,
        // including when another card is selected or a new card is scrolled into view.
        uint64_t resident_pixels = texture_pixels(provisional_inline_meta_);
        for (const auto& texture : inline_textures_) resident_pixels += texture_pixels(texture);
        const size_t count = slot_count - 1u;
        const size_t start = (inline_next_slot_ - 1u) % count;
        for (size_t n = 0; n < count; ++n) {
            const size_t slot = 1u + (start + n) % count;
            const auto& request = requests[slot];
            auto& frame = frames[slot];
            const auto& texture = inline_textures_[slot];
            const auto* meta = metadata[slot];
            if (texture.valid && !inline_lease_matches_locked(texture.producer, meta)) {
                frame.source_width = texture.source_width;
                frame.source_height = texture.source_height;
            }
            if (!request.visible || request.export_state == InlinePreviewExport::Capturing
                || !meta || !can_fetch_entry_locked(*meta)) {
                if (request.visible && meta && !texture.valid) {
                    frame.error = meta->handle_evicted_410 ? meta->evicted_reason : meta->preview_unavailable;
                }
                continue;
            }
            const auto* tier = desired_tier(slot);
            if (!texture.valid) {
                if (tier && inline_failed_[slot] && inline_failed_[slot]->tier == *tier) {
                    frame.error = inline_failed_[slot]->error;
                } else if (!tier && !meta->rejected_tiers_422.empty()) {
                    frame.error = meta->rejected_tiers_422.back().reason;
                }
            }
            if (!tier || (texture.valid && inline_lease_matches_locked(texture.producer, meta)
                && texture.texture_width == tier->width && texture.texture_height == tier->height
                && texture.format == tier->format)
                || (inline_failed_[slot] && inline_failed_[slot]->tier == *tier)) {
                continue;
            }
            frame.loading = true;
            if (!inline_fetch_) {
                const uint64_t desired = static_cast<uint64_t>(tier->width) * tier->height;
                frame.loading = make_inline_room(slot, desired, resident_pixels)
                    && queue_inline_fetch_locked(slot, *meta, *tier);
                if (frame.loading) inline_next_slot_ = 1u + slot % count;
            }
        }
        for (size_t i = 1u; i < slot_count; ++i) {
            if (requests[i].export_state != InlinePreviewExport::Capturing) frames[i].texture = inline_textures_[i];
        }

        // Attach short-lived provisional inline overlay (slot kProvisionalInlineTextureSlot) to the
        // matching visible non-capturing slot ONLY, keeping committed inline_textures_[i] untouched.
        auto find_visible_slot = [&](std::string_view nid, int oid) -> size_t {
            for (size_t i = 1u; i < slot_count; ++i) {
                if (requests[i].visible
                    && requests[i].export_state != InlinePreviewExport::Capturing
                    && requests[i].node_id == nid
                    && requests[i].output_id == oid) {
                    return i;
                }
            }
            return 0u;
        };

        size_t provisional_slot_idx = 0u;
        if (pending_provisional_inline_upload_.has_value()) {
            ReadyOverlayUpload ready = std::move(*pending_provisional_inline_upload_);
            pending_provisional_inline_upload_.reset();
            const size_t match = (ready.image.valid() && ready.image.producer.document_revision == current_doc_rev_)
                ? find_visible_slot(ready.image.producer.node_id, ready.image.producer.output_id)
                : 0u;
            if (match != 0u) {
                provisional_slot_idx = match;
                if (provisional_inline_meta_.valid
                    && (provisional_inline_meta_.producer.node_id != ready.image.producer.node_id
                        || provisional_inline_meta_.producer.output_id != ready.image.producer.output_id)) {
                    clear_provisional_inline_metadata_locked();
                }
                provisional_inline_meta_.valid = true;
                provisional_inline_meta_.transport = ready.image.transport;
                provisional_inline_meta_.format = ready.image.format;
                provisional_inline_meta_.texture_width = ready.image.decoded_width;
                provisional_inline_meta_.texture_height = ready.image.decoded_height;
                provisional_inline_meta_.source_width = ready.image.source_width;
                provisional_inline_meta_.source_height = ready.image.source_height;
                provisional_inline_meta_.source_channels = ready.image.source_channels;
                provisional_inline_meta_.has_alpha = ready.image.has_alpha;
                ++provisional_inline_meta_.texture_generation;
                provisional_inline_meta_.producer = ready.image.producer;
                provisional_inline_meta_.input_signature = ready.input_signature;
                provisional_inline_clear_on_committed_ver_ = 0u;
                pending_provisional_inline_gpu_clear_ = false;
                frames[match].provisional_texture = provisional_inline_meta_;
                frames[match].upload_provisional = std::move(ready.image);
                frames[match].clear_provisional_texture = false;
                frames[match].source_width = provisional_inline_meta_.source_width;
                frames[match].source_height = provisional_inline_meta_.source_height;
            } else if (provisional_inline_meta_.valid) {
                clear_provisional_inline_metadata_locked();
                pending_provisional_inline_gpu_clear_ = true;
            }
        } else if (provisional_inline_meta_.valid) {
            const size_t match = find_visible_slot(
                provisional_inline_meta_.producer.node_id,
                provisional_inline_meta_.producer.output_id
            );
            if (match != 0u) {
                const bool waiting_committed_replacement = provisional_inline_clear_on_committed_ver_ > 0u;
                const bool replacement_still_pending = frames[match].loading
                    || (inline_fetch_.has_value() && inline_fetch_->slot == match)
                    || (metadata[match] && pending_seek_inline_tier_locked(*metadata[match]));
                if (waiting_committed_replacement && !replacement_still_pending) {
                    // Committed replacement could not be fetched (e.g., pixel budget or decode error):
                    // clear the provisional overlay cleanly so it never strands over stale state.
                    clear_provisional_inline_metadata_locked();
                    pending_provisional_inline_gpu_clear_ = false;
                    frames[match].clear_provisional_texture = true;
                } else {
                    provisional_slot_idx = match;
                    frames[match].provisional_texture = provisional_inline_meta_;
                    frames[match].source_width = provisional_inline_meta_.source_width;
                    frames[match].source_height = provisional_inline_meta_.source_height;
                }
            } else {
                // Card scrolled offscreen, closed, or entered export capture: release temporary slot immediately.
                clear_provisional_inline_metadata_locked();
                pending_provisional_inline_gpu_clear_ = true;
                cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind::InterimInline);
            }
        }

        if (pending_provisional_inline_gpu_clear_ && slot_count > 1u) {
            const size_t clear_slot = provisional_slot_idx != 0u ? provisional_slot_idx : 1u;
            if (!frames[clear_slot].upload_provisional.has_value()) {
                frames[clear_slot].clear_provisional_texture = true;
                pending_provisional_inline_gpu_clear_ = false;
            }
        }

        // If an interim broadcast or staged terminal matches a now-visible inline slot whose tier
        // changed (e.g., card scrolled into view or resized), queue provisional/terminal decode.
        if (provisional_broadcast_ && provisional_broadcast_->version != provisional_inline_failed_version_) {
            VisibleInlineTarget target{};
            if (const ProvisionalOutput* po = find_provisional_output_for_inline_locked(&target)) {
                const PreviewTierDescriptor* wanted = select_provisional_tier_locked(*po, target.width_px, target.pixel_budget);
                const PreviewTierDescriptor shown{
                    provisional_inline_meta_.texture_width, provisional_inline_meta_.texture_height, provisional_inline_meta_.format};
                const bool already_shown = provisional_inline_meta_.valid
                    && provisional_inline_meta_.producer.node_id == provisional_broadcast_->node_id
                    && provisional_inline_meta_.producer.output_id == po->output_id
                    && provisional_inline_meta_.producer.output_version == provisional_broadcast_->version
                    && wanted != nullptr
                    && (shown == *wanted || (po->has_one_shot_tiers && shown.width >= wanted->width
                        && shown.height >= wanted->height && texture_pixels(provisional_inline_meta_) <= target.pixel_budget));
                const bool already_in_flight = provisional_job_.has_value()
                    && provisional_job_->kind == ProvisionalWorkerJob::Kind::InterimInline
                    && provisional_job_->node_id == provisional_broadcast_->node_id
                    && provisional_job_->output_id == po->output_id
                    && provisional_job_->source_version == provisional_broadcast_->version
                    && wanted != nullptr
                    && provisional_job_->tier == *wanted;
                if (wanted != nullptr && !already_shown && !already_in_flight) {
                    provisional_inline_dirty_ = true;
                    maybe_submit_provisional_decode_locked();
                }
            }
        }
        if (!staged_terminals_.empty() || !queued_seek_decodes_.empty()) {
            maybe_submit_provisional_decode_locked();
        }
        return release_stopped_preview;
    }

    void refresh_image_inventory(uint64_t& revision, std::vector<NodePreviewInventory>& inventory) const {
        if (revision == image_inventory_revision_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lock(mutex_);
        inventory.clear();
        for (const auto& [node_id, bucket] : output_meta_by_node_) {
            NodePreviewInventory entry;
            for (const auto& output : bucket.outputs) {
                if (!output.tiers.empty() && output.preview_unavailable.empty()) entry.outputs.push_back(output.output_id);
            }
            if (!entry.outputs.empty()) {
                entry.node_id = node_id;
                inventory.push_back(std::move(entry));
            }
        }
        const auto include_output = [&](auto it, const std::string& node_id, int output_id) {
            if (it == inventory.end()) {
                inventory.push_back(NodePreviewInventory{node_id, {output_id}});
                return std::prev(inventory.end());
            }
            if (std::ranges::find(it->outputs, output_id) == it->outputs.end()) {
                it->outputs.push_back(output_id);
                std::ranges::sort(it->outputs);
            }
            return it;
        };
        // A first reduced preview introduces a card before it has committed image metadata.
        if (provisional_broadcast_ && provisional_broadcast_->document_revision == current_doc_rev_) {
            auto it = std::ranges::find(inventory, provisional_broadcast_->node_id, &NodePreviewInventory::node_id);
            for (const auto& po : provisional_broadcast_->outputs) {
                if (!po.tiers.empty()) {
                    it = include_output(it, provisional_broadcast_->node_id, po.output_id);
                }
            }
        }
        // The admitted inline texture can still be shown after its broadcast has been released.
        const auto& shown = provisional_inline_meta_.producer;
        if (provisional_inline_meta_.valid && shown.document_revision == current_doc_rev_) {
            const auto it = std::ranges::find(inventory, shown.node_id, &NodePreviewInventory::node_id);
            include_output(it, shown.node_id, shown.output_id);
        }
        revision = image_inventory_revision_.load(std::memory_order_relaxed);
    }

    std::optional<InlinePreviewSource> committed_inline_source(const std::string& node_id, int output_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto* meta = find_output_meta_locked(node_id, output_id);
        if (shutting_down_ || !meta || !can_fetch_entry_locked(*meta)
            || meta->source_width == 0u || meta->source_height == 0u
            || meta->source_channels == 0u || meta->source_channels > 4u
            || !select_eligible_tier_for_entry_locked(*meta, 0u, kInlineResidentPixels)
            || std::ranges::any_of(inline_failed_, [&](const auto& failure) {
                return failure && inline_lease_matches_locked(failure->producer, meta);
            })) return std::nullopt;

        InlinePreviewSource source;
        source.producer.node_id = meta->node_id;
        source.producer.output_id = meta->output_id;
        source.producer.document_revision = current_doc_rev_;
        source.producer.run_revision = meta->run_revision;
        source.producer.output_version = meta->output_version;
        source.producer.preview_handle = meta->preview_handle;
        source.source_width = meta->source_width;
        source.source_height = meta->source_height;
        return source;
    }

    bool build_draw_params(
        uint32_t viewport_width,
        uint32_t viewport_height,
        PreviewDrawParams& out_params,
        const PreviewProducerIdentity* expected
    ) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (user_hidden_ || !visible_ || !pane_rect_.valid()
            || viewport_width == 0u || viewport_height == 0u) {
            return false;
        }
        const PreviewTextureMetadata* meta_to_draw = nullptr;
        if (expected != nullptr) {
            if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.same_output(*expected)) {
                meta_to_draw = &provisional_dock_meta_;
            } else if (displayed_meta_.valid && displayed_meta_.producer.same_output(*expected)) {
                meta_to_draw = &displayed_meta_;
            }
        } else if (provisional_dock_meta_.valid) {
            meta_to_draw = &provisional_dock_meta_;
        } else if (displayed_meta_.valid) {
            meta_to_draw = &displayed_meta_;
        }
        if (meta_to_draw == nullptr) {
            return false;
        }
        PreviewLayout layout = viewport_.resolve_layout(
            pane_rect_,
            meta_to_draw->source_width,
            meta_to_draw->source_height,
            dpi_scale_,
            true
        );
        if (!layout.valid) {
            return false;
        }

        // Guard 1:1 full-resolution draws so every fragment pixel center (ix + 0.5, iy + 0.5)
        // lands on an exact texel center (k + 0.5) / N rather than straddling a 0.5px boundary.
        const bool is_exact_1to1_full_res =
            meta_to_draw->texture_width == meta_to_draw->source_width
            && meta_to_draw->texture_height == meta_to_draw->source_height
            && std::abs(layout.source_scale * layout.dpi_scale - 1.0) <= 1e-4;
        if (is_exact_1to1_full_res) {
            const double dpr = layout.dpi_scale;
            const double snapped_x0 = std::round(static_cast<double>(layout.image_rect.x0) * dpr) / dpr;
            const double snapped_y0 = std::round(static_cast<double>(layout.image_rect.y0) * dpr) / dpr;
            const double exact_w = static_cast<double>(meta_to_draw->texture_width) / dpr;
            const double exact_h = static_cast<double>(meta_to_draw->texture_height) / dpr;
            layout.image_rect.x0 = static_cast<float>(snapped_x0);
            layout.image_rect.y0 = static_cast<float>(snapped_y0);
            layout.image_rect.x1 = static_cast<float>(snapped_x0 + exact_w);
            layout.image_rect.y1 = static_cast<float>(snapped_y0 + exact_h);
        }

        out_params = make_preview_draw_params(
            viewport_width,
            viewport_height,
            layout,
            *meta_to_draw,
            backdrop_,
            draw_empty_background_,
            corner_radius_px_,
            border_width_px_,
            draw_layer_,
            apply_scissor_
        );
        if (is_exact_1to1_full_res) {
            out_params.nearest_filter = true;
        }
        return true;
    }

    PreviewDisplayInfo display_info() const {
        std::lock_guard<std::mutex> lock(mutex_);
        PreviewDisplayInfo info{};
        info.visible = visible_ && !user_hidden_;
        info.user_hidden = user_hidden_;
        info.auto_follow = target_node_id_.empty();
        info.target_node_id = target_node_id_;
        info.backdrop = backdrop_;
        info.zoom_mode = viewport_.mode();
        info.last_error = last_error_;
        info.is_loading = active_fetch_.active;

        const OutputMetadataEntry* focused_meta = resolve_focused_meta_locked();
        const bool provisional_shown = provisional_dock_meta_.valid && visible_ && !user_hidden_;
        const bool provisional_available = provisional_shown || (find_provisional_output_for_dock_locked() != nullptr);
        info.has_available_preview = (focused_meta != nullptr) || provisional_available;
        info.has_image = provisional_shown || displayed_meta_.valid;

        if (displayed_meta_.valid) {
            info.displayed_producer = displayed_meta_.producer;
        }

        if (provisional_shown) {
            info.showing_provisional = true;
            info.provisional_slot = kProvisionalDockTextureSlot;
            info.provisional_producer = provisional_dock_meta_.producer;
            info.node_id = provisional_dock_meta_.producer.node_id;
            info.output_id = provisional_dock_meta_.producer.output_id;
            info.source_width = provisional_dock_meta_.source_width;
            info.source_height = provisional_dock_meta_.source_height;
            info.source_channels = provisional_dock_meta_.source_channels;
            info.texture_width = provisional_dock_meta_.texture_width;
            info.texture_height = provisional_dock_meta_.texture_height;
            info.has_alpha = provisional_dock_meta_.has_alpha;
            info.is_handle_transport = false;
            info.showing_full_resolution =
                (provisional_dock_meta_.texture_width == provisional_dock_meta_.source_width
                    && provisional_dock_meta_.texture_height == provisional_dock_meta_.source_height);
            info.max_available_tier_width = provisional_dock_meta_.texture_width;
            info.max_available_tier_height = provisional_dock_meta_.texture_height;
            if (pane_rect_.valid()) {
                const PreviewLayout layout = viewport_.resolve_layout(
                    pane_rect_,
                    provisional_dock_meta_.source_width,
                    provisional_dock_meta_.source_height,
                    dpi_scale_,
                    true
                );
                info.zoom_percent = PreviewViewport::real_size_percent(layout);
            }
        } else if (displayed_meta_.valid) {
            info.node_id = displayed_meta_.producer.node_id;
            info.output_id = displayed_meta_.producer.output_id;
            info.source_width = displayed_meta_.source_width;
            info.source_height = displayed_meta_.source_height;
            info.source_channels = displayed_meta_.source_channels;
            info.texture_width = displayed_meta_.texture_width;
            info.texture_height = displayed_meta_.texture_height;
            info.has_alpha = displayed_meta_.has_alpha;
            info.is_handle_transport = (displayed_meta_.transport == PreviewTransportKind::HandleV1);
            info.showing_full_resolution =
                (displayed_meta_.texture_width == displayed_meta_.source_width
                    && displayed_meta_.texture_height == displayed_meta_.source_height);
            info.is_upgrading = active_fetch_.active
                && active_fetch_.node_id == displayed_meta_.producer.node_id
                && active_fetch_.output_id == displayed_meta_.producer.output_id
                && active_fetch_.preview_handle == displayed_meta_.producer.preview_handle;
            if (pane_rect_.valid()) {
                const PreviewLayout layout = viewport_.resolve_layout(
                    pane_rect_,
                    displayed_meta_.source_width,
                    displayed_meta_.source_height,
                    dpi_scale_,
                    true
                );
                info.zoom_percent = PreviewViewport::real_size_percent(layout);
            }
        } else if (focused_meta != nullptr) {
            info.node_id = focused_meta->node_id;
            info.output_id = focused_meta->output_id;
            info.source_width = focused_meta->source_width;
            info.source_height = focused_meta->source_height;
            info.source_channels = focused_meta->source_channels;
            info.has_alpha = (focused_meta->source_channels == 4u);
            info.is_handle_transport = (focused_meta->transport == PreviewTransportKind::HandleV1);
            if (pane_rect_.valid()) {
                const PreviewLayout layout = viewport_.resolve_layout(
                    pane_rect_,
                    focused_meta->source_width,
                    focused_meta->source_height,
                    dpi_scale_,
                    true
                );
                info.zoom_percent = PreviewViewport::real_size_percent(layout);
            }
        } else if (const ProvisionalOutput* prov_out = find_provisional_output_for_dock_locked();
                   prov_out != nullptr && provisional_broadcast_.has_value()) {
            info.node_id = provisional_broadcast_->node_id;
            info.output_id = prov_out->output_id;
            info.source_width = prov_out->source_width;
            info.source_height = prov_out->source_height;
            info.source_channels = prov_out->source_channels;
            info.has_alpha = (prov_out->source_channels == 4u);
            info.is_loading = true;
        } else {
            info.node_id = !target_node_id_.empty() ? target_node_id_ : active_node_id_;
            if (target_output_id_.has_value()) {
                info.output_id = *target_output_id_;
            } else if (active_output_id_.has_value()) {
                info.output_id = *active_output_id_;
            }
        }

        if (!provisional_shown && focused_meta != nullptr) {
            const PreviewTierDescriptor* widest_eligible =
                select_eligible_tier_for_entry_locked(*focused_meta, 0u);
            if (widest_eligible != nullptr) {
                info.max_available_tier_width = widest_eligible->width;
                info.max_available_tier_height = widest_eligible->height;
            } else if (displayed_meta_.valid) {
                info.max_available_tier_width = displayed_meta_.texture_width;
                info.max_available_tier_height = displayed_meta_.texture_height;
            }

            bool source_tier_in_list = false;
            bool source_tier_eligible = false;
            const RejectedTierRecord* source_tier_422 = nullptr;
            bool any_limit_eligible_tier = false;
            const RejectedTierRecord* any_422_tier = nullptr;
            for (const auto& t : focused_meta->tiers) {
                const bool within_lim = is_tier_dimensions_within_limits(t.width, t.height, limits_);
                if (within_lim) {
                    any_limit_eligible_tier = true;
                }
                const RejectedTierRecord* rej = (focused_meta->transport == PreviewTransportKind::HandleV1)
                    ? find_entry_rejected_tier_422(*focused_meta, t.width, t.height)
                    : nullptr;
                if (rej != nullptr && any_422_tier == nullptr) {
                    any_422_tier = rej;
                }
                if (t.width == focused_meta->source_width && t.height == focused_meta->source_height) {
                    source_tier_in_list = true;
                    source_tier_422 = rej;
                    if (within_lim && rej == nullptr) {
                        source_tier_eligible = true;
                    }
                }
            }
            const bool displaying_focused = displayed_meta_.valid
                && displayed_meta_.producer.node_id == focused_meta->node_id
                && displayed_meta_.producer.output_id == focused_meta->output_id
                && (displayed_meta_.producer.output_version == 0u
                    || displayed_meta_.producer.output_version == focused_meta->output_version)
                && (focused_meta->transport != PreviewTransportKind::HandleV1
                    || displayed_meta_.producer.preview_handle == focused_meta->preview_handle);

            info.source_tier_available =
                (!focused_meta->handle_evicted_410 && !focused_meta->handle_retired && source_tier_eligible)
                || (displaying_focused && info.showing_full_resolution);

            if (!focused_meta->preview_unavailable.empty()) {
                info.preview_unavailable = focused_meta->preview_unavailable;
            } else if (focused_meta->handle_evicted_410 && !displaying_focused) {
                info.preview_unavailable = focused_meta->evicted_reason;
            } else if (focused_meta->transport == PreviewTransportKind::HandleV1
                && focused_meta->tiers.empty()) {
                info.preview_unavailable = "Backend reported no available preview tiers for this output.";
            } else if (focused_meta->transport == PreviewTransportKind::HandleV1
                && widest_eligible == nullptr) {
                if (any_limit_eligible_tier && any_422_tier != nullptr) {
                    info.preview_unavailable = any_422_tier->reason;
                } else {
                    info.preview_unavailable = "No preview tier satisfies configured GPU/decode limit (max "
                        + std::to_string(limits_.max_decode_dimension) + " px).";
                }
            }

            if (info.is_upgrading) {
                info.resolution_reason = "Loading "
                    + dims_str(active_fetch_.tier_width, active_fetch_.tier_height)
                    + " tier (showing "
                    + dims_str(info.texture_width, info.texture_height) + " preview)...";
            } else if (focused_meta->handle_evicted_410 && displaying_focused) {
                info.resolution_reason = format_410_with_lower_res(
                    focused_meta->evicted_reason,
                    displayed_meta_.texture_width,
                    displayed_meta_.texture_height
                );
            } else if (displaying_focused && !info.showing_full_resolution && !info.source_tier_available) {
                if (source_tier_422 != nullptr) {
                    info.resolution_reason = "Full "
                        + dims_str(info.source_width, info.source_height)
                        + " tier unavailable (" + source_tier_422->reason
                        + "); showing "
                        + dims_str(info.texture_width, info.texture_height) + " preview.";
                } else if (source_tier_in_list) {
                    info.resolution_reason = "Full "
                        + dims_str(info.source_width, info.source_height)
                        + " tier exceeds GPU/decode limit ("
                        + std::to_string(limits_.max_decode_dimension)
                        + " px); showing "
                        + dims_str(info.texture_width, info.texture_height) + " preview.";
                } else {
                    info.resolution_reason = "Full "
                        + dims_str(info.source_width, info.source_height)
                        + " source tier not available from backend; showing "
                        + dims_str(info.texture_width, info.texture_height) + " preview.";
                }
            }
        }

        const std::string& focus_node = !target_node_id_.empty() ? target_node_id_ : info.node_id;
        if (!focus_node.empty()) {
            if (const auto it = output_meta_by_node_.find(focus_node); it != output_meta_by_node_.end()) {
                info.available_outputs.reserve(it->second.outputs.size());
                for (const auto& entry : it->second.outputs) {
                    info.available_outputs.push_back(entry.output_id);
                }
            }
            if (provisional_shown
                && provisional_dock_meta_.producer.node_id == focus_node
                && std::ranges::find(info.available_outputs, provisional_dock_meta_.producer.output_id)
                    == info.available_outputs.end()) {
                info.available_outputs.push_back(provisional_dock_meta_.producer.output_id);
                std::ranges::sort(info.available_outputs);
            }
        }
        return info;
    }

private:
    bool inline_lease_matches_locked(
        const PreviewProducerIdentity& producer, const OutputMetadataEntry* meta
    ) const noexcept {
        return meta && producer.document_revision == current_doc_rev_
            && producer.run_revision == meta->run_revision
            && producer.node_id == meta->node_id && producer.output_id == meta->output_id
            && producer.output_version == meta->output_version && producer.preview_handle == meta->preview_handle;
    }

    bool keeps_previous_frame_locked(
        const PreviewProducerIdentity& producer, const OutputMetadataEntry* meta
    ) const noexcept {
        return meta && producer.document_revision == current_doc_rev_
            && producer.node_id == meta->node_id && producer.output_id == meta->output_id
            // Automatic sources use run revision zero and still advance the output version.
            && (meta->run_revision == 0u || producer.run_revision <= meta->run_revision)
            && producer.output_version < meta->output_version
            && producer.output_version >= meta->first_output_version
            && !meta->tiers.empty() && meta->preview_unavailable.empty();
    }

    bool can_fetch_entry_locked(const OutputMetadataEntry& meta) const noexcept {
        if (!meta.preview_unavailable.empty() || meta.tiers.empty()) {
            return false;
        }
        if (meta.transport == PreviewTransportKind::HandleV1) {
            return !meta.handle_evicted_410
                && !meta.handle_retired
                && committed_handle_run_rev_ > 0u
                && committed_handle_run_rev_ > revoked_ordinary_run_rev_
                && meta.run_revision == committed_handle_run_rev_
                && !meta.run_token.empty()
                && meta.backend_port != 0u
                && is_valid_preview_handle(meta.preview_handle);
        }
        if (meta.run_revision != 0u && meta.run_revision <= revoked_run_rev_) {
            return false;
        }
        const auto* cached = find_legacy_cached_output_locked(meta.node_id, meta.output_id);
        return cached != nullptr && cached->output_version == meta.output_version && !cached->tiers.empty();
    }

    bool can_admit_committed_update_locked(const OutputMetadataEntry& meta) const noexcept {
        if (meta.transport == PreviewTransportKind::HandleV1) {
            return !meta.handle_retired
                && committed_handle_run_rev_ > 0u
                && committed_handle_run_rev_ > revoked_ordinary_run_rev_
                && meta.run_revision == committed_handle_run_rev_;
        }
        return meta.run_revision == 0u || meta.run_revision > revoked_run_rev_;
    }

    bool queue_inline_fetch_locked(size_t slot, const OutputMetadataEntry& meta, const PreviewTierDescriptor& tier) {
        PreviewDecodeRequest request{};
        request.transport = meta.transport;
        request.producer.node_id = meta.node_id;
        request.producer.output_id = meta.output_id;
        request.producer.document_revision = current_doc_rev_;
        request.producer.run_revision = meta.run_revision;
        request.producer.output_version = meta.output_version;
        request.producer.preview_handle = meta.preview_handle;
        request.source_width = meta.source_width;
        request.source_height = meta.source_height;
        request.source_channels = meta.source_channels;
        request.tier_width = tier.width;
        request.tier_height = tier.height;
        request.format = tier.format;
        if (meta.transport == PreviewTransportKind::HandleV1) {
            // Always fetch committed HandleV1 using the original owning run's token & port,
            // never a newer retainPreviewSession gesture token.
            request.backend_port = meta.backend_port;
            request.run_token = meta.run_token;
            request.preview_handle = meta.preview_handle;
        } else {
            const auto* cached = find_legacy_cached_output_locked(meta.node_id, meta.output_id);
            const auto* selected = cached && cached->output_version == meta.output_version ? cached->find(tier) : nullptr;
            if (selected) {
                cached->lru_seq = ++cache_lru_clock_;
                request.data_url = selected->data_url;
            }
        }
        if (!request.is_valid_payload()) return false;

        PreviewContext context{};
        context.document_revision = current_doc_rev_;
        context.run_revision = meta.run_revision;
        context.target_node_id = meta.node_id;
        context.target_output_id = meta.output_id;
        inline_worker_.set_context(context);
        InlineFetch fetch{slot, request.producer, tier};
        if (inline_worker_.submit_request(std::move(request)) != PreviewSubmitStatus::Queued) {
            inline_failed_[slot] = std::move(fetch);
            return false;
        }
        inline_fetch_ = std::move(fetch);
        return true;
    }

    void on_worker_notify() {
        NotifyCallback cb;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                return;
            }
            bump_ui_revision_locked();
            cb = notify_cb_;
        }
        if (cb) {
            cb();
        }
    }

    bool matches_active_fetch_locked(const PreviewProducerIdentity& p) const noexcept {
        return active_fetch_.active
            && active_fetch_.node_id == p.node_id
            && active_fetch_.output_id == p.output_id
            && active_fetch_.output_version == p.output_version
            && active_fetch_.preview_handle == p.preview_handle;
    }

    void bump_ui_revision_locked() noexcept {
        ui_rev_atomic_.fetch_add(1u, std::memory_order_release);
    }

    bool resolve_active_source_dims_locked(uint32_t& out_w, uint32_t& out_h) const noexcept {
        if (provisional_dock_meta_.valid && visible_ && !user_hidden_
            && provisional_dock_meta_.source_width > 0u && provisional_dock_meta_.source_height > 0u) {
            out_w = provisional_dock_meta_.source_width;
            out_h = provisional_dock_meta_.source_height;
            return true;
        }
        if (displayed_meta_.valid && displayed_meta_.source_width > 0u && displayed_meta_.source_height > 0u) {
            out_w = displayed_meta_.source_width;
            out_h = displayed_meta_.source_height;
            return true;
        }
        if (const OutputMetadataEntry* meta = resolve_focused_meta_locked()) {
            if (meta->source_width > 0u && meta->source_height > 0u) {
                out_w = meta->source_width;
                out_h = meta->source_height;
                return true;
            }
        }
        return false;
    }

    uint32_t desired_tier_width_for_locked(uint32_t source_width, uint32_t source_height) const noexcept {
        if (viewport_.mode() == PreviewZoomMode::ActualSize) {
            return 0u; // 1:1 explicitly requests original lossless dimensions when available
        }
        if (!pane_rect_.valid()) {
            // Initially collapsed auto-show pane: request sensible fit tier (default 512px)
            // and seamlessly upgrade once set_pane_rect() provides the opened pane width.
            return default_fit_width_px_;
        }
        if (source_width == 0u || source_height == 0u) {
            const double est = std::ceil(static_cast<double>(pane_rect_.width()) * dpi_scale_);
            return static_cast<uint32_t>(std::clamp(est, 256.0, 65536.0));
        }
        const PreviewLayout layout = viewport_.resolve_layout(
            pane_rect_, source_width, source_height, dpi_scale_, true
        );
        if (!layout.valid) {
            return default_fit_width_px_;
        }
        const double disp_device_w = static_cast<double>(layout.image_rect.width()) * layout.dpi_scale;
        if (disp_device_w >= static_cast<double>(source_width) - 0.5) {
            return 0u; // visible physical image width >= source width: request original lossless dims
        }
        return static_cast<uint32_t>(std::clamp(std::ceil(disp_device_w), 1.0, 65536.0));
    }

    uint32_t desired_tier_width_locked() const noexcept {
        uint32_t src_w = 0;
        uint32_t src_h = 0;
        if (resolve_active_source_dims_locked(src_w, src_h)) {
            return desired_tier_width_for_locked(src_w, src_h);
        }
        if (!pane_rect_.valid()) {
            return default_fit_width_px_;
        }
        const double est = std::ceil(static_cast<double>(pane_rect_.width()) * dpi_scale_);
        return static_cast<uint32_t>(std::clamp(est, 256.0, 65536.0));
    }

    PreviewContext build_worker_context_locked() const {
        PreviewContext ctx{};
        ctx.document_revision = current_doc_rev_;
        ctx.run_revision = dock_worker_run_rev_;
        ctx.selection_revision = selection_rev_;
        ctx.target_node_id = target_node_id_;
        ctx.target_output_id = target_output_id_;
        ctx.target_width_px = desired_tier_width_locked();
        return ctx;
    }

    void sync_worker_context_locked() {
        worker_.set_context(build_worker_context_locked());
    }

    const PreviewTextureMetadata* find_best_admitted_texture_locked(
        std::string_view node_id, int output_id
    ) const noexcept {
        const PreviewTextureMetadata* best = nullptr;
        auto consider = [&](const PreviewTextureMetadata& tex) noexcept {
            if (!tex.valid
                || tex.producer.document_revision != current_doc_rev_
                || tex.producer.node_id != node_id
                || tex.producer.output_id != output_id) {
                return;
            }
            if (!best
                || tex.producer.output_version > best->producer.output_version
                || (tex.producer.output_version == best->producer.output_version
                    && tex.producer.run_revision > best->producer.run_revision)
                || (tex.producer.output_version == best->producer.output_version
                    && tex.producer.run_revision == best->producer.run_revision
                    && texture_pixels(tex) > texture_pixels(*best))) {
                best = &tex;
            }
        };
        consider(displayed_meta_);
        for (size_t i = 1u; i < inline_textures_.size(); ++i) {
            consider(inline_textures_[i]);
        }
        return best;
    }

    void retire_active_run_keep_admitted_locked(std::string* out_token_to_release,
                                               std::string_view pending_inline_handle = {}) {
        if (out_token_to_release) {
            *out_token_to_release = std::move(committed_handle_token_);
        }
        committed_handle_token_.clear();
        committed_handle_port_ = 0u;
        active_fetch_ = ActiveFetchState{};
        worker_.clear_pending_and_ready();
        if (pending_inline_handle.empty()) {
            inline_worker_.clear_pending_and_ready();
            inline_fetch_.reset();
        }
        inline_failed_.clear();
        evicted_handles_410_.clear();
        rejected_tiers_422_history_.clear();

        bool inventory_changed = false;
        for (auto it = output_meta_by_node_.begin(); it != output_meta_by_node_.end(); ) {
            const bool adopted = has_adopted_source_gate_locked(it->first);
            auto& outputs = it->second.outputs;
            for (auto oit = outputs.begin(); oit != outputs.end(); ) {
                OutputMetadataEntry& entry = *oit;
                if (!pending_inline_handle.empty() && entry.preview_handle == pending_inline_handle) {
                    entry.handle_retired = true;
                    entry.run_token.clear();
                    entry.backend_port = 0u;
                    entry.tiers = {inline_fetch_->tier};
                    ++oit;
                    continue;
                }
                // An adopted source may have broadcast before advance_run_locked,
                // while the same card still displays a previous decoded image.
                if (adopted && entry.run_revision == 0u && entry.transport == PreviewTransportKind::LegacyDataUrl
                    && can_fetch_entry_locked(entry)) {
                    ++oit;
                    continue;
                }
                const PreviewTextureMetadata* admitted =
                    find_best_admitted_texture_locked(entry.node_id, entry.output_id);
                if (admitted != nullptr) {
                    const bool same_admitted =
                        entry.run_revision == admitted->producer.run_revision
                        && entry.output_version == admitted->producer.output_version
                        && entry.preview_handle == admitted->producer.preview_handle;
                    if (!same_admitted) {
                        // Roll back any un-admitted in-flight broadcast (e.g., progressive frame #k+1
                        // interrupted at Stop) to the latest fully admitted pixels and metadata.
                        entry.transport = admitted->transport;
                        entry.source_width = admitted->source_width;
                        entry.source_height = admitted->source_height;
                        entry.source_channels = admitted->source_channels;
                        entry.preview_handle = admitted->producer.preview_handle;
                        entry.run_revision = admitted->producer.run_revision;
                        entry.output_version = admitted->producer.output_version;
                        entry.input_signature = admitted->input_signature;
                        entry.preview_unavailable.clear();
                        entry.handle_evicted_410 = false;
                        entry.evicted_reason.clear();
                        entry.rejected_tiers_422.clear();
                        inventory_changed = true;
                    }
                    if (entry.transport == PreviewTransportKind::HandleV1) {
                        entry.handle_retired = true;
                        entry.run_token.clear();
                        entry.backend_port = 0u;
                        entry.tiers = {PreviewTierDescriptor{
                            admitted->texture_width, admitted->texture_height, admitted->format}};
                    } else if (!same_admitted) {
                        entry.tiers = {PreviewTierDescriptor{
                            admitted->texture_width, admitted->texture_height, admitted->format}};
                    }
                    ++oit;
                } else {
                    // No resident GPU pixels for this output: retain self-contained local legacy
                    // data URLs (e.g., automatic source previews or committed terminal renders),
                    // and prune un-admitted HandleV1 entries whose backend handles are being retired.
                    const LegacyCachedOutput* cached = (entry.transport == PreviewTransportKind::LegacyDataUrl)
                        ? find_legacy_cached_output_locked(entry.node_id, entry.output_id)
                        : nullptr;
                    const bool has_local_legacy = cached != nullptr
                        && cached->output_version == entry.output_version
                        && !entry.tiers.empty()
                        && entry.preview_unavailable.empty();
                    if (has_local_legacy) {
                        ++oit;
                    } else {
                        erase_legacy_cached_output_locked(entry.node_id, entry.output_id);
                        oit = outputs.erase(oit);
                        inventory_changed = true;
                    }
                }
            }
            if (outputs.empty()) {
                it = output_meta_by_node_.erase(it);
                inventory_changed = true;
            } else {
                ++it;
            }
        }
        if (inventory_changed) {
            image_inventory_revision_.fetch_add(1u, std::memory_order_release);
        }

        if (displayed_meta_.valid) {
            const OutputMetadataEntry* live_meta = find_output_meta_locked(
                displayed_meta_.producer.node_id, displayed_meta_.producer.output_id
            );
            const bool adopted_source = live_meta != nullptr && live_meta->run_revision == 0u
                && has_adopted_source_gate_locked(live_meta->node_id);
            const bool keep_displayed = live_meta != nullptr
                && displayed_meta_.producer.document_revision == current_doc_rev_
                && ((displayed_meta_.producer.run_revision == live_meta->run_revision
                        && displayed_meta_.producer.output_version == live_meta->output_version
                        && (live_meta->transport != PreviewTransportKind::HandleV1
                            || displayed_meta_.producer.preview_handle == live_meta->preview_handle))
                    || ((live_meta->handle_retired || adopted_source)
                        && keeps_previous_frame_locked(displayed_meta_.producer, live_meta)));
            if (!keep_displayed) {
                displayed_meta_ = PreviewTextureMetadata{};
                pending_gpu_clear_ = true;
            }
        }

        if (!active_node_id_.empty()
            && find_output_meta_locked(active_node_id_, active_output_id_) == nullptr) {
            if (displayed_meta_.valid) {
                active_node_id_ = displayed_meta_.producer.node_id;
                active_output_id_ = displayed_meta_.producer.output_id;
            } else {
                active_node_id_.clear();
                active_output_id_.reset();
            }
        }
        if (!latest_broadcast_node_id_.empty()
            && find_output_meta_locked(latest_broadcast_node_id_, latest_broadcast_output_id_) == nullptr) {
            latest_broadcast_node_id_.clear();
            latest_broadcast_output_id_.reset();
            if (displayed_meta_.valid) {
                latest_broadcast_node_id_ = displayed_meta_.producer.node_id;
                latest_broadcast_output_id_ = displayed_meta_.producer.output_id;
            } else {
                uint64_t best_touch = 0u;
                for (const auto& [nid, bucket] : output_meta_by_node_) {
                    for (const auto& out : bucket.outputs) {
                        if (latest_broadcast_node_id_.empty() || out.last_touched_seq > best_touch) {
                            best_touch = out.last_touched_seq;
                            latest_broadcast_node_id_ = nid;
                            latest_broadcast_output_id_ = out.output_id;
                        }
                    }
                }
            }
        }
    }

    void clear_current_run_state_locked() {
        frame_preview_run_ = false;
        sized_preview_.reset();
        discard_all_provisional_state_locked(/*emit_gpu_clear=*/false);
        visible_inline_targets_.clear();
        inline_worker_.clear_pending_and_ready();
        inline_fetch_.reset();
        stopped_inline_preview_token_.clear();
        inline_failed_.clear();
        legacy_cache_.clear();
        cached_bytes_ = 0u;
        if (!output_meta_by_node_.empty()) {
            output_meta_by_node_.clear();
            image_inventory_revision_.fetch_add(1u, std::memory_order_release);
        }
        evicted_handles_410_.clear();
        rejected_tiers_422_history_.clear();
        active_node_id_.clear();
        active_output_id_.reset();
        latest_broadcast_node_id_.clear();
        latest_broadcast_output_id_.reset();
        active_fetch_ = ActiveFetchState{};
        meta_touch_clock_ = 0u;
    }

    static const RejectedTierRecord* find_entry_rejected_tier_422(
        const OutputMetadataEntry& meta,
        uint32_t width,
        uint32_t height
    ) noexcept {
        for (const auto& r : meta.rejected_tiers_422) {
            if (r.width == width && r.height == height) {
                return &r;
            }
        }
        return nullptr;
    }

    static void record_entry_rejected_tier_422(
        OutputMetadataEntry& meta,
        uint32_t width,
        uint32_t height,
        const std::string& reason
    ) {
        for (auto& r : meta.rejected_tiers_422) {
            if (r.width == width && r.height == height) {
                r.reason = reason;
                return;
            }
        }
        meta.rejected_tiers_422.push_back(RejectedTierRecord{width, height, reason});
    }

    const EvictedHandleEntry* find_evicted_handle_410_locked(std::string_view handle) const noexcept {
        if (handle.empty()) {
            return nullptr;
        }
        for (const auto& e : evicted_handles_410_) {
            if (e.preview_handle == handle) {
                return &e;
            }
        }
        return nullptr;
    }

    void mark_handle_evicted_410_locked(const std::string& handle, const std::string& reason) {
        if (handle.empty()) {
            return;
        }
        auto hist = std::find_if(
            evicted_handles_410_.begin(),
            evicted_handles_410_.end(),
            [&](const EvictedHandleEntry& e) noexcept { return e.preview_handle == handle; }
        );
        if (hist != evicted_handles_410_.end()) {
            hist->reason = reason;
        } else {
            if (evicted_handles_410_.size() >= kMaxEvictedHandleHistory) {
                evicted_handles_410_.erase(evicted_handles_410_.begin());
            }
            evicted_handles_410_.push_back(EvictedHandleEntry{handle, reason});
        }
        for (auto& [nid, bucket] : output_meta_by_node_) {
            (void)nid;
            for (auto& entry : bucket.outputs) {
                if (entry.transport == PreviewTransportKind::HandleV1 && entry.preview_handle == handle) {
                    entry.handle_evicted_410 = true;
                    entry.evicted_reason = reason;
                }
            }
        }
    }

    void mark_tier_rejected_422_locked(
        const std::string& handle,
        uint32_t width,
        uint32_t height,
        const std::string& reason
    ) {
        if (handle.empty() || width == 0u || height == 0u) {
            return;
        }
        // Always retain per-tier 422 directly on every resident handle until replacement.
        for (auto& [nid, bucket] : output_meta_by_node_) {
            (void)nid;
            for (auto& entry : bucket.outputs) {
                if (entry.transport == PreviewTransportKind::HandleV1 && entry.preview_handle == handle) {
                    record_entry_rejected_tier_422(entry, width, height, reason);
                }
            }
        }
        // Also record in bounded deduplicated run history for handles later evicted and replayed.
        auto hist = std::find_if(
            rejected_tiers_422_history_.begin(),
            rejected_tiers_422_history_.end(),
            [&](const RejectedTierHistoryEntry& e) noexcept {
                return e.preview_handle == handle && e.width == width && e.height == height;
            }
        );
        if (hist != rejected_tiers_422_history_.end()) {
            hist->reason = reason;
            return;
        }
        if (rejected_tiers_422_history_.size() >= kMaxRejectedTierHistory) {
            rejected_tiers_422_history_.erase(rejected_tiers_422_history_.begin());
        }
        rejected_tiers_422_history_.push_back(RejectedTierHistoryEntry{handle, width, height, reason});
    }

    void restore_handle_tombstones_locked(OutputMetadataEntry& entry) const {
        entry.handle_evicted_410 = false;
        entry.evicted_reason.clear();
        entry.rejected_tiers_422.clear();
        if (entry.transport != PreviewTransportKind::HandleV1 || entry.preview_handle.empty()) {
            return;
        }
        if (const EvictedHandleEntry* ev = find_evicted_handle_410_locked(entry.preview_handle)) {
            entry.handle_evicted_410 = true;
            entry.evicted_reason = ev->reason;
        }
        for (const auto& h : rejected_tiers_422_history_) {
            if (h.preview_handle == entry.preview_handle) {
                record_entry_rejected_tier_422(entry, h.width, h.height, h.reason);
            }
        }
    }

    const PreviewTierDescriptor* select_eligible_tier_for_entry_locked(
        const OutputMetadataEntry& meta,
        uint32_t target_width_px,
        uint64_t pixel_budget = UINT64_MAX
    ) const noexcept {
        auto better_largest = [](const PreviewTierDescriptor* cand, const PreviewTierDescriptor* cur) noexcept {
            if (!cur) return true;
            if (cand->width != cur->width) return cand->width > cur->width;
            if (cand->height != cur->height) return cand->height > cur->height;
            return cand->format == PreviewImageFormat::Png && cur->format != PreviewImageFormat::Png;
        };
        auto better_smallest_ge = [](const PreviewTierDescriptor* cand, const PreviewTierDescriptor* cur) noexcept {
            if (!cur) return true;
            if (cand->width != cur->width) return cand->width < cur->width;
            if (cand->height != cur->height) return cand->height < cur->height;
            return cand->format == PreviewImageFormat::Png && cur->format != PreviewImageFormat::Png;
        };

        const PreviewTierDescriptor* largest = nullptr;
        const PreviewTierDescriptor* smallest_ge = nullptr;
        const auto* cached = meta.transport == PreviewTransportKind::LegacyDataUrl
            ? find_legacy_cached_output_locked(meta.node_id, meta.output_id) : nullptr;
        for (const auto& t : meta.tiers) {
            if (static_cast<uint64_t>(t.width) * t.height > pixel_budget
                || !is_tier_dimensions_within_limits(t.width, t.height, limits_)) {
                continue;
            }
            if (meta.transport == PreviewTransportKind::LegacyDataUrl) {
                if (!cached || cached->output_version != meta.output_version || !cached->find(t)) continue;
            } else if (find_entry_rejected_tier_422(meta, t.width, t.height) != nullptr) continue;
            if (better_largest(&t, largest)) {
                largest = &t;
            }
            if (target_width_px > 0u && t.width >= target_width_px && better_smallest_ge(&t, smallest_ge)) {
                smallest_ge = &t;
            }
        }
        if (target_width_px == 0u) {
            return largest;
        }
        return smallest_ge ? smallest_ge : largest;
    }

    bool is_node_protected_locked(const std::string& nid) const noexcept {
        if (nid.empty()) {
            return false;
        }
        if (!target_node_id_.empty() && nid == target_node_id_) {
            return true;
        }
        if (!active_node_id_.empty() && nid == active_node_id_) {
            return true;
        }
        if (displayed_meta_.valid && nid == displayed_meta_.producer.node_id) {
            return true;
        }
        if (active_fetch_.active && nid == active_fetch_.node_id) {
            return true;
        }
        if ((sized_preview_ && sized_preview_->node_id == nid)
            || (provisional_broadcast_ && provisional_broadcast_->node_id == nid)
            || (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == nid)
            || (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == nid)
            || staged_terminals_.contains(nid)) {
            return true;
        }
        return std::any_of(inline_textures_.begin(), inline_textures_.end(), [&](const auto& texture) {
            return texture.valid && texture.producer.node_id == nid;
        }) || (inline_fetch_ && inline_fetch_->producer.node_id == nid);
    }

    bool is_output_protected_locked(const std::string& nid, int oid) const noexcept {
        const bool node_focused = (!target_node_id_.empty() && nid == target_node_id_)
            || (!active_node_id_.empty() && nid == active_node_id_);
        if (node_focused && target_output_id_.has_value() && oid == *target_output_id_) {
            return true;
        }
        if (node_focused && active_output_id_.has_value() && oid == *active_output_id_) {
            return true;
        }
        if (displayed_meta_.valid
            && displayed_meta_.producer.node_id == nid
            && displayed_meta_.producer.output_id == oid) {
            return true;
        }
        if (active_fetch_.active
            && active_fetch_.node_id == nid
            && active_fetch_.output_id == oid) {
            return true;
        }
        if ((sized_preview_ && sized_preview_->node_id == nid
                && sized_preview_->output_id.has_value() && *sized_preview_->output_id == oid)
            || (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == nid
                && provisional_dock_meta_.producer.output_id == oid)
            || (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == nid
                && provisional_inline_meta_.producer.output_id == oid)) {
            return true;
        }
        return std::any_of(inline_textures_.begin(), inline_textures_.end(), [&](const auto& texture) {
            return texture.valid && texture.producer.node_id == nid && texture.producer.output_id == oid;
        }) || (inline_fetch_ && inline_fetch_->producer.node_id == nid && inline_fetch_->producer.output_id == oid);
    }

    void touch_output_meta_locked(const std::string& node_id, int output_id) noexcept {
        auto it = output_meta_by_node_.find(node_id);
        if (it == output_meta_by_node_.end()) {
            return;
        }
        const uint64_t now = ++meta_touch_clock_;
        it->second.last_touched_seq = now;
        for (auto& e : it->second.outputs) {
            if (e.output_id == output_id) {
                e.last_touched_seq = now;
                break;
            }
        }
    }

    // Evicts the least-relevant unselected/unpinned node when output_meta_by_node_ is at capacity.
    // Leave room above renderer slots for independent focused and in-flight previews.
    void evict_one_node_meta_locked() {
        auto victim = output_meta_by_node_.end();
        bool victim_is_latest = true;

        for (auto it = output_meta_by_node_.begin(); it != output_meta_by_node_.end(); ++it) {
            if (is_node_protected_locked(it->first)) {
                continue;
            }
            const bool is_latest = (!latest_broadcast_node_id_.empty() && it->first == latest_broadcast_node_id_);
            if (victim == output_meta_by_node_.end()
                || (victim_is_latest && !is_latest)
                || (victim_is_latest == is_latest
                    && it->second.last_touched_seq < victim->second.last_touched_seq)) {
                victim = it;
                victim_is_latest = is_latest;
            }
        }

        if (victim != output_meta_by_node_.end()) {
            if (victim->first == latest_broadcast_node_id_) {
                latest_broadcast_node_id_.clear();
                latest_broadcast_output_id_.reset();
            }
            output_meta_by_node_.erase(victim);
        }
    }

    // Evicts the least-relevant unselected/unpinned output within a node bucket at capacity.
    // Under kMaxMetadataOutputsPerNode == 32 with at most 5 protected roles, an unprotected victim always exists.
    void evict_one_output_meta_locked(
        std::vector<OutputMetadataEntry>& vec,
        const std::string& node_id,
        std::optional<int> priority_output_id
    ) {
        auto victim = vec.end();
        for (auto it = vec.begin(); it != vec.end(); ++it) {
            if (is_output_protected_locked(node_id, it->output_id)
                || (priority_output_id.has_value() && it->output_id == *priority_output_id)) {
                continue;
            }
            if (victim == vec.end()
                || it->last_touched_seq < victim->last_touched_seq
                || (it->last_touched_seq == victim->last_touched_seq && it->output_id > victim->output_id)) {
                victim = it;
            }
        }
        if (victim != vec.end()) {
            vec.erase(victim);
        }
    }

    UpsertMetaResult upsert_output_meta_locked(
        const std::string& node_id,
        int output_id,
        PreviewTransportKind transport,
        uint32_t source_width,
        uint32_t source_height,
        uint32_t source_channels,
        const std::string& preview_handle,
        const std::vector<PreviewTierDescriptor>& tiers,
        const std::string& preview_unavailable,
        uint64_t input_signature,
        uint64_t owner_run_rev,
        std::string_view owner_run_token,
        uint16_t owner_backend_port,
        uint64_t batch_touch,
        std::optional<int> priority_output_id
    ) {
        auto it = output_meta_by_node_.find(node_id);
        if (it == output_meta_by_node_.end()) {
            if (output_meta_by_node_.size() >= kMaxMetadataNodes) {
                evict_one_node_meta_locked();
            }
            it = output_meta_by_node_.emplace(node_id, NodeMetadataBucket{}).first;
        }

        NodeMetadataBucket& bucket = it->second;
        const uint64_t touch = (batch_touch != 0u) ? batch_touch : ++meta_touch_clock_;
        bucket.last_touched_seq = touch;
        auto& vec = bucket.outputs;

        auto by_output_id = [](const OutputMetadataEntry& e, int oid) noexcept {
            return e.output_id < oid;
        };
        auto pos = std::lower_bound(vec.begin(), vec.end(), output_id, by_output_id);
        if (pos != vec.end() && pos->output_id == output_id) {
            OutputMetadataEntry& existing = *pos;
            const bool same_dims = existing.source_width == source_width
                && existing.source_height == source_height
                && existing.source_channels == source_channels;
            const bool same_immutable_handle =
                existing.run_revision == owner_run_rev
                && !existing.handle_retired
                && existing.transport == PreviewTransportKind::HandleV1
                && transport == PreviewTransportKind::HandleV1
                && same_dims
                && ((!preview_handle.empty() && existing.preview_handle == preview_handle)
                    || (existing.preview_handle.empty() && preview_handle.empty()
                        && existing.tiers.empty() && tiers.empty()
                        && existing.preview_unavailable == preview_unavailable));

            existing.last_touched_seq = touch;

            if (same_immutable_handle) {
                // Replayed metadata for same run + immutable handle: preserve output_version,
                // in-flight fetch/display identity, resident terminal 410, and resident per-tier 422.
                if (existing.run_token.empty() && !owner_run_token.empty()) {
                    existing.run_token.assign(owner_run_token);
                }
                if (existing.backend_port == 0u && owner_backend_port != 0u) {
                    existing.backend_port = owner_backend_port;
                }
                const bool tiers_changed = (!tiers.empty() && existing.tiers != tiers);
                if (tiers_changed) {
                    existing.tiers = tiers;
                    if (preview_unavailable.empty()) {
                        existing.preview_unavailable.clear();
                    }
                }
                return UpsertMetaResult{!tiers_changed, existing.output_version};
            }

            // Genuinely new handle / new broadcast version: allocate new output_version.
            const uint64_t ver = ++next_output_version_;
            existing.transport = transport;
            existing.source_width = source_width;
            existing.source_height = source_height;
            existing.source_channels = source_channels;
            existing.preview_handle = preview_handle;
            existing.tiers = tiers;
            existing.preview_unavailable = preview_unavailable;
            existing.run_revision = owner_run_rev;
            existing.output_version = ver;
            existing.input_signature = input_signature;
            existing.handle_retired = false;
            if (transport == PreviewTransportKind::HandleV1) {
                existing.run_token.assign(owner_run_token);
                existing.backend_port = owner_backend_port;
            } else {
                existing.run_token.clear();
                existing.backend_port = 0u;
            }
            restore_handle_tombstones_locked(existing);
            return UpsertMetaResult{false, ver};
        }

        if (vec.size() >= kMaxMetadataOutputsPerNode) {
            evict_one_output_meta_locked(vec, node_id, priority_output_id);
            pos = std::lower_bound(vec.begin(), vec.end(), output_id, by_output_id);
        }

        const uint64_t ver = ++next_output_version_;
        OutputMetadataEntry entry;
        entry.node_id = node_id;
        entry.output_id = output_id;
        entry.transport = transport;
        entry.source_width = source_width;
        entry.source_height = source_height;
        entry.source_channels = source_channels;
        entry.preview_handle = preview_handle;
        entry.tiers = tiers;
        entry.preview_unavailable = preview_unavailable;
        entry.run_revision = owner_run_rev;
        entry.output_version = ver;
        entry.first_output_version = ver;
        entry.input_signature = input_signature;
        entry.last_touched_seq = touch;
        if (transport == PreviewTransportKind::HandleV1) {
            entry.run_token.assign(owner_run_token);
            entry.backend_port = owner_backend_port;
        }
        restore_handle_tombstones_locked(entry);
        vec.insert(pos, std::move(entry));
        return UpsertMetaResult{false, ver};
    }

    bool erase_output_meta_locked(const std::string& node_id, int output_id) {
        auto it = output_meta_by_node_.find(node_id);
        if (it == output_meta_by_node_.end()) return false;
        auto& vec = it->second.outputs;
        const bool erased = std::erase_if(vec, [output_id](const OutputMetadataEntry& e) {
            return e.output_id == output_id;
        }) != 0u;
        if (vec.empty()) {
            output_meta_by_node_.erase(it);
        }
        return erased;
    }

    OutputMetadataEntry* find_output_meta_locked(
        const std::string& node_id,
        std::optional<int> output_id
    ) {
        if (node_id.empty()) {
            return nullptr;
        }
        auto it = output_meta_by_node_.find(node_id);
        if (it == output_meta_by_node_.end() || it->second.outputs.empty()) {
            return nullptr;
        }
        if (output_id.has_value()) {
            for (auto& e : it->second.outputs) {
                if (e.output_id == *output_id) {
                    return &e;
                }
            }
            return nullptr;
        }
        return &it->second.outputs.front();
    }

    const OutputMetadataEntry* find_output_meta_locked(
        const std::string& node_id,
        std::optional<int> output_id
    ) const {
        if (node_id.empty()) {
            return nullptr;
        }
        const auto it = output_meta_by_node_.find(node_id);
        if (it == output_meta_by_node_.end() || it->second.outputs.empty()) {
            return nullptr;
        }
        if (output_id.has_value()) {
            for (const auto& e : it->second.outputs) {
                if (e.output_id == *output_id) {
                    return &e;
                }
            }
            return nullptr;
        }
        return &it->second.outputs.front();
    }

    const OutputMetadataEntry* resolve_focused_meta_locked() const {
        if (displayed_meta_.valid) {
            if (const auto* m = find_output_meta_locked(
                    displayed_meta_.producer.node_id,
                    displayed_meta_.producer.output_id)) {
                return m;
            }
        }
        const std::string& focus_node = !target_node_id_.empty()
            ? target_node_id_
            : (!active_node_id_.empty() ? active_node_id_ : latest_broadcast_node_id_);
        if (focus_node.empty()) {
            return nullptr;
        }
        const std::optional<int> focus_out = target_output_id_.has_value()
            ? target_output_id_
            : active_output_id_;
        if (const auto* m = find_output_meta_locked(focus_node, focus_out)) {
            return m;
        }
        if (!target_output_id_.has_value()) {
            return find_output_meta_locked(focus_node, std::nullopt);
        }
        return nullptr;
    }

    void erase_legacy_cached_output_locked(std::string_view node_id, int output_id) {
        const auto found = std::ranges::find_if(legacy_cache_, [&](const LegacyCachedOutput& entry) {
            return entry.node_id == node_id && entry.output_id == output_id;
        });
        if (found != legacy_cache_.end()) {
            cached_bytes_ -= found->bytes;
            legacy_cache_.erase(found);
        }
    }

    void replace_legacy_cached_output_locked(
        const std::string& node_id,
        int output_id,
        uint64_t output_version,
        std::vector<LegacyCachedTier> tiers
    ) {
        erase_legacy_cached_output_locked(node_id, output_id);
        if (tiers.empty()) return;

        size_t add_bytes = 0u;
        for (const auto& tier : tiers) add_bytes += tier.payload_bytes();
        while (!legacy_cache_.empty()
            && (legacy_cache_.size() >= kMaxLegacyCachedOutputs
                || (cached_bytes_ + add_bytes) > kMaxCachedUrlBytes)) {
            auto oldest = std::min_element(
                legacy_cache_.begin(),
                legacy_cache_.end(),
                [](const LegacyCachedOutput& a, const LegacyCachedOutput& b) noexcept {
                    return a.lru_seq < b.lru_seq;
                }
            );
            cached_bytes_ -= oldest->bytes;
            legacy_cache_.erase(oldest);
        }

        legacy_cache_.push_back({node_id, output_id, output_version, ++cache_lru_clock_, add_bytes, std::move(tiers)});
        cached_bytes_ += add_bytes;
    }

    const LegacyCachedOutput* find_legacy_cached_output_locked(std::string_view node_id, int output_id) const noexcept {
        const auto found = std::ranges::find_if(legacy_cache_, [&](const LegacyCachedOutput& entry) {
            return entry.node_id == node_id && entry.output_id == output_id;
        });
        return found == legacy_cache_.end() ? nullptr : &*found;
    }

    bool matches_sized_preview_locked(
        std::string_view node_id,
        bool automatic,
        uint64_t run_revision,
        uint64_t source_ticket
    ) const noexcept {
        if (!sized_preview_) {
            return false;
        }
        const ActiveSizedPreview& exp = *sized_preview_;
        if (exp.document_revision != current_doc_rev_ || node_id.empty() || exp.node_id != node_id) {
            return false;
        }
        if (automatic) {
            if (exp.source_ticket != 0u) {
                return exp.source_ticket == source_ticket;
            }
            // One prequeue arm (run_revision == 0, source_ticket == 0) accepts the node's
            // current expect_automatic_source ticket (already verified by check_source_gate_locked).
            return exp.run_revision == 0u && source_ticket != 0u;
        }
        if (exp.source_ticket != 0u) {
            return false;
        }
        if (exp.run_revision != 0u) {
            return run_revision == exp.run_revision;
        }
        const uint64_t floor = std::max(exp.min_run_revision, exp.latest_gesture_run_rev);
        return run_revision >= floor;
    }

    bool provisional_adds_inventory_locked() const noexcept {
        if (!provisional_broadcast_ || provisional_broadcast_->document_revision != current_doc_rev_) {
            return false;
        }
        for (const auto& po : provisional_broadcast_->outputs) {
            if (po.tiers.empty()) continue;
            const auto* existing = find_output_meta_locked(provisional_broadcast_->node_id, po.output_id);
            if (!existing || existing->tiers.empty() || !existing->preview_unavailable.empty()) {
                return true;
            }
        }
        return false;
    }

    bool dock_matches_provisional_locked(std::string_view node_id, int output_id) const noexcept {
        if (!visible_ || user_hidden_ || node_id.empty()) {
            return false;
        }
        if (!target_node_id_.empty()) {
            return target_node_id_ == node_id
                && (!target_output_id_.has_value() || *target_output_id_ == output_id);
        }
        if (displayed_meta_.valid) {
            return displayed_meta_.producer.node_id == node_id
                && (!target_output_id_.has_value()
                    ? (displayed_meta_.producer.output_id == output_id)
                    : (*target_output_id_ == output_id));
        }
        if (!active_node_id_.empty()) {
            return active_node_id_ == node_id
                && (!active_output_id_.has_value() || *active_output_id_ == output_id);
        }
        return !target_output_id_.has_value() || *target_output_id_ == output_id;
    }

    SeekDecodeSelections select_seek_decodes_locked(
        const ParsedNodeBroadcastView& broadcast, std::optional<int> expected_output, bool terminal
    ) const noexcept {
        SeekDecodeSelections selected{};
        const auto eligible_output = [&](const ParsedImageOutputView& output) {
            return output.transport == PreviewTransportKind::LegacyDataUrl
                && (!expected_output || *expected_output == output.output_id);
        };
        for (const auto& output : broadcast.outputs) {
            if (eligible_output(output) && dock_matches_provisional_locked(broadcast.node_id, output.output_id)) {
                const uint32_t width = desired_tier_width_for_locked(output.source_width, output.source_height);
                if (const auto* tier = select_preview_tier_view(output, width, limits_)) {
                    selected[0] = {&output, tier};
                    break;
                }
            }
        }

        for (const auto& target : visible_inline_targets_) {
            if (!target.live_view || target.node_id != broadcast.node_id) continue;
            const bool secondary = target.compare_anchor != 0u;
            auto& choice = selected[secondary ? 2u : 1u];
            if ((!terminal && secondary) || choice.tier) continue;
            const auto output = std::ranges::find(broadcast.outputs, target.output_id, &ParsedImageOutputView::output_id);
            if (output == broadcast.outputs.end() || !eligible_output(*output)) continue;
            float width_px = target.width_px;
            if (secondary) {
                const auto reference = std::ranges::find(visible_inline_targets_, target.compare_anchor, &VisibleInlineTarget::slot);
                if (reference == visible_inline_targets_.end() || !reference->live_view
                    || reference->node_id != target.node_id || reference->compare_anchor != 0u) continue;
                const auto a = std::ranges::find(broadcast.outputs, reference->output_id, &ParsedImageOutputView::output_id);
                if (width_px > 0.0f && a != broadcast.outputs.end()) {
                    width_px = inline_comparison_width_px(width_px, a->source_width, a->source_height,
                        output->source_width, output->source_height);
                }
            }
            const uint32_t width = width_px > 0.0f
                ? static_cast<uint32_t>(std::clamp(std::ceil(width_px), 1.0f, 65536.0f)) : 0u;
            if (const auto* tier = select_preview_tier_view(*output, width, limits_, target.pixel_budget)) {
                choice = {&*output, tier};
            }
        }
        return selected;
    }

    static std::vector<OneShotSeekDecode> prepare_seek_decodes(
        std::string_view node_id, uint64_t run_revision, bool terminal,
        const SeekDecodeSelections& selections, const std::vector<PreparedOutput>& prepared
    ) {
        const auto cached_tier = [&](const SeekDecodeSelection& selected) -> const LegacyCachedTier* {
            const auto out = std::ranges::find(prepared, selected.output->output_id, &PreparedOutput::output_id);
            if (out == prepared.end()) return nullptr;
            const PreviewTierDescriptor wanted{selected.tier->width, selected.tier->height, selected.tier->format};
            const auto tier = std::ranges::find(out->legacy_tiers, wanted, &LegacyCachedTier::descriptor);
            return tier == out->legacy_tiers.end() ? nullptr : &*tier;
        };
        if (std::ranges::none_of(selections, [&](const SeekDecodeSelection& selected) {
                return selected.tier && !cached_tier(selected);
            })) return {};

        std::vector<OneShotSeekDecode> decodes;
        decodes.reserve(selections.size());
        for (size_t view = 0; view < selections.size(); ++view) {
            const auto& selected = selections[view];
            if (!selected.tier) continue;
            const auto& output = *selected.output;
            const PreviewTierDescriptor descriptor{selected.tier->width, selected.tier->height, selected.tier->format};
            auto same = std::ranges::find_if(decodes, [&](const OneShotSeekDecode& item) {
                return item.output_id == output.output_id && item.tier.descriptor == descriptor;
            });
            if (same == decodes.end()) {
                const auto* cached = cached_tier(selected);
                auto url = cached ? cached->data_url : std::make_shared<const std::string>(selected.tier->data_url);
                decodes.push_back(OneShotSeekDecode{
                    std::string(node_id), output.output_id, 0u, run_revision, output.source_width,
                    output.source_height, output.source_channels, terminal, {}, {descriptor, std::move(url)}, false,
                });
                same = std::prev(decodes.end());
            }
            if (view == 0u) same->views.dock = true;
            else if (view == 1u) same->views.primary = true;
            else same->views.secondary = true;
        }
        return decodes;
    }

    void install_seek_decodes_locked(
        std::string_view node_id, uint64_t version, std::vector<OneShotSeekDecode> decodes
    ) {
        SeekDecodeViews replacing{};
        for (const auto& incoming : decodes) {
            replacing.dock |= incoming.views.dock;
            replacing.primary |= incoming.views.primary;
            replacing.secondary |= incoming.views.secondary;
        }
        supersede_queued_seek_decodes_locked(node_id, replacing);
        const bool finish_exact_interim = provisional_broadcast_ && provisional_broadcast_->retained_for_terminal
            && provisional_job_ && provisional_job_->source_version == provisional_broadcast_->version;
        if (!finish_exact_interim && provisional_job_ && provisional_job_->one_shot_views.any()
            && provisional_job_->source_version != version) {
            auto& views = provisional_job_->one_shot_views;
            views.dock &= !replacing.dock;
            views.primary &= !replacing.primary;
            views.secondary &= !replacing.secondary;
            if (!views.any()) {
                provisional_worker_.clear_pending_and_ready();
                provisional_job_.reset();
            }
        }
        for (auto& incoming : decodes) {
            incoming.version = version;
            queued_seek_decodes_.push_back(std::move(incoming));
        }
    }

    void supersede_queued_seek_decodes_locked(std::string_view node_id, SeekDecodeViews replacing) {
        std::erase_if(queued_seek_decodes_, [&](const OneShotSeekDecode& old) {
            return old.node_id == node_id || old.run_revision != current_run_rev_;
        });
        for (auto& old : queued_seek_decodes_) {
            old.views.dock &= !replacing.dock;
            old.views.primary &= !replacing.primary;
            old.views.secondary &= !replacing.secondary;
        }
        std::erase_if(queued_seek_decodes_, [](const OneShotSeekDecode& old) { return !old.views.any(); });
    }

    SeekDecodeViews shown_seek_views_locked(
        std::string_view node_id, int output_id, const PreviewTierDescriptor& tier, SeekDecodeViews views
    ) const noexcept {
        views.dock &= dock_matches_provisional_locked(node_id, output_id);
        if (views.inline_view()) {
            const uint64_t pixels = static_cast<uint64_t>(tier.width) * tier.height;
            const auto has_view = [&](bool secondary) {
                return std::ranges::any_of(visible_inline_targets_, [&](const VisibleInlineTarget& target) {
                    return target.live_view && (target.compare_anchor != 0u) == secondary
                        && target.node_id == node_id && target.output_id == output_id
                        && pixels <= target.pixel_budget;
                });
            };
            views.primary = views.primary && has_view(false);
            views.secondary = views.secondary && has_view(true);
        }
        return views;
    }

    void prune_unshown_seek_decodes_locked() {
        for (auto& item : queued_seek_decodes_) {
            item.views = shown_seek_views_locked(item.node_id, item.output_id, item.tier.descriptor, item.views);
        }
        std::erase_if(queued_seek_decodes_, [](const OneShotSeekDecode& item) { return !item.views.any(); });
        if (provisional_job_ && provisional_job_->one_shot_views.any()) {
            const auto& job = *provisional_job_;
            if (!shown_seek_views_locked(job.node_id, job.output_id, job.tier, job.one_shot_views).any()) {
                provisional_worker_.clear_pending_and_ready();
                provisional_job_.reset();
            }
        }
    }

    const ProvisionalOutput* find_provisional_output_for_dock_locked() const noexcept {
        if (!provisional_broadcast_ || provisional_broadcast_->document_revision != current_doc_rev_
            || !visible_ || user_hidden_) {
            return nullptr;
        }
        for (const auto& po : provisional_broadcast_->outputs) {
            if (!po.tiers.empty() && dock_matches_provisional_locked(provisional_broadcast_->node_id, po.output_id)) {
                return &po;
            }
        }
        return nullptr;
    }

    const ProvisionalOutput* find_provisional_output_for_inline_locked(VisibleInlineTarget* out_target) const noexcept {
        if (!provisional_broadcast_ || provisional_broadcast_->document_revision != current_doc_rev_) {
            return nullptr;
        }
        for (const auto& vt : visible_inline_targets_) {
            if (vt.node_id != provisional_broadcast_->node_id) continue;
            for (const auto& po : provisional_broadcast_->outputs) {
                if (!po.tiers.empty() && po.output_id == vt.output_id) {
                    if (out_target != nullptr) *out_target = vt;
                    return &po;
                }
            }
        }
        return nullptr;
    }

    const PreviewTierDescriptor* select_tier_from_cached_list_locked(
        const std::vector<LegacyCachedTier>& tiers,
        uint32_t target_width_px,
        uint64_t pixel_budget = UINT64_MAX
    ) const noexcept {
        auto better_largest = [](const PreviewTierDescriptor* cand, const PreviewTierDescriptor* cur) noexcept {
            if (!cur) return true;
            if (cand->width != cur->width) return cand->width > cur->width;
            if (cand->height != cur->height) return cand->height > cur->height;
            return cand->format == PreviewImageFormat::Png && cur->format != PreviewImageFormat::Png;
        };
        auto better_smallest_ge = [](const PreviewTierDescriptor* cand, const PreviewTierDescriptor* cur) noexcept {
            if (!cur) return true;
            if (cand->width != cur->width) return cand->width < cur->width;
            if (cand->height != cur->height) return cand->height < cur->height;
            return cand->format == PreviewImageFormat::Png && cur->format != PreviewImageFormat::Png;
        };

        const PreviewTierDescriptor* largest = nullptr;
        const PreviewTierDescriptor* smallest_ge = nullptr;
        for (const auto& entry : tiers) {
            const auto& t = entry.descriptor;
            if (!entry.data_url || entry.data_url->empty()
                || static_cast<uint64_t>(t.width) * t.height > pixel_budget
                || !is_tier_dimensions_within_limits(t.width, t.height, limits_)) {
                continue;
            }
            if (better_largest(&t, largest)) largest = &t;
            if (target_width_px > 0u && t.width >= target_width_px && better_smallest_ge(&t, smallest_ge)) {
                smallest_ge = &t;
            }
        }
        if (target_width_px == 0u) return largest;
        return smallest_ge ? smallest_ge : largest;
    }

    const PreviewTierDescriptor* select_provisional_tier_locked(
        const ProvisionalOutput& po,
        float requested_width_px,
        uint64_t pixel_budget
    ) const noexcept {
        const uint32_t minimum = requested_width_px > 0.0f
            ? static_cast<uint32_t>(std::clamp(std::ceil(requested_width_px), 1.0f, 65536.0f))
            : 0u;
        return select_tier_from_cached_list_locked(po.tiers, minimum, pixel_budget);
    }

    bool staged_terminal_matches_dock_locked(
        const StagedTerminalNode& staged,
        const PreparedOutput** out_chosen
    ) const noexcept {
        if (!visible_ || user_hidden_) return false;
        for (const auto& po : staged.outputs) {
            if (po.legacy_tier_too_large || po.legacy_tiers.empty()) continue;
            if (dock_matches_provisional_locked(staged.node_id, po.output_id)) {
                if (out_chosen != nullptr) *out_chosen = &po;
                return true;
            }
        }
        return false;
    }

    bool staged_terminal_matches_inline_locked(
        const StagedTerminalNode& staged,
        const PreparedOutput** out_chosen,
        VisibleInlineTarget* out_target
    ) const noexcept {
        for (const auto& vt : visible_inline_targets_) {
            if (vt.node_id != staged.node_id) continue;
            for (const auto& po : staged.outputs) {
                if (po.legacy_tier_too_large || po.legacy_tiers.empty()) continue;
                if (po.output_id == vt.output_id) {
                    if (out_chosen != nullptr) *out_chosen = &po;
                    if (out_target != nullptr) *out_target = vt;
                    return true;
                }
            }
        }
        return false;
    }

    void cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind kind) {
        if (provisional_job_ && provisional_job_->kind == kind) {
            provisional_worker_.clear_pending_and_ready();
            provisional_job_.reset();
        }
    }

    void clear_provisional_dock_overlay_locked(bool emit_gpu_clear) {
        provisional_dock_dirty_ = false;
        pending_provisional_dock_upload_.reset();
        provisional_dock_clear_on_committed_ver_ = 0u;
        if (provisional_dock_meta_.valid) {
            provisional_dock_meta_ = PreviewTextureMetadata{};
            if (emit_gpu_clear) pending_provisional_dock_gpu_clear_ = true;
        }
        cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind::InterimDock);
    }

    void clear_provisional_inline_metadata_locked() {
        // The displayed texture may be the only entry for this output in the card inventory.
        const auto& shown = provisional_inline_meta_.producer;
        const auto* meta = find_output_meta_locked(shown.node_id, shown.output_id);
        if (!meta || meta->tiers.empty() || !meta->preview_unavailable.empty()) {
            image_inventory_revision_.fetch_add(1u, std::memory_order_release);
        }
        provisional_inline_meta_ = {};
        provisional_inline_clear_on_committed_ver_ = 0u;
    }

    void discard_pending_interim_locked() {
        std::erase_if(queued_seek_decodes_, [](const OneShotSeekDecode& item) { return !item.terminal; });
        const bool had_inv = provisional_adds_inventory_locked();
        provisional_broadcast_.reset();
        provisional_dock_dirty_ = false;
        provisional_inline_dirty_ = false;
        provisional_dock_failed_version_ = 0u;
        provisional_inline_failed_version_ = 0u;
        pending_provisional_dock_upload_.reset();
        pending_provisional_inline_upload_.reset();
        cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind::InterimDock);
        cancel_provisional_job_if_kind_locked(ProvisionalWorkerJob::Kind::InterimInline);
        if (had_inv) {
            image_inventory_revision_.fetch_add(1u, std::memory_order_release);
        }
    }

    void discard_all_provisional_state_locked(bool emit_gpu_clear) {
        queued_seek_decodes_.clear();
        admitted_seek_inline_ = {};
        const bool had_inv = provisional_adds_inventory_locked();
        provisional_broadcast_.reset();
        staged_terminals_.clear();
        provisional_job_.reset();
        provisional_worker_.clear_pending_and_ready();
        provisional_dock_dirty_ = false;
        provisional_inline_dirty_ = false;
        provisional_dock_failed_version_ = 0u;
        provisional_inline_failed_version_ = 0u;
        provisional_dock_clear_on_committed_ver_ = 0u;
        provisional_inline_clear_on_committed_ver_ = 0u;
        pending_provisional_dock_upload_.reset();
        pending_provisional_inline_upload_.reset();
        pending_committed_dock_upload_.reset();
        pending_committed_inline_upload_.reset();
        if (provisional_dock_meta_.valid) {
            provisional_dock_meta_ = PreviewTextureMetadata{};
            if (emit_gpu_clear) pending_provisional_dock_gpu_clear_ = true;
        }
        if (provisional_inline_meta_.valid) {
            clear_provisional_inline_metadata_locked();
            if (emit_gpu_clear) pending_provisional_inline_gpu_clear_ = true;
        }
        if (had_inv) {
            image_inventory_revision_.fetch_add(1u, std::memory_order_release);
        }
    }

    bool discard_provisional_for_node_locked(const std::string& node_id, bool emit_gpu_clear) {
        std::erase_if(queued_seek_decodes_, [&](const OneShotSeekDecode& item) { return item.node_id == node_id; });
        bool any = false;
        const bool had_inv = provisional_adds_inventory_locked();
        if (provisional_broadcast_ && provisional_broadcast_->node_id == node_id) {
            provisional_broadcast_.reset();
            provisional_dock_dirty_ = false;
            provisional_inline_dirty_ = false;
            provisional_dock_failed_version_ = 0u;
            provisional_inline_failed_version_ = 0u;
            any = true;
        }
        uint64_t failed_run_rev = 0u;
        if (const auto st_it = staged_terminals_.find(node_id); st_it != staged_terminals_.end()) {
            failed_run_rev = st_it->second.run_revision;
            staged_terminals_.erase(st_it);
            any = true;
        }
        if (failed_run_rev != 0u) {
            const size_t erased_siblings = std::erase_if(staged_terminals_, [&](const auto& pair) {
                return pair.second.run_revision == failed_run_rev;
            });
            any = any || (erased_siblings > 0u);
        }
        if (provisional_job_
            && (provisional_job_->node_id == node_id
                || (failed_run_rev != 0u && provisional_job_->owner_run_revision == failed_run_rev))) {
            provisional_worker_.clear_pending_and_ready();
            provisional_job_.reset();
            any = true;
        }
        if (pending_provisional_dock_upload_ && pending_provisional_dock_upload_->image.producer.node_id == node_id) {
            pending_provisional_dock_upload_.reset();
            any = true;
        }
        if (pending_provisional_inline_upload_ && pending_provisional_inline_upload_->image.producer.node_id == node_id) {
            pending_provisional_inline_upload_.reset();
            any = true;
        }
        if (pending_committed_dock_upload_ && pending_committed_dock_upload_->image.producer.node_id == node_id) {
            pending_committed_dock_upload_.reset();
            any = true;
        }
        if (pending_committed_inline_upload_ && pending_committed_inline_upload_->image.producer.node_id == node_id) {
            pending_committed_inline_upload_.reset();
            any = true;
        }
        if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id) {
            provisional_dock_meta_ = PreviewTextureMetadata{};
            provisional_dock_clear_on_committed_ver_ = 0u;
            if (emit_gpu_clear) pending_provisional_dock_gpu_clear_ = true;
            any = true;
        }
        if (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id) {
            clear_provisional_inline_metadata_locked();
            if (emit_gpu_clear) pending_provisional_inline_gpu_clear_ = true;
            any = true;
        }
        if (had_inv && !provisional_adds_inventory_locked()) {
            image_inventory_revision_.fetch_add(1u, std::memory_order_release);
        }
        return any;
    }

    bool refresh_provisional_dock_tier_locked() {
        if (!visible_ || user_hidden_) {
            return false;
        }
        const ProvisionalOutput* po = find_provisional_output_for_dock_locked();
        if (po == nullptr || !provisional_broadcast_.has_value()) {
            return provisional_dock_meta_.valid;
        }
        if (provisional_broadcast_->version == provisional_dock_failed_version_) {
            return provisional_dock_meta_.valid;
        }
        const uint32_t target_w = desired_tier_width_for_locked(po->source_width, po->source_height);
        const PreviewTierDescriptor* wanted = select_tier_from_cached_list_locked(po->tiers, target_w);
        if (wanted == nullptr) {
            return provisional_dock_meta_.valid;
        }
        const PreviewTierDescriptor shown{
            provisional_dock_meta_.texture_width, provisional_dock_meta_.texture_height, provisional_dock_meta_.format};
        const bool already_shown = provisional_dock_meta_.valid
            && provisional_dock_meta_.producer.node_id == provisional_broadcast_->node_id
            && provisional_dock_meta_.producer.output_id == po->output_id
            && provisional_dock_meta_.producer.output_version == provisional_broadcast_->version
            && (shown == *wanted || (po->has_one_shot_tiers && shown.width >= wanted->width && shown.height >= wanted->height));
        const bool already_in_flight = provisional_job_.has_value()
            && provisional_job_->kind == ProvisionalWorkerJob::Kind::InterimDock
            && provisional_job_->node_id == provisional_broadcast_->node_id
            && provisional_job_->output_id == po->output_id
            && provisional_job_->source_version == provisional_broadcast_->version
            && provisional_job_->tier == *wanted;
        if (!already_shown && !already_in_flight) {
            provisional_dock_dirty_ = true;
            maybe_submit_provisional_decode_locked();
        }
        return true;
    }

    bool submit_provisional_job_locked(
        ProvisionalWorkerJob::Kind kind,
        const std::string& node_id,
        int output_id,
        uint64_t source_version,
        uint64_t owner_run_revision,
        uint32_t source_width,
        uint32_t source_height,
        uint32_t source_channels,
        const LegacyCachedTier& chosen_tier,
        SeekDecodeViews one_shot_views = {false, false, false},
        bool follows_terminal_admission = false
    ) {
        if (!chosen_tier.data_url || chosen_tier.data_url->empty()) {
            return false;
        }
        const uint64_t seq = ++provisional_job_seq_;
        PreviewContext ctx{};
        ctx.document_revision = current_doc_rev_;
        ctx.run_revision = seq;
        ctx.target_node_id = node_id;
        ctx.target_output_id = output_id;
        provisional_worker_.set_context(ctx);

        PreviewDecodeRequest req{};
        req.transport = PreviewTransportKind::LegacyDataUrl;
        req.producer.node_id = node_id;
        req.producer.output_id = output_id;
        req.producer.document_revision = current_doc_rev_;
        req.producer.run_revision = seq;
        req.producer.output_version = source_version;
        req.source_width = source_width;
        req.source_height = source_height;
        req.source_channels = source_channels;
        req.tier_width = chosen_tier.descriptor.width;
        req.tier_height = chosen_tier.descriptor.height;
        req.format = chosen_tier.descriptor.format;
        req.data_url = chosen_tier.data_url;

        if (provisional_worker_.submit_request(std::move(req)) != PreviewSubmitStatus::Queued) {
            return false;
        }
        provisional_job_ = ProvisionalWorkerJob{
            kind,
            seq,
            node_id,
            output_id,
            source_version,
            owner_run_revision,
            chosen_tier.descriptor,
            one_shot_views,
            follows_terminal_admission,
        };
        return true;
    }

    bool submit_queued_seek_decode_locked() {
        if (provisional_job_ && provisional_job_->one_shot_views.any()) {
            const auto& job = *provisional_job_;
            const auto terminal = staged_terminals_.find(job.node_id);
            const auto* committed = find_output_meta_locked(job.node_id, job.output_id);
            const bool current = job.follows_terminal_admission
                ? committed && committed->output_version == job.source_version && job.owner_run_revision == current_run_rev_
                : ((terminal != staged_terminals_.end() && terminal->second.staged_version == job.source_version)
                    || (staged_terminals_.empty() && provisional_broadcast_
                        && provisional_broadcast_->version == job.source_version))
                    && job.owner_run_revision == current_run_rev_;
            if (current) return true;
            provisional_worker_.clear_pending_and_ready();
            provisional_job_.reset();
        }

        while (!queued_seek_decodes_.empty()) {
            auto next = std::ranges::find(queued_seek_decodes_, true, &OneShotSeekDecode::terminal);
            if (next == queued_seek_decodes_.end()) {
                if (!staged_terminals_.empty()) return false;
                next = queued_seek_decodes_.begin();
            }
            // There is one existing committed inline upload mailbox. Let its owner take
            // the previous side before a later side can publish into it.
            if (next->follows_terminal_admission && next->views.inline_view() && pending_committed_inline_upload_) {
                return true;
            }
            auto candidate = std::move(*next);
            queued_seek_decodes_.erase(next);
            const auto views = shown_seek_views_locked(candidate.node_id, candidate.output_id,
                candidate.tier.descriptor, candidate.views);
            const auto terminal = staged_terminals_.find(candidate.node_id);
            const auto* committed = find_output_meta_locked(candidate.node_id, candidate.output_id);
            const bool current = candidate.run_revision == current_run_rev_ && (candidate.follows_terminal_admission
                ? committed && committed->run_revision == candidate.run_revision
                    && committed->output_version == candidate.version
                : candidate.terminal
                    ? terminal != staged_terminals_.end() && terminal->second.staged_version == candidate.version
                    : provisional_broadcast_ && provisional_broadcast_->version == candidate.version);
            if (current && views.any()) {
                using Kind = ProvisionalWorkerJob::Kind;
                const auto kind = candidate.terminal
                    ? (views.dock ? Kind::TerminalDock : Kind::TerminalInline)
                    : (views.dock ? Kind::InterimDock : Kind::InterimInline);
                if (submit_provisional_job_locked(kind, candidate.node_id, candidate.output_id, candidate.version,
                        candidate.run_revision, candidate.source_width, candidate.source_height,
                        candidate.source_channels, candidate.tier, views, candidate.follows_terminal_admission)) {
                    return true;
                }
                provisional_job_.reset();
            }
            if (current && candidate.terminal && !candidate.follows_terminal_admission
                && !staged_terminal_matches_dock_locked(terminal->second, nullptr)
                && !staged_terminal_matches_inline_locked(terminal->second, nullptr, nullptr)) {
                discard_provisional_for_node_locked(candidate.node_id, /*emit_gpu_clear=*/true);
                bump_ui_revision_locked();
            }
        }
        return false;
    }

    void bind_followup_seek_decodes_locked(const ProvisionalWorkerJob& admitted) {
        for (auto& next : queued_seek_decodes_) {
            if (!next.terminal || next.version != admitted.source_version || next.node_id != admitted.node_id) continue;
            if (const auto* meta = find_output_meta_locked(next.node_id, next.output_id);
                meta && meta->run_revision == admitted.owner_run_revision) {
                next.version = meta->output_version;
                next.follows_terminal_admission = true;
            }
        }
    }

    void remember_admitted_seek_inline_locked(SeekDecodeViews views, const PreviewProducerIdentity& producer) {
        if (views.primary) admitted_seek_inline_[0] = producer;
        if (views.secondary) admitted_seek_inline_[1] = producer;
    }

    const PreviewTierDescriptor* pending_seek_inline_tier_locked(const OutputMetadataEntry& meta) const noexcept {
        if (provisional_job_ && provisional_job_->follows_terminal_admission && provisional_job_->one_shot_views.inline_view()
            && provisional_job_->node_id == meta.node_id && provisional_job_->output_id == meta.output_id
            && provisional_job_->source_version == meta.output_version) {
            return &provisional_job_->tier;
        }
        const auto found = std::ranges::find_if(queued_seek_decodes_, [&](const OneShotSeekDecode& next) {
            return next.follows_terminal_admission && next.views.inline_view()
                && next.node_id == meta.node_id && next.output_id == meta.output_id
                && next.version == meta.output_version;
        });
        return found == queued_seek_decodes_.end() ? nullptr : &found->tier.descriptor;
    }

    void maybe_submit_provisional_decode_locked() {
        if (shutting_down_) return;

        // Let an exact interim already in this mailbox publish one success or error.
        // Draining it schedules the terminal decode even before any overlay is uploaded.
        if (provisional_broadcast_ && provisional_broadcast_->retained_for_terminal
            && provisional_job_ && provisional_job_->source_version == provisional_broadcast_->version) {
            return;
        }
        if (submit_queued_seek_decode_locked()) return;

        // Priority 1: Staged full TerminalSeek candidates preempt other interim work.
        if (!staged_terminals_.empty()) {
            const bool running_terminal = provisional_job_.has_value()
                && (provisional_job_->kind == ProvisionalWorkerJob::Kind::TerminalDock
                    || provisional_job_->kind == ProvisionalWorkerJob::Kind::TerminalInline);
            if (running_terminal) {
                const auto it = staged_terminals_.find(provisional_job_->node_id);
                if (it != staged_terminals_.end() && it->second.staged_version == provisional_job_->source_version) {
                    return; // Latest terminal decode is already in flight.
                }
            }

            // Pick a staged node matching an active shown view (prioritize node with provisional overlay).
            const StagedTerminalNode* chosen_node = nullptr;
            const PreparedOutput* chosen_out = nullptr;
            VisibleInlineTarget chosen_inline{};
            bool for_dock = false;
            auto consider_node = [&](const StagedTerminalNode& candidate) {
                const PreparedOutput* dock_out = nullptr;
                if (staged_terminal_matches_dock_locked(candidate, &dock_out)) {
                    chosen_node = &candidate;
                    chosen_out = dock_out;
                    for_dock = true;
                    return true;
                }
                const PreparedOutput* inline_out = nullptr;
                VisibleInlineTarget vt{};
                if (staged_terminal_matches_inline_locked(candidate, &inline_out, &vt)) {
                    chosen_node = &candidate;
                    chosen_out = inline_out;
                    chosen_inline = vt;
                    for_dock = false;
                    return true;
                }
                return false;
            };

            if (provisional_broadcast_) {
                if (const auto it = staged_terminals_.find(provisional_broadcast_->node_id);
                    it != staged_terminals_.end()) {
                    consider_node(it->second);
                }
            }
            if (chosen_node == nullptr) {
                for (const auto& entry : staged_terminals_) {
                    if (consider_node(entry.second)) break;
                }
            }
            if (chosen_node != nullptr && chosen_out != nullptr) {
                const uint32_t target_w = for_dock
                    ? desired_tier_width_for_locked(chosen_out->source_width, chosen_out->source_height)
                    : (chosen_inline.width_px > 0.0f
                        ? static_cast<uint32_t>(std::clamp(std::ceil(chosen_inline.width_px), 1.0f, 65536.0f))
                        : 0u);
                const uint64_t budget = for_dock ? UINT64_MAX : chosen_inline.pixel_budget;
                const PreviewTierDescriptor* wanted = select_tier_from_cached_list_locked(
                    chosen_out->legacy_tiers, target_w, budget);
                const LegacyCachedTier* cached_tier = nullptr;
                if (wanted != nullptr) {
                    const auto tit = std::ranges::find(
                        chosen_out->legacy_tiers, *wanted, &LegacyCachedTier::descriptor);
                    if (tit != chosen_out->legacy_tiers.end()) cached_tier = &*tit;
                }
                if (cached_tier != nullptr) {
                    if (submit_provisional_job_locked(
                            for_dock ? ProvisionalWorkerJob::Kind::TerminalDock : ProvisionalWorkerJob::Kind::TerminalInline,
                            chosen_node->node_id,
                            chosen_out->output_id,
                            chosen_node->staged_version,
                            chosen_node->run_revision,
                            chosen_out->source_width,
                            chosen_out->source_height,
                            chosen_out->source_channels,
                            *cached_tier)) {
                        return;
                    }
                    // Worker rejected or stopped: abort staging and restore prior committed state.
                    const std::string failed_node = chosen_node->node_id;
                    discard_provisional_for_node_locked(failed_node, /*emit_gpu_clear=*/true);
                    bump_ui_revision_locked();
                    return;
                }
                if (!for_dock) {
                    // Inline pixel budget could not fit any tier right now, though the terminal
                    // broadcast is valid: commit its self-contained tiers cleanly without stranding.
                    const std::string committed_node = chosen_node->node_id;
                    auto st_it = staged_terminals_.find(committed_node);
                    if (st_it != staged_terminals_.end()) {
                        StagedTerminalNode staged = std::move(st_it->second);
                        staged_terminals_.erase(st_it);
                        commit_terminal_node_metadata_locked(std::move(staged), std::nullopt, nullptr, false);
                        discard_provisional_for_node_locked(committed_node, /*emit_gpu_clear=*/true);
                        bump_ui_revision_locked();
                    }
                } else {
                    const std::string failed_node = chosen_node->node_id;
                    discard_provisional_for_node_locked(failed_node, /*emit_gpu_clear=*/true);
                    bump_ui_revision_locked();
                }
                return;
            }
        }

        // Priority 2: Latest interim seek broadcast (latest-only coalescing; bounded by actual shown views).
        if (!provisional_broadcast_ || provisional_broadcast_->document_revision != current_doc_rev_) {
            return;
        }
        if (provisional_dock_dirty_) {
            if (const ProvisionalOutput* po = find_provisional_output_for_dock_locked()) {
                const uint32_t target_w = desired_tier_width_for_locked(po->source_width, po->source_height);
                const PreviewTierDescriptor* wanted = select_tier_from_cached_list_locked(po->tiers, target_w);
                if (wanted != nullptr) {
                    const bool same_in_flight = provisional_job_.has_value()
                        && provisional_job_->kind == ProvisionalWorkerJob::Kind::InterimDock
                        && provisional_job_->node_id == provisional_broadcast_->node_id
                        && provisional_job_->output_id == po->output_id
                        && provisional_job_->source_version == provisional_broadcast_->version
                        && provisional_job_->tier == *wanted;
                    if (same_in_flight) return;
                    const auto tit = std::ranges::find(po->tiers, *wanted, &LegacyCachedTier::descriptor);
                    if (tit != po->tiers.end()) {
                        submit_provisional_job_locked(
                            ProvisionalWorkerJob::Kind::InterimDock,
                            provisional_broadcast_->node_id,
                            po->output_id,
                            provisional_broadcast_->version,
                            provisional_broadcast_->run_revision,
                            po->source_width,
                            po->source_height,
                            po->source_channels,
                            *tit
                        );
                        return;
                    }
                }
            }
            provisional_dock_dirty_ = false;
        }
        if (provisional_inline_dirty_) {
            VisibleInlineTarget vt{};
            if (const ProvisionalOutput* po = find_provisional_output_for_inline_locked(&vt)) {
                const PreviewTierDescriptor* wanted = select_provisional_tier_locked(*po, vt.width_px, vt.pixel_budget);
                if (wanted != nullptr) {
                    const bool same_in_flight = provisional_job_.has_value()
                        && provisional_job_->kind == ProvisionalWorkerJob::Kind::InterimInline
                        && provisional_job_->node_id == provisional_broadcast_->node_id
                        && provisional_job_->output_id == po->output_id
                        && provisional_job_->source_version == provisional_broadcast_->version
                        && provisional_job_->tier == *wanted;
                    if (same_in_flight) return;
                    const auto tit = std::ranges::find(po->tiers, *wanted, &LegacyCachedTier::descriptor);
                    if (tit != po->tiers.end()) {
                        submit_provisional_job_locked(
                            ProvisionalWorkerJob::Kind::InterimInline,
                            provisional_broadcast_->node_id,
                            po->output_id,
                            provisional_broadcast_->version,
                            provisional_broadcast_->run_revision,
                            po->source_width,
                            po->source_height,
                            po->source_channels,
                            *tit
                        );
                        return;
                    }
                }
            }
            provisional_inline_dirty_ = false;
        }
    }

    void commit_terminal_node_metadata_locked(
        StagedTerminalNode staged,
        std::optional<int> admitted_output_id,
        DecodedPreviewImage* admitted_img,
        bool admitted_from_dock,
        SeekDecodeViews one_shot_views = {false, false, false}
    ) {
        const std::string& node_id_str = staged.node_id;
        const bool automatic = staged.source_ticket != 0u;

        if (sized_preview_ && sized_preview_->node_id == node_id_str) {
            const bool supersedes_sized =
                (!automatic && (sized_preview_->source_ticket != 0u
                    || staged.run_revision >= sized_preview_->min_run_revision))
                || (automatic && ((sized_preview_->source_ticket != 0u
                        && staged.source_ticket >= sized_preview_->source_ticket)
                    || (sized_preview_->source_ticket == 0u
                        && sized_preview_->run_revision == 0u)));
            if (supersedes_sized) {
                sized_preview_.reset();
            }
        }

        if (!staged.cleared_output_ids.empty()) {
            for (int cid : staged.cleared_output_ids) {
                erase_legacy_cached_output_locked(node_id_str, cid);
                erase_output_meta_locked(node_id_str, cid);
                if (displayed_meta_.valid
                    && displayed_meta_.producer.node_id == node_id_str
                    && displayed_meta_.producer.output_id == cid) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = true;
                }
            }
        }

        uint64_t admitted_committed_ver = 0u;
        if (!staged.outputs.empty()) {
            const uint64_t batch_touch = ++meta_touch_clock_;
            const std::optional<int> priority_out = admitted_output_id.has_value()
                ? admitted_output_id
                : std::optional<int>(staged.outputs.front().output_id);
            std::optional<int> first_usable_output;
            for (auto& po : staged.outputs) {
                const UpsertMetaResult up = upsert_output_meta_locked(
                    node_id_str,
                    po.output_id,
                    PreviewTransportKind::LegacyDataUrl,
                    po.source_width,
                    po.source_height,
                    po.source_channels,
                    {},
                    po.tiers,
                    po.preview_unavailable,
                    staged.input_signature,
                    staged.run_revision,
                    {},
                    0u,
                    batch_touch,
                    priority_out
                );
                if (!first_usable_output.has_value() && !po.legacy_tier_too_large && !po.legacy_tiers.empty()) {
                    first_usable_output = po.output_id;
                }
                if (admitted_output_id.has_value() && po.output_id == *admitted_output_id) {
                    admitted_committed_ver = up.output_version;
                }
                replace_legacy_cached_output_locked(
                    node_id_str, po.output_id, up.output_version, std::move(po.legacy_tiers));
            }
            if (!automatic || latest_broadcast_node_id_.empty() || latest_broadcast_node_id_ == node_id_str) {
                latest_broadcast_node_id_ = node_id_str;
                latest_broadcast_output_id_ = admitted_output_id.value_or(
                    first_usable_output.value_or(staged.outputs.front().output_id));
            }
        }

        if (provisional_broadcast_ && provisional_broadcast_->node_id == node_id_str) {
            provisional_broadcast_.reset();
            provisional_dock_dirty_ = false;
            provisional_inline_dirty_ = false;
        }
        image_inventory_revision_.fetch_add(1u, std::memory_order_release);

        if (!admitted_output_id.has_value() || admitted_img == nullptr || admitted_committed_ver == 0u) {
            return;
        }

        admitted_img->producer.document_revision = current_doc_rev_;
        admitted_img->producer.run_revision = staged.run_revision;
        admitted_img->producer.selection_revision = selection_rev_;
        admitted_img->producer.output_version = admitted_committed_ver;
        admitted_img->producer.preview_handle.clear();

        const OutputMetadataEntry* committed_meta = find_output_meta_locked(node_id_str, *admitted_output_id);
        const bool dock_watches = dock_matches_provisional_locked(node_id_str, *admitted_output_id);
        const VisibleInlineTarget* inline_target = nullptr;
        for (const auto& vt : visible_inline_targets_) {
            if (vt.node_id == node_id_str && vt.output_id == *admitted_output_id) {
                inline_target = &vt;
                break;
            }
        }

        const PreviewTierDescriptor admitted_desc{
            admitted_img->decoded_width, admitted_img->decoded_height, admitted_img->format};
        bool dock_tier_matches = dock_watches && admitted_from_dock;
        if (dock_watches && !admitted_from_dock && committed_meta != nullptr) {
            const uint32_t dock_w = desired_tier_width_for_locked(
                committed_meta->source_width, committed_meta->source_height);
            const PreviewTierDescriptor* dock_wanted =
                select_eligible_tier_for_entry_locked(*committed_meta, dock_w);
            dock_tier_matches = dock_wanted != nullptr && *dock_wanted == admitted_desc;
        }
        bool inline_tier_matches = (inline_target != nullptr) && !admitted_from_dock;
        if (inline_target != nullptr && admitted_from_dock && committed_meta != nullptr) {
            const uint32_t inline_w = inline_target->width_px > 0.0f
                ? static_cast<uint32_t>(std::clamp(std::ceil(inline_target->width_px), 1.0f, 65536.0f))
                : 0u;
            const PreviewTierDescriptor* inline_wanted = select_eligible_tier_for_entry_locked(
                *committed_meta, inline_w, inline_target->pixel_budget);
            inline_tier_matches = inline_wanted != nullptr && *inline_wanted == admitted_desc;
        }
        if (one_shot_views.any()) {
            dock_tier_matches = one_shot_views.dock;
            inline_tier_matches = one_shot_views.inline_view();
            remember_admitted_seek_inline_locked(one_shot_views, admitted_img->producer);
        }

        if (dock_tier_matches && inline_tier_matches) {
            auto inline_image = admitted_img->share_for_fanout();
            pending_committed_dock_upload_ = ReadyOverlayUpload{std::move(*admitted_img), staged.input_signature};
            pending_committed_inline_upload_ = ReadyOverlayUpload{std::move(inline_image), staged.input_signature};
            if (active_fetch_.active && active_fetch_.node_id == node_id_str) {
                active_fetch_ = ActiveFetchState{};
                worker_.clear_pending_and_ready();
            }
            if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str) {
                provisional_dock_clear_on_committed_ver_ = admitted_committed_ver;
            }
            if (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id_str) {
                provisional_inline_clear_on_committed_ver_ = admitted_committed_ver;
            }
        } else if (dock_tier_matches) {
            pending_committed_dock_upload_ = ReadyOverlayUpload{std::move(*admitted_img), staged.input_signature};
            if (active_fetch_.active && active_fetch_.node_id == node_id_str) {
                active_fetch_ = ActiveFetchState{};
                worker_.clear_pending_and_ready();
            }
            if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str) {
                provisional_dock_clear_on_committed_ver_ = admitted_committed_ver;
            }
            if (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id_str) {
                if (inline_target != nullptr) {
                    provisional_inline_clear_on_committed_ver_ = admitted_committed_ver;
                } else {
                    clear_provisional_inline_metadata_locked();
                    pending_provisional_inline_gpu_clear_ = true;
                }
            }
        } else if (inline_tier_matches) {
            pending_committed_inline_upload_ = ReadyOverlayUpload{std::move(*admitted_img), staged.input_signature};
            if (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id_str) {
                provisional_inline_clear_on_committed_ver_ = admitted_committed_ver;
            }
            if (dock_watches) {
                const bool dock_queued = maybe_request_active_tier_locked(true);
                if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str) {
                    if (dock_queued) {
                        provisional_dock_clear_on_committed_ver_ = admitted_committed_ver;
                    } else {
                        provisional_dock_meta_ = PreviewTextureMetadata{};
                        provisional_dock_clear_on_committed_ver_ = 0u;
                        pending_provisional_dock_gpu_clear_ = true;
                    }
                }
            } else if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str) {
                provisional_dock_meta_ = PreviewTextureMetadata{};
                provisional_dock_clear_on_committed_ver_ = 0u;
                pending_provisional_dock_gpu_clear_ = true;
            }
        } else {
            if (provisional_dock_meta_.valid && provisional_dock_meta_.producer.node_id == node_id_str) {
                provisional_dock_meta_ = PreviewTextureMetadata{};
                provisional_dock_clear_on_committed_ver_ = 0u;
                pending_provisional_dock_gpu_clear_ = true;
            }
            if (provisional_inline_meta_.valid && provisional_inline_meta_.producer.node_id == node_id_str) {
                clear_provisional_inline_metadata_locked();
                pending_provisional_inline_gpu_clear_ = true;
            }
        }
        if (pending_provisional_dock_upload_ && pending_provisional_dock_upload_->image.producer.node_id == node_id_str) {
            pending_provisional_dock_upload_.reset();
        }
        if (pending_provisional_inline_upload_ && pending_provisional_inline_upload_->image.producer.node_id == node_id_str) {
            pending_provisional_inline_upload_.reset();
        }
    }

    void drain_provisional_worker_locked() {
        if (!provisional_job_.has_value()) {
            maybe_submit_provisional_decode_locked();
            return;
        }
        PreviewContext expected{};
        expected.document_revision = current_doc_rev_;
        expected.run_revision = provisional_job_->job_seq;
        expected.target_node_id = provisional_job_->node_id;
        expected.target_output_id = provisional_job_->output_id;
        PreviewReadyUpdate upd = provisional_worker_.poll_update(expected);
        if (upd.kind == PreviewReadyUpdate::Kind::None) {
            return;
        }

        const ProvisionalWorkerJob job = *std::exchange(provisional_job_, std::nullopt);
        const bool one_shot = job.one_shot_views.any();
        const auto one_shot_views = shown_seek_views_locked(job.node_id, job.output_id, job.tier, job.one_shot_views);
        const bool exact_dims_ok = upd.kind == PreviewReadyUpdate::Kind::ImageReady
            && upd.image.valid()
            && upd.image.decoded_width == job.tier.width
            && upd.image.decoded_height == job.tier.height;

        if (job.kind == ProvisionalWorkerJob::Kind::InterimDock
            || job.kind == ProvisionalWorkerJob::Kind::InterimInline) {
            const bool is_dock = (job.kind == ProvisionalWorkerJob::Kind::InterimDock);
            if (!provisional_broadcast_
                || provisional_broadcast_->document_revision != current_doc_rev_
                || provisional_broadcast_->node_id != job.node_id
                || provisional_broadcast_->version != job.source_version) {
                maybe_submit_provisional_decode_locked();
                return;
            }
            const auto out_it = std::ranges::find(
                provisional_broadcast_->outputs, job.output_id, &ProvisionalOutput::output_id);
            if (!exact_dims_ok || out_it == provisional_broadcast_->outputs.end()) {
                if (is_dock) {
                    provisional_dock_dirty_ = false;
                    provisional_dock_failed_version_ = job.source_version;
                } else {
                    provisional_inline_dirty_ = false;
                    provisional_inline_failed_version_ = job.source_version;
                }
                maybe_submit_provisional_decode_locked();
                return;
            }

            upd.image.producer.document_revision = current_doc_rev_;
            upd.image.producer.run_revision = provisional_broadcast_->run_revision;
            upd.image.producer.selection_revision = selection_rev_;
            upd.image.producer.output_version = provisional_broadcast_->version;
            upd.image.producer.preview_handle.clear();
            const uint64_t input_sig = out_it->input_signature;

            if (is_dock) {
                provisional_dock_dirty_ = false;
                const bool dock_watches = one_shot ? one_shot_views.dock
                    : dock_matches_provisional_locked(job.node_id, job.output_id);
                const auto share_with_inline = [&] {
                    if (one_shot) return one_shot_views.primary;
                    VisibleInlineTarget vt{};
                    if (const ProvisionalOutput* inline_po = find_provisional_output_for_inline_locked(&vt);
                        inline_po != nullptr && inline_po->output_id == job.output_id) {
                        const PreviewTierDescriptor* inline_wanted =
                            select_provisional_tier_locked(*inline_po, vt.width_px, vt.pixel_budget);
                        return inline_wanted != nullptr && *inline_wanted == job.tier;
                    }
                    return false;
                };
                if (provisional_inline_dirty_ && share_with_inline()) {
                    pending_provisional_inline_upload_ = ReadyOverlayUpload{
                        dock_watches ? upd.image.share_for_fanout() : std::move(upd.image), input_sig};
                    provisional_inline_dirty_ = false;
                }
                if (dock_watches) {
                    pending_provisional_dock_upload_ = ReadyOverlayUpload{std::move(upd.image), input_sig};
                }
            } else {
                provisional_inline_dirty_ = false;
                const bool inline_watches = one_shot ? one_shot_views.primary
                    : find_provisional_output_for_inline_locked(nullptr) != nullptr;
                if (provisional_dock_dirty_ && !one_shot) {
                    if (const ProvisionalOutput* dock_po = find_provisional_output_for_dock_locked();
                        dock_po != nullptr && dock_po->output_id == job.output_id) {
                        const uint32_t dock_w = desired_tier_width_for_locked(
                            dock_po->source_width, dock_po->source_height);
                        const PreviewTierDescriptor* dock_wanted =
                            select_tier_from_cached_list_locked(dock_po->tiers, dock_w);
                        if (dock_wanted != nullptr && *dock_wanted == job.tier) {
                            pending_provisional_dock_upload_ = ReadyOverlayUpload{
                                inline_watches ? upd.image.share_for_fanout() : std::move(upd.image), input_sig};
                            provisional_dock_dirty_ = false;
                        }
                    }
                }
                if (inline_watches) {
                    pending_provisional_inline_upload_ = ReadyOverlayUpload{std::move(upd.image), input_sig};
                }
            }
            maybe_submit_provisional_decode_locked();
            return;
        }

        if (job.follows_terminal_admission) {
            auto* meta = find_output_meta_locked(job.node_id, job.output_id);
            const bool owns_output = one_shot_views.inline_view() && meta && meta->run_revision == current_run_rev_
                && job.owner_run_revision == current_run_rev_ && meta->output_version == job.source_version;
            if (owns_output && exact_dims_ok) {
                auto& image = upd.image;
                image.producer.run_revision = job.owner_run_revision;
                image.producer.selection_revision = selection_rev_;
                image.producer.output_version = job.source_version;
                remember_admitted_seek_inline_locked(one_shot_views, image.producer);
                pending_committed_inline_upload_ = ReadyOverlayUpload{std::move(image), meta->input_signature};
            } else if (owns_output && !can_fetch_entry_locked(*meta)) {
                const auto* previous = find_best_admitted_texture_locked(job.node_id, job.output_id);
                if (!previous || (!inline_lease_matches_locked(previous->producer, meta)
                    && !keeps_previous_frame_locked(previous->producer, meta))) {
                    // There is no presentable tier for this output once the one-shot body is gone.
                    meta->preview_unavailable = !upd.error.empty()
                        ? std::move(upd.error)
                        : std::string("Decoded terminal preview image did not match its advertised dimensions.");
                    image_inventory_revision_.fetch_add(1u, std::memory_order_release);
                }
            }
            maybe_submit_provisional_decode_locked();
            return;
        }

        if (job.kind == ProvisionalWorkerJob::Kind::TerminalDock
            || job.kind == ProvisionalWorkerJob::Kind::TerminalInline) {
            const auto st_it = staged_terminals_.find(job.node_id);
            if (st_it == staged_terminals_.end() || st_it->second.staged_version != job.source_version) {
                maybe_submit_provisional_decode_locked();
                return;
            }
            if (one_shot && (job.owner_run_revision != current_run_rev_ || !one_shot_views.any())) {
                staged_terminals_.erase(st_it);
            } else if (exact_dims_ok) {
                StagedTerminalNode staged = std::move(st_it->second);
                staged_terminals_.erase(st_it);
                commit_terminal_node_metadata_locked(
                    std::move(staged),
                    job.output_id,
                    &upd.image,
                    one_shot ? one_shot_views.dock : job.kind == ProvisionalWorkerJob::Kind::TerminalDock,
                    one_shot_views
                );
                if (one_shot) bind_followup_seek_decodes_locked(job);
                bump_ui_revision_locked();
            } else {
                // Full terminal decode failed before admission: preserve prior committed metadata,
                // prior committed GPU textures, and unfetched HandleV1 siblings completely untouched.
                staged_terminals_.erase(st_it);
                discard_provisional_for_node_locked(job.node_id, /*emit_gpu_clear=*/true);
                last_error_ = !upd.error.empty()
                    ? std::move(upd.error)
                    : std::string("Decoded terminal preview image did not match its advertised dimensions.");
                has_unreported_error_ = true;
                bump_ui_revision_locked();
            }
            maybe_submit_provisional_decode_locked();
        }
    }

    // Lazily requests the optimal tier for the active output when HandleV1 is used
    // (or re-decodes from legacy cache when switching outputs on legacy backends).
    // When keep_existing_texture == true, preserves any currently valid lower-res GPU texture
    // while upgrading the same output to a higher resolution tier.
    bool maybe_request_active_tier_locked(bool keep_existing_texture) {
        if (shutting_down_ || user_hidden_) {
            return false;
        }

        std::string lookup_node = target_node_id_;
        std::optional<int> lookup_out = target_output_id_;
        if (lookup_node.empty()) {
            lookup_node = !active_node_id_.empty() ? active_node_id_ : latest_broadcast_node_id_;
            if (!lookup_out.has_value()) {
                lookup_out = active_output_id_.has_value() ? active_output_id_ : latest_broadcast_output_id_;
            }
        }
        if (lookup_node.empty()) {
            return false;
        }

        OutputMetadataEntry* meta = find_output_meta_locked(lookup_node, lookup_out);
        if (meta == nullptr && !target_output_id_.has_value()) {
            meta = find_output_meta_locked(lookup_node, std::nullopt);
        }
        if (meta == nullptr) {
            return false;
        }
        if (meta->transport == PreviewTransportKind::HandleV1) {
            if (meta->handle_retired
                || committed_handle_run_rev_ == 0u
                || committed_handle_run_rev_ <= revoked_ordinary_run_rev_
                || meta->run_revision != committed_handle_run_rev_) {
                // Retired or superseded HandleV1 coordinates cannot be borrowed from another ordinary run.
                return false;
            }
        } else if (meta->run_revision != 0u && meta->run_revision <= revoked_run_rev_) {
            return false;
        }

        active_node_id_ = meta->node_id;
        active_output_id_ = meta->output_id;
        touch_output_meta_locked(meta->node_id, meta->output_id);

        if (meta->transport == PreviewTransportKind::HandleV1) {
            if (!meta->preview_unavailable.empty() || meta->tiers.empty() || meta->handle_evicted_410) {
                if (!keep_existing_texture && displayed_meta_.valid) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = true;
                }
                return false;
            }
            if (meta->backend_port == 0u || meta->run_token.empty()
                || !is_valid_preview_handle(meta->preview_handle)) {
                last_error_ = "Preview handle transport is missing backend port, token, or valid handle.";
                has_unreported_error_ = true;
                return false;
            }

            const uint32_t target_w = desired_tier_width_for_locked(meta->source_width, meta->source_height);
            const PreviewTierDescriptor* tier = select_eligible_tier_for_entry_locked(*meta, target_w);
            if (tier == nullptr) {
                const bool any_limit_ok = std::any_of(
                    meta->tiers.begin(),
                    meta->tiers.end(),
                    [&](const PreviewTierDescriptor& t) noexcept {
                        return is_tier_dimensions_within_limits(t.width, t.height, limits_);
                    }
                );
                if (!any_limit_ok) {
                    last_error_ = "No preview tier satisfies configured decode/GPU limits (max "
                        + std::to_string(limits_.max_decode_dimension) + " px).";
                    has_unreported_error_ = true;
                }
                const bool same_live_handle = displayed_meta_.valid
                    && displayed_meta_.producer.node_id == meta->node_id
                    && displayed_meta_.producer.output_id == meta->output_id
                    && displayed_meta_.producer.output_version == meta->output_version
                    && displayed_meta_.producer.preview_handle == meta->preview_handle;
                if (!keep_existing_texture || !same_live_handle) {
                    displayed_meta_ = PreviewTextureMetadata{};
                    pending_gpu_clear_ = true;
                    active_fetch_ = ActiveFetchState{};
                    worker_.clear_pending_and_ready();
                }
                return false;
            }

            // Skip redundant download if the currently displayed texture for this EXACT immutable
            // output version already meets or exceeds the desired tier resolution.
            // (Handle-v1 has exact one entry per dimensional tier and POST /preview/image keys only
            // on (token, handle, width, height), so never refetch solely on format mismatch.)
            const bool already_displayed_same_handle = displayed_meta_.valid
                && displayed_meta_.transport == PreviewTransportKind::HandleV1
                && displayed_meta_.producer.document_revision == current_doc_rev_
                && displayed_meta_.producer.run_revision == meta->run_revision
                && displayed_meta_.producer.node_id == meta->node_id
                && displayed_meta_.producer.output_id == meta->output_id
                && displayed_meta_.producer.output_version == meta->output_version
                && displayed_meta_.producer.preview_handle == meta->preview_handle;
            if (already_displayed_same_handle) {
                const bool resolution_sufficient =
                    displayed_meta_.texture_width >= tier->width
                    && displayed_meta_.texture_height >= tier->height;
                if (resolution_sufficient) {
                    if (active_fetch_.active) {
                        // Cancel any superseded higher-tier upgrade (e.g. user clicked Fit mid-1:1 fetch).
                        active_fetch_ = ActiveFetchState{};
                        worker_.clear_pending_and_ready();
                    }
                    return false;
                }
            }

            // Coalesce if this exact tier fetch is already queued/in-flight.
            if (active_fetch_.active
                && active_fetch_.node_id == meta->node_id
                && active_fetch_.output_id == meta->output_id
                && active_fetch_.output_version == meta->output_version
                && active_fetch_.preview_handle == meta->preview_handle
                && active_fetch_.tier_width == tier->width
                && active_fetch_.tier_height == tier->height
                && active_fetch_.format == tier->format) {
                return false;
            }

            if (!keep_existing_texture) {
                displayed_meta_ = PreviewTextureMetadata{};
                pending_gpu_clear_ = true;
            }

            // Bind dock worker to this entry's original owning ordinary run_revision, token, and port
            // so retained HandleV1 siblings remain fetchable after interim or failed terminal seeks.
            dock_worker_run_rev_ = meta->run_revision;
            sync_worker_context_locked();

            PreviewDecodeRequest req;
            req.transport = PreviewTransportKind::HandleV1;
            req.producer.node_id = meta->node_id;
            req.producer.output_id = meta->output_id;
            req.producer.document_revision = current_doc_rev_;
            req.producer.run_revision = meta->run_revision;
            req.producer.selection_revision = selection_rev_;
            req.producer.output_version = meta->output_version;
            req.producer.preview_handle = meta->preview_handle;
            req.source_width = meta->source_width;
            req.source_height = meta->source_height;
            req.source_channels = meta->source_channels;
            req.tier_width = tier->width;
            req.tier_height = tier->height;
            req.format = tier->format;
            req.backend_port = meta->backend_port;
            req.run_token = meta->run_token;
            req.preview_handle = meta->preview_handle;

            const PreviewSubmitStatus st = worker_.submit_request(std::move(req));
            if (st == PreviewSubmitStatus::Queued) {
                active_fetch_.active = true;
                active_fetch_.node_id = meta->node_id;
                active_fetch_.output_id = meta->output_id;
                active_fetch_.output_version = meta->output_version;
                active_fetch_.preview_handle = meta->preview_handle;
                active_fetch_.tier_width = tier->width;
                active_fetch_.tier_height = tier->height;
                active_fetch_.format = tier->format;
                return true;
            }
            return false;
        }

        // Legacy data-URL fallback: re-decode from bounded cache only when matching current version
        // and not already displayed or in flight.
        if (displayed_meta_.valid
            && displayed_meta_.producer.document_revision == current_doc_rev_
            && displayed_meta_.producer.run_revision == meta->run_revision
            && displayed_meta_.producer.node_id == meta->node_id
            && displayed_meta_.producer.output_id == meta->output_id
            && displayed_meta_.producer.output_version == meta->output_version) {
            const auto* desired_legacy = select_eligible_tier_for_entry_locked(
                *meta, desired_tier_width_for_locked(meta->source_width, meta->source_height));
            const bool resolution_sufficient = desired_legacy == nullptr
                || (displayed_meta_.texture_width >= desired_legacy->width
                    && displayed_meta_.texture_height >= desired_legacy->height);
            if (resolution_sufficient) {
                if (active_fetch_.active) {
                    active_fetch_ = ActiveFetchState{};
                    worker_.clear_pending_and_ready();
                }
                return false;
            }
        }
        if (!meta->preview_unavailable.empty() || meta->tiers.empty()) {
            if (!keep_existing_texture && displayed_meta_.valid) {
                displayed_meta_ = PreviewTextureMetadata{};
                pending_gpu_clear_ = true;
            }
            return false;
        }
        const auto* cached = find_legacy_cached_output_locked(meta->node_id, meta->output_id);
        const auto* descriptor = select_eligible_tier_for_entry_locked(
            *meta, desired_tier_width_for_locked(meta->source_width, meta->source_height));
        const auto* tier = cached && descriptor && cached->output_version == meta->output_version
            ? cached->find(*descriptor) : nullptr;
        if (tier) {
            if (active_fetch_.active
                && active_fetch_.node_id == cached->node_id
                && active_fetch_.output_id == cached->output_id
                && active_fetch_.output_version == cached->output_version
                && active_fetch_.preview_handle.empty()
                && active_fetch_.tier_width == descriptor->width
                && active_fetch_.tier_height == descriptor->height
                && active_fetch_.format == descriptor->format) {
                return false;
            }
            if (!keep_existing_texture && displayed_meta_.valid) {
                displayed_meta_ = PreviewTextureMetadata{};
                pending_gpu_clear_ = true;
            }
            cached->lru_seq = ++cache_lru_clock_;
            dock_worker_run_rev_ = meta->run_revision;
            sync_worker_context_locked();

            PreviewDecodeRequest req;
            req.transport = PreviewTransportKind::LegacyDataUrl;
            req.producer.node_id = cached->node_id;
            req.producer.output_id = cached->output_id;
            req.producer.document_revision = current_doc_rev_;
            req.producer.run_revision = meta->run_revision;
            req.producer.selection_revision = selection_rev_;
            req.producer.output_version = cached->output_version;
            req.source_width = meta->source_width;
            req.source_height = meta->source_height;
            req.source_channels = meta->source_channels;
            req.tier_width = descriptor->width;
            req.tier_height = descriptor->height;
            req.format = descriptor->format;
            req.data_url = tier->data_url;

            const PreviewSubmitStatus st = worker_.submit_request(std::move(req));
            if (st == PreviewSubmitStatus::Queued) {
                active_fetch_.active = true;
                active_fetch_.node_id = cached->node_id;
                active_fetch_.output_id = cached->output_id;
                active_fetch_.output_version = cached->output_version;
                active_fetch_.preview_handle.clear();
                active_fetch_.tier_width = descriptor->width;
                active_fetch_.tier_height = descriptor->height;
                active_fetch_.format = descriptor->format;
                return true;
            }
        } else if (!keep_existing_texture && displayed_meta_.valid) {
            displayed_meta_ = PreviewTextureMetadata{};
            pending_gpu_clear_ = true;
        }
        return false;
    }

    bool apply_selection_change_locked() {
        ++selection_rev_;
        last_error_.clear();
        has_unreported_error_ = false;
        active_fetch_ = ActiveFetchState{};
        sync_worker_context_locked();
        prune_unshown_seek_decodes_locked();

        // Release dock provisional overlay immediately if selection navigated away from it.
        if (provisional_dock_meta_.valid
            && !dock_matches_provisional_locked(
                provisional_dock_meta_.producer.node_id, provisional_dock_meta_.producer.output_id)) {
            clear_provisional_dock_overlay_locked(/*emit_gpu_clear=*/true);
        }

        std::string lookup_node = target_node_id_;
        std::optional<int> lookup_out = target_output_id_;
        if (lookup_node.empty()) {
            lookup_node = !latest_broadcast_node_id_.empty() ? latest_broadcast_node_id_ : active_node_id_;
            if (!lookup_out.has_value()) {
                lookup_out = latest_broadcast_output_id_.has_value() ? latest_broadcast_output_id_ : active_output_id_;
            }
        }

        // If the currently displayed image already matches the resolved target for this document
        // and latest output version/handle (including a retained post-Stop image), keep it
        // displayed with zero redundant fetch or flicker.
        if (displayed_meta_.valid && !lookup_node.empty()
            && displayed_meta_.producer.document_revision == current_doc_rev_
            && displayed_meta_.producer.node_id == lookup_node
            && (!lookup_out.has_value() || displayed_meta_.producer.output_id == *lookup_out)) {
            const OutputMetadataEntry* live_meta = find_output_meta_locked(
                displayed_meta_.producer.node_id,
                displayed_meta_.producer.output_id
            );
            const bool version_still_current = (live_meta != nullptr)
                && ((displayed_meta_.producer.run_revision == live_meta->run_revision
                        && (displayed_meta_.producer.output_version == 0u
                            || live_meta->output_version == displayed_meta_.producer.output_version)
                        && (live_meta->transport != PreviewTransportKind::HandleV1
                            || live_meta->preview_handle == displayed_meta_.producer.preview_handle))
                    || (live_meta->handle_retired
                        && keeps_previous_frame_locked(displayed_meta_.producer, live_meta)));
            if (version_still_current) {
                active_node_id_ = displayed_meta_.producer.node_id;
                active_output_id_ = displayed_meta_.producer.output_id;
                touch_output_meta_locked(active_node_id_, *active_output_id_);
                // Upgrade tier if active and needed while keeping texture visible (no-op when retired).
                if (live_meta != nullptr && can_fetch_entry_locked(*live_meta)) {
                    maybe_request_active_tier_locked(true);
                }
                refresh_provisional_dock_tier_locked();
                bump_ui_revision_locked();
                return true;
            }
        }

        // Switching to a different node or output: reset viewport to Fit, discard old output's
        // GPU texture, and lazily fetch/decode ONLY the newly selected output's needed tier.
        viewport_.reset_fit();
        displayed_meta_ = PreviewTextureMetadata{};
        pending_gpu_clear_ = true;

        if (!lookup_node.empty()) {
            const OutputMetadataEntry* meta = find_output_meta_locked(lookup_node, lookup_out);
            if (meta != nullptr && can_fetch_entry_locked(*meta)) {
                active_node_id_ = meta->node_id;
                active_output_id_ = meta->output_id;
                touch_output_meta_locked(meta->node_id, meta->output_id);
                if (!user_hidden_) {
                    maybe_request_active_tier_locked(false);
                }
            } else {
                active_node_id_ = target_node_id_;
                active_output_id_ = target_output_id_;
            }
        } else {
            active_node_id_ = target_node_id_;
            active_output_id_ = target_output_id_;
        }

        refresh_provisional_dock_tier_locked();
        bump_ui_revision_locked();
        return true;
    }

    mutable std::mutex mutex_;
    PreviewWorker worker_;
    PreviewWorker inline_worker_;
    PreviewWorker provisional_worker_;
    std::optional<InlineFetch> inline_fetch_;
    std::string stopped_inline_preview_token_;
    std::vector<std::optional<InlineFetch>> inline_failed_;
    std::vector<PreviewTextureMetadata> inline_textures_;
    size_t inline_next_slot_ = 1u;
    NotifyCallback notify_cb_;
    ReleaseRunCallback release_cb_;
    bool shutting_down_ = false;

    uint64_t current_doc_rev_ = 0;
    std::atomic<uint64_t> doc_rev_atomic_{0};
    uint64_t current_run_rev_ = 0;
    uint64_t revoked_run_rev_ = 0;
    uint64_t committed_handle_run_rev_ = 0;
    uint64_t revoked_ordinary_run_rev_ = 0;
    uint64_t dock_worker_run_rev_ = 0;
    bool frame_preview_run_ = false;
    struct SourceGate {
        uint64_t ticket = 0;
        uint64_t revoked_run = 0;
        uint64_t adopted_run = 0;
    };
    std::unordered_map<std::string, SourceGate> source_gates_;
    uint64_t selection_rev_ = 0;
    std::atomic<uint64_t> ui_rev_atomic_{0};
    std::atomic<uint64_t> image_inventory_revision_{0u};

    // Immutable HandleV1 session transport coordinates from the active ordinary /run
    // (never overwritten by isolated retainPreviewSession gesture runs).
    uint16_t committed_handle_port_ = 0;
    std::string committed_handle_token_;
    uint64_t next_output_version_ = 0;

    std::string target_node_id_;
    std::optional<int> target_output_id_;
    std::string active_node_id_;
    std::optional<int> active_output_id_;
    std::string latest_broadcast_node_id_;
    std::optional<int> latest_broadcast_output_id_;

    PaneRect pane_rect_{};
    double dpi_scale_ = 1.0;
    uint32_t default_fit_width_px_ = kDefaultCollapsedFitWidthPx;
    bool visible_ = true;
    bool user_hidden_ = false;
    PreviewViewport viewport_{};
    PreviewBackdrop backdrop_ = PreviewBackdrop::Theme;
    PreviewLayer draw_layer_ = PreviewLayer::AboveChrome;
    float corner_radius_px_ = 0.0f;
    float border_width_px_ = 1.0f;
    bool draw_empty_background_ = true;
    bool apply_scissor_ = true;
    PreviewLimits limits_{};

    PreviewTextureMetadata displayed_meta_{};
    ActiveFetchState active_fetch_{};
    bool pending_gpu_clear_ = false;
    bool has_unreported_error_ = false;
    std::string last_error_;

    // Metadata table independent of pixel/URL byte budgets (holds all 10+ outputs of View Image,
    // with protected-slot-preserving LRU eviction when exceeding kMaxMetadataNodes / kMaxMetadataOutputsPerNode).
    std::unordered_map<std::string, NodeMetadataBucket> output_meta_by_node_;
    uint64_t meta_touch_clock_ = 0u;
    // Bounded deduplicated run histories for previously evicted opaque handles (resident handles retain
    // terminal 410 and per-tier 422 directly on OutputMetadataEntry until replaced).
    std::vector<EvictedHandleEntry> evicted_handles_410_;
    std::vector<RejectedTierHistoryEntry> rejected_tiers_422_history_;

    // Bounded data-URL cache for automatic sources, terminal gesture renders, and older backends.
    std::vector<LegacyCachedOutput> legacy_cache_;
    size_t cached_bytes_ = 0u;
    uint64_t cache_lru_clock_ = 0u;

    // Bounded short-lived provisional seek overlay & staged full terminal admission state.
    std::optional<ActiveSizedPreview> sized_preview_;
    std::optional<ProvisionalBroadcast> provisional_broadcast_;
    std::unordered_map<std::string, StagedTerminalNode> staged_terminals_;
    std::optional<ProvisionalWorkerJob> provisional_job_;
    std::vector<OneShotSeekDecode> queued_seek_decodes_;
    std::array<std::optional<PreviewProducerIdentity>, 2> admitted_seek_inline_;
    uint64_t next_provisional_version_ = 0u;
    uint64_t provisional_job_seq_ = 0u;
    std::vector<VisibleInlineTarget> visible_inline_targets_;
    PreviewTextureMetadata provisional_dock_meta_{};
    PreviewTextureMetadata provisional_inline_meta_{};
    uint64_t provisional_dock_clear_on_committed_ver_ = 0u;
    uint64_t provisional_inline_clear_on_committed_ver_ = 0u;
    uint64_t provisional_dock_failed_version_ = 0u;
    uint64_t provisional_inline_failed_version_ = 0u;
    bool provisional_dock_dirty_ = false;
    bool provisional_inline_dirty_ = false;
    bool pending_provisional_dock_gpu_clear_ = false;
    bool pending_provisional_inline_gpu_clear_ = false;
    std::optional<ReadyOverlayUpload> pending_provisional_dock_upload_;
    std::optional<ReadyOverlayUpload> pending_provisional_inline_upload_;
    std::optional<ReadyOverlayUpload> pending_committed_dock_upload_;
    std::optional<ReadyOverlayUpload> pending_committed_inline_upload_;
};

PreviewHost::PreviewHost()
    : impl_(std::make_shared<Impl>()) {
    impl_->attach_worker_callback();
}

PreviewHost::~PreviewHost() {
    shutdown();
}

std::weak_ptr<NodeBroadcastListener> PreviewHost::broadcast_listener() const noexcept {
    return impl_;
}

void PreviewHost::set_notify_callback(NotifyCallback cb) {
    impl_->set_notify_callback(std::move(cb));
}

void PreviewHost::set_release_callback(ReleaseRunCallback cb) {
    impl_->set_release_callback(std::move(cb));
}

void PreviewHost::set_max_texture_dimension(uint32_t max_dim) {
    impl_->set_max_texture_dimension(max_dim);
}

void PreviewHost::set_default_fit_width_px(uint32_t width_px) {
    impl_->set_default_fit_width_px(width_px);
}

uint32_t PreviewHost::default_fit_width_px() const {
    return impl_->default_fit_width_px();
}

void PreviewHost::shutdown() {
    if (impl_) {
        impl_->shutdown();
    }
}

uint64_t PreviewHost::on_document_changed() {
    return impl_->on_document_changed();
}

uint64_t PreviewHost::document_revision() const noexcept {
    return impl_->document_revision();
}

uint64_t PreviewHost::run_revision() const {
    return impl_->run_revision();
}

void PreviewHost::expect_automatic_source(const std::string& node, uint64_t ticket) {
    impl_->expect_automatic_source(node, ticket);
}

uint64_t PreviewHost::invalidate_source_preview(const std::string& node, bool keep_committed) {
    return impl_->invalidate_source_preview(node, keep_committed);
}

bool PreviewHost::expect_sized_preview(SizedPreviewTarget target) {
    return impl_->expect_sized_preview(std::move(target));
}

bool PreviewHost::retain_sized_preview_for_terminal(
    std::string_view node_id, uint64_t document_revision, uint64_t interim_run_revision
) {
    return impl_->retain_sized_preview_for_terminal(node_id, document_revision, interim_run_revision);
}

void PreviewHost::clear_sized_preview(std::string_view node_id) {
    impl_->clear_sized_preview(node_id);
}

bool PreviewHost::restore_sized_preview(std::string_view node_id, uint64_t document_revision) {
    return impl_->restore_sized_preview(node_id, document_revision);
}

void PreviewHost::on_run_started(uint64_t run_revision, bool frame_preview, bool retain_preview_session,
                                 const AutomaticSourceTickets* adopted_sources) {
    impl_->on_run_started(run_revision, frame_preview, retain_preview_session, adopted_sources);
}

std::string PreviewHost::pending_inline_stop_handle(uint64_t run_revision) const {
    return impl_->pending_inline_stop_handle(run_revision);
}

void PreviewHost::on_run_stopped(std::string_view pending_inline_handle) {
    impl_->on_run_stopped(pending_inline_handle);
}

void PreviewHost::clear_preview() {
    impl_->clear_preview();
}

bool PreviewHost::set_selected_target(std::string_view node_id, std::optional<int> output_id) {
    return impl_->set_selected_target(node_id, output_id);
}

bool PreviewHost::sync_selection_from_graph(const GraphStore& store, const SchemaCatalog& catalog) {
    return impl_->sync_selection_from_graph(store, catalog);
}

bool PreviewHost::set_selected_output(int output_id) {
    return impl_->set_selected_output(output_id);
}

bool PreviewHost::cycle_selected_output(int delta) {
    return impl_->cycle_selected_output(delta);
}

bool PreviewHost::set_pane_rect(const PaneRect& rect, double dpi_scale) {
    return impl_->set_pane_rect(rect, dpi_scale);
}

PaneRect PreviewHost::pane_rect() const {
    return impl_->pane_rect();
}

bool PreviewHost::set_visible(bool visible) {
    return impl_->set_visible(visible);
}

bool PreviewHost::is_visible() const {
    return impl_->is_visible();
}

bool PreviewHost::set_user_hidden(bool hidden) {
    return impl_->set_user_hidden(hidden);
}

bool PreviewHost::is_user_hidden() const {
    return impl_->is_user_hidden();
}

bool PreviewHost::set_fit() {
    return impl_->set_fit();
}

bool PreviewHost::set_actual_size_1to1() {
    return impl_->set_actual_size_1to1();
}

bool PreviewHost::zoom_at(double cursor_x, double cursor_y, double factor) {
    return impl_->zoom_at(cursor_x, cursor_y, factor);
}

bool PreviewHost::pan_by(double dx, double dy) {
    return impl_->pan_by(dx, dy);
}

bool PreviewHost::set_backdrop(PreviewBackdrop backdrop) {
    return impl_->set_backdrop(backdrop);
}

PreviewBackdrop PreviewHost::cycle_backdrop() {
    return impl_->cycle_backdrop();
}

void PreviewHost::set_draw_style(
    PreviewLayer layer,
    float corner_radius_px,
    float border_width_px,
    bool draw_empty_background,
    bool apply_scissor
) {
    impl_->set_draw_style(layer, corner_radius_px, border_width_px, draw_empty_background, apply_scissor);
}

uint64_t PreviewHost::ui_revision() const noexcept {
    return impl_->ui_revision();
}

PreviewPollResult PreviewHost::poll_for_renderer() {
    return impl_->poll_for_renderer();
}

std::string PreviewHost::update_inline_previews(const InlinePreviewRequests& requests, InlinePreviewFrames& frames) {
    return impl_->update_inline_previews(requests, frames);
}

void PreviewHost::refresh_image_inventory(uint64_t& revision, std::vector<NodePreviewInventory>& inventory) const {
    impl_->refresh_image_inventory(revision, inventory);
}

std::optional<InlinePreviewSource> PreviewHost::committed_inline_source(const std::string& node_id, int output_id) const {
    return impl_->committed_inline_source(node_id, output_id);
}

bool PreviewHost::build_draw_params(
    uint32_t viewport_width,
    uint32_t viewport_height,
    PreviewDrawParams& out_params,
    const PreviewProducerIdentity* expected
) const {
    return impl_->build_draw_params(viewport_width, viewport_height, out_params, expected);
}

PreviewDisplayInfo PreviewHost::display_info() const {
    return impl_->display_info();
}

} // namespace cn::app::preview
