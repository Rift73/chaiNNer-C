#include "render/render_worker.hpp"

#include "render/vulkan_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace cn::app {

bool has_preview_updates(const PreviewTextureUpdates& updates) noexcept {
    return std::any_of(updates.begin(), updates.end(), [](const auto& update) {
        return update.kind != PreviewTextureOpKind::None;
    });
}

RenderWorker::~RenderWorker() {
    set_notify_callback({});
    request_shutdown();
    join();
}

void RenderWorker::set_notify_callback(NotifyCallback cb) {
    std::lock_guard<std::mutex> lock(notify_mutex_);
    notify_cb_ = std::move(cb);
}

bool RenderWorker::start(
    HWND hwnd,
    uint32_t initial_width,
    uint32_t initial_height,
    FontAtlas atlas,
    std::optional<std::filesystem::path> software_icd_manifest,
    std::filesystem::path fonts_dir
) {
    if (!hwnd) {
        return false;
    }

    std::lock_guard<std::mutex> tlock(thread_mutex_);
    if (started_.load(std::memory_order_acquire) || worker_thread_.joinable()) {
        return false;
    }

    std::shared_ptr<std::atomic<bool>> shared_stop = std::make_shared<std::atomic<bool>>(false);
    FrameScene old_scene;
    PreviewTextureUpdates old_preview_updates;
    std::optional<ViewportCaptureRequest> old_capture;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        shutdown_requested_ = false;
        terminal_error_ = false;
        resize_dirty_ = false;
        text_display_settings_dirty_ = false;
        latest_resize_w_ = initial_width;
        latest_resize_h_ = initial_height;
        latest_resize_seq_ = 1;
        has_pending_scene_ = false;
        pending_scene_resize_seq_ = 0;
        pending_scene_frame_seq_ = 0;
        old_scene = std::move(pending_scene_);
        old_preview_updates = std::exchange(pending_preview_updates_, {});
        old_capture = std::exchange(pending_capture_, std::nullopt);
        stop_signal_ = shared_stop;
        last_presented_viewer_.reset();
    }
    old_scene = FrameScene{};
    old_preview_updates = {};
    old_capture.reset();

    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        events_.clear();
    }
    notify_pending_.store(false, std::memory_order_seq_cst);
    surface_released_.store(false, std::memory_order_release);
    last_presented_frame_seq_.store(0, std::memory_order_release);

    StartParams params;
    params.hwnd = hwnd;
    params.atlas = std::move(atlas);
    params.software_icd_manifest = std::move(software_icd_manifest);
    params.fonts_dir = std::move(fonts_dir);
    params.stop_signal = std::move(shared_stop);

    try {
        started_.store(true, std::memory_order_release);
        worker_thread_ = std::thread([this, p = std::move(params)]() mutable {
            worker_loop(std::move(p));
        });
        return true;
    } catch (...) {
        started_.store(false, std::memory_order_release);
        surface_released_.store(true, std::memory_order_release);
        return false;
    }
}

void RenderWorker::merge_preview_updates_locked(
    PreviewTextureUpdates& incoming,
    PreviewTextureUpdates& out_discarded
) {
    if (pending_preview_updates_.size() < incoming.size()) pending_preview_updates_.resize(incoming.size());
    for (size_t index = 0; index < incoming.size(); ++index) {
        if (incoming[index].kind == PreviewTextureOpKind::None) continue;
        if (pending_preview_updates_[index].image) {
            out_discarded.push_back(std::move(pending_preview_updates_[index]));
        }
        pending_preview_updates_[index] = std::move(incoming[index]);
    }
}

void RenderWorker::notify_resize(uint32_t width, uint32_t height, bool display_changed) {
    FrameScene discarded_scene;
    bool should_wake = false;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        if (shutdown_requested_ || terminal_error_) {
            return;
        }
        if (!display_changed && latest_resize_seq_ != 0 && width == latest_resize_w_ && height == latest_resize_h_) {
            return;
        }

        latest_resize_w_ = width;
        latest_resize_h_ = height;
        ++latest_resize_seq_;
        resize_dirty_ = true;
        should_wake = true;

        // Any queued scene was built for superseded dimensions; drop it outside the lock,
        // while keeping unconsumed texture updates across resize/minimize.
        if (has_pending_scene_) {
            discarded_scene = std::move(pending_scene_);
            has_pending_scene_ = false;
            pending_scene_resize_seq_ = 0;
            pending_scene_frame_seq_ = 0;
        }
    }
    if (should_wake) {
        mailbox_cv_.notify_one();
    }
    // `discarded_scene` is destroyed here outside mailbox_mutex_.
}

void RenderWorker::notify_text_display_settings_changed() {
    std::lock_guard<std::mutex> lock(mailbox_mutex_);
    if (!shutdown_requested_ && !terminal_error_) text_display_settings_dirty_ = true;
}

bool RenderWorker::submit_frame(RenderFrameSubmission submission) {
    FrameScene replaced_scene;
    PreviewTextureUpdates discarded_preview;
    bool accepted_scene = false;
    bool accepted_preview = false;

    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        if (!shutdown_requested_ && !terminal_error_) {
            // Always preserve any texture Clear/Upload even if the scene is rejected as stale
            // or zero-size/minimized.
            if (has_preview_updates(submission.preview_updates)) {
                merge_preview_updates_locked(submission.preview_updates, discarded_preview);
                accepted_preview = true;
            }

            if (submission.scene.viewport_width > 0
                && submission.scene.viewport_height > 0
                && latest_resize_w_ > 0
                && latest_resize_h_ > 0
                && submission.scene.viewport_width == latest_resize_w_
                && submission.scene.viewport_height == latest_resize_h_) {
                if (has_pending_scene_) {
                    replaced_scene = std::move(pending_scene_);
                }
                pending_scene_ = std::move(submission.scene);
                pending_scene_resize_seq_ = latest_resize_seq_;
                pending_scene_frame_seq_ = submission.frame_seq;
                has_pending_scene_ = true;
                accepted_scene = true;
            }
        }
    }

    if (accepted_scene || accepted_preview) {
        mailbox_cv_.notify_one();
    }
    // All replaced/rejected FrameScenes and DecodedPreviewImages are destroyed outside mailbox_mutex_.
    return accepted_scene;
}

void RenderWorker::submit_preview_updates(PreviewTextureUpdates updates) {
    if (!has_preview_updates(updates)) {
        return;
    }

    PreviewTextureUpdates discarded_preview;
    bool should_wake = false;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        if (!shutdown_requested_ && !terminal_error_) {
            merge_preview_updates_locked(updates, discarded_preview);
            should_wake = true;
        }
    }
    if (should_wake) {
        mailbox_cv_.notify_one();
    }
    // Any replaced or rejected DecodedPreviewImage is destroyed here outside mailbox_mutex_.
}

bool RenderWorker::submit_viewport_capture(ViewportCaptureRequest request) {
    if (request.total_width == 0u || request.total_height == 0u || request.tiles.empty()) {
        return false;
    }
    bool accepted = false;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        if (!shutdown_requested_ && !terminal_error_ && !pending_capture_.has_value()) {
            pending_capture_ = std::move(request);
            accepted = true;
        }
    }
    if (accepted) {
        mailbox_cv_.notify_one();
    }
    return accepted;
}

void RenderWorker::request_shutdown() {
    FrameScene discarded_scene;
    PreviewTextureUpdates discarded_preview;
    std::optional<ViewportCaptureRequest> discarded_capture;
    std::shared_ptr<std::atomic<bool>> stop_sig;
    bool should_wake = false;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        stop_sig = stop_signal_;
        if (!shutdown_requested_) {
            shutdown_requested_ = true;
            should_wake = true;
        }
        if (has_pending_scene_) {
            discarded_scene = std::move(pending_scene_);
            has_pending_scene_ = false;
            pending_scene_resize_seq_ = 0;
            pending_scene_frame_seq_ = 0;
        }
        discarded_preview = std::exchange(pending_preview_updates_, {});
        discarded_capture = std::exchange(pending_capture_, std::nullopt);
    }
    if (stop_sig) {
        // Safely interrupt owner-thread VulkanRenderer finite WSI waits with zero UI blocking
        // and zero Vulkan calls on the UI thread.
        stop_sig->store(true, std::memory_order_release);
    }
    if (should_wake) {
        mailbox_cv_.notify_all();
    }
    // `discarded_scene`, `discarded_preview`, and `discarded_capture` are destroyed outside lock.
}

void RenderWorker::join() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> tlock(thread_mutex_);
        if (worker_thread_.joinable()) {
            to_join = std::move(worker_thread_);
        }
    }
    if (to_join.joinable()) {
        to_join.join();
    }
}

std::optional<RenderWorker::PresentedViewer> RenderWorker::last_presented_viewer() {
    std::lock_guard lock(mailbox_mutex_);
    return last_presented_viewer_;
}

std::vector<RenderEvent> RenderWorker::take_events() {
    notify_pending_.store(false, std::memory_order_seq_cst);
    std::vector<RenderEvent> out;
    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        out.swap(events_);
    }
    return out;
}

void RenderWorker::notify_ui() {
    if (notify_pending_.exchange(true, std::memory_order_seq_cst)) {
        return;
    }
    NotifyCallback cb;
    {
        std::lock_guard<std::mutex> lock(notify_mutex_);
        cb = notify_cb_;
    }
    if (cb) {
        cb();
    }
}

void RenderWorker::push_event(RenderEvent ev) {
    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        events_.push_back(std::move(ev));
    }
    notify_ui();
}

void RenderWorker::finish_and_mark_surface_released(
    bool has_terminal_event,
    RenderEventKind terminal_kind,
    std::string terminal_message
) {
    FrameScene discarded_scene;
    PreviewTextureUpdates discarded_preview;
    std::optional<ViewportCaptureRequest> discarded_capture;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        if (has_terminal_event) {
            terminal_error_ = true;
        }
        if (has_pending_scene_) {
            discarded_scene = std::move(pending_scene_);
            has_pending_scene_ = false;
            pending_scene_resize_seq_ = 0;
            pending_scene_frame_seq_ = 0;
        }
        discarded_preview = std::exchange(pending_preview_updates_, {});
        discarded_capture = std::exchange(pending_capture_, std::nullopt);
    }
    // Destroy any remaining frame/image buffers outside locks.
    discarded_scene = FrameScene{};
    discarded_preview = {};
    discarded_capture.reset();

    // Enqueue terminal + SurfaceReleased events BEFORE latching surface_released_, so any
    // thread observing is_surface_released() == true is guaranteed to see the final events
    // immediately upon calling take_events().
    {
        std::lock_guard<std::mutex> lock(events_mutex_);
        if (has_terminal_event) {
            RenderEvent term{};
            term.kind = terminal_kind;
            term.message = std::move(terminal_message);
            events_.push_back(std::move(term));
        }
        RenderEvent released{};
        released.kind = RenderEventKind::SurfaceReleased;
        events_.push_back(std::move(released));
    }
    surface_released_.store(true, std::memory_order_release);
    notify_ui();
}

void RenderWorker::worker_loop(StartParams params) {
    // Sole VulkanRenderer instance lives exclusively on this thread from creation through destruction.
    VulkanRenderer renderer;
    renderer.set_stop_signal(params.stop_signal);

    // Stage 1: Wait for a non-zero surface size (if launched minimized) and initialize Vulkan.
    uint64_t retry_after_seq = 0;
    for (;;) {
        bool shutting_down = false;
        uint32_t init_w = 0;
        uint32_t init_h = 0;
        uint64_t init_seq = 0;
        {
            std::unique_lock<std::mutex> lock(mailbox_mutex_);
            mailbox_cv_.wait(lock, [&]() {
                if (shutdown_requested_) {
                    return true;
                }
                if (latest_resize_w_ == 0 || latest_resize_h_ == 0) {
                    return false;
                }
                return retry_after_seq == 0 || latest_resize_seq_ != retry_after_seq;
            });
            if (shutdown_requested_) {
                shutting_down = true;
            } else {
                init_w = latest_resize_w_;
                init_h = latest_resize_h_;
                init_seq = latest_resize_seq_;
                resize_dirty_ = false;
            }
        }
        if (shutting_down) {
            params.atlas = FontAtlas{};
            renderer.shutdown();
            finish_and_mark_surface_released(false, RenderEventKind::SurfaceReleased, {});
            return;
        }

        std::string init_err;
        if (renderer.initialize(
                params.hwnd, init_w, init_h, params.atlas, init_err,
                params.software_icd_manifest, params.fonts_dir)) {
            break;
        }

        const bool had_fatal = renderer.has_fatal_error();
        // Guarantee full teardown of any partial Vulkan state on this owner thread.
        renderer.shutdown();

        bool minimized_now = false;
        {
            std::lock_guard<std::mutex> lock(mailbox_mutex_);
            shutting_down = shutdown_requested_;
            minimized_now = (latest_resize_w_ == 0 || latest_resize_h_ == 0);
        }
        if (shutting_down) {
            params.atlas = FontAtlas{};
            finish_and_mark_surface_released(false, RenderEventKind::SurfaceReleased, {});
            return;
        }

        // If the Win32 surface transitioned to 0x0 / minimized concurrently during startup without
        // a fatal Vulkan error, wait for a subsequent non-zero resize or shutdown rather than
        // falsely reporting fatal initialization failure.
        if (!had_fatal && (minimized_now || ::IsIconic(params.hwnd) != FALSE)) {
            retry_after_seq = init_seq;
            continue;
        }

        if (init_err.empty()) {
            init_err = "Failed to initialize Vulkan swapchain for window surface.";
        }
        init_err.insert(0, params.software_icd_manifest ? "Bundled software Vulkan: " : "System Vulkan: ");
        params.atlas = FontAtlas{};
        finish_and_mark_surface_released(true, RenderEventKind::InitFailed, std::move(init_err));
        return;
    }

    // Font atlas has been uploaded to the GPU; release CPU pixel buffer outside any lock.
    params.atlas = FontAtlas{};

    // Never publish Ready if shutdown was already requested while initialize() ran.
    bool shutdown_after_init = false;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex_);
        shutdown_after_init = shutdown_requested_;
    }
    if (shutdown_after_init) {
        renderer.shutdown();
        finish_and_mark_surface_released(false, RenderEventKind::SurfaceReleased, {});
        return;
    }

    {
        RenderEvent ready{};
        ready.kind = RenderEventKind::Ready;
        ready.message = renderer.device_name();
        ready.max_preview_texture_dimension = renderer.max_preview_texture_dimension();
        push_event(std::move(ready));
    }
    if (std::string init_warn = renderer.take_nonfatal_warning(); !init_warn.empty()) {
        RenderEvent warn_ev{};
        warn_ev.kind = RenderEventKind::NonFatalError;
        warn_ev.message = std::move(init_warn);
        push_event(std::move(warn_ev));
    }

    // Single retained latest scene across transient PresentStatus::RetryNeeded attempts so a
    // stationary window never remains blank after OUT_OF_DATE / TIMEOUT, while immediately
    // preempted by any newer scene, resize, preview texture update, or shutdown.
    bool has_retry_frame = false;
    FrameScene retry_frame;
    uint64_t retry_frame_resize_seq = 0;
    uint64_t retry_frame_seq = 0;
    uint32_t consecutive_retries = 0;
    std::chrono::steady_clock::time_point next_retry_at{};

    // Bounded retirement follow-up state (ONLY active while retired_swapchain_count() > 0):
    //   - On legacy Vulkan 1.1 WSI (no maintenance1 present fences), retains the last presented
    //     scene to present strictly bounded proof frames (<= fallback_proof_frame_budget()) so a
    //     single-frame resize + idle (including quick G -> G+1 resizes) can still reach real
    //     re-acquisition fence proof on the active generation.
    //   - Once proof fences on a strictly newer generation or maintenance1 present fences are in
    //     flight, performs strictly bounded non-redraw reap polls (<= kMaxBoundedReapPolls,
    //     16 ms apart) then sleeps forever.
    constexpr uint32_t kMaxBoundedReapPolls = 8u;
    bool has_proof_scene = false;
    FrameScene proof_scene;
    uint64_t proof_scene_resize_seq = 0;
    uint64_t proof_scene_frame_seq = 0;
    uint64_t proof_target_gen_id = 0;
    uint32_t proof_frames_sent = 0;
    uint32_t reap_polls_sent = kMaxBoundedReapPolls;
    std::chrono::steady_clock::time_point next_followup_at{};

    auto clear_proof_state = [&](FrameScene& out_discard) noexcept {
        if (has_proof_scene) {
            out_discard = std::move(proof_scene);
            has_proof_scene = false;
            proof_scene_resize_seq = 0;
            proof_scene_frame_seq = 0;
        }
        proof_target_gen_id = 0;
        proof_frames_sent = 0;
    };

    // Stage 2: Event-driven render loop; sleeps indefinitely on condition variable when idle
    // (zero idle redraw, zero spin; uses event-driven wait_until only while retrying a
    // retained latest scene or running strictly bounded swapchain retirement follow-up).
    for (;;) {
        bool do_shutdown = false;
        bool has_resize = false;
        uint32_t resize_w = 0;
        uint32_t resize_h = 0;
        PreviewTextureUpdates preview_ops;
        std::optional<ViewportCaptureRequest> capture_req;
        bool has_frame = false;
        bool is_proof_frame = false;
        bool do_reap_only = false;
        uint64_t frame_resize_seq = 0;
        uint64_t frame_seq = 0;
        FrameScene frame;
        FrameScene discarded_frame;
        FrameScene discarded_proof;

        const VulkanRenderer::RetirementFollowup followup_before_wait = renderer.retirement_followup();
        const uint32_t proof_budget = renderer.fallback_proof_frame_budget();
        const bool want_proof_frame = !has_retry_frame
            && has_proof_scene
            && followup_before_wait == VulkanRenderer::RetirementFollowup::PresentProofFrame
            && proof_frames_sent < proof_budget;
        const bool want_reap_poll = !has_retry_frame
            && !want_proof_frame
            && followup_before_wait == VulkanRenderer::RetirementFollowup::WaitReap
            && reap_polls_sent < kMaxBoundedReapPolls;

        // Release retained proof scene immediately once no longer needed.
        if (has_proof_scene && !want_proof_frame) {
            clear_proof_state(discarded_proof);
            discarded_proof = FrameScene{};
        }

        {
            std::unique_lock<std::mutex> lock(mailbox_mutex_);
            auto has_immediate_work = [this]() noexcept {
                return shutdown_requested_
                    || resize_dirty_
                    || has_preview_updates(pending_preview_updates_)
                    || pending_capture_.has_value()
                    || (has_pending_scene_ && latest_resize_w_ > 0 && latest_resize_h_ > 0);
            };

            if (has_retry_frame) {
                const bool retry_stale = shutdown_requested_
                    || resize_dirty_
                    || latest_resize_seq_ != retry_frame_resize_seq
                    || latest_resize_w_ == 0
                    || latest_resize_h_ == 0
                    || has_pending_scene_
                    || (!retry_frame.preview_draws.empty() && has_preview_updates(pending_preview_updates_));
                if (!retry_stale) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now < next_retry_at) {
                        mailbox_cv_.wait_until(lock, next_retry_at, has_immediate_work);
                    }
                }
            } else if (want_proof_frame || want_reap_poll) {
                if (!has_immediate_work()) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now < next_followup_at) {
                        mailbox_cv_.wait_until(lock, next_followup_at, has_immediate_work);
                    }
                }
            } else {
                // Pure idle sleep: zero wakeups, zero redraws, 0% CPU.
                mailbox_cv_.wait(lock, has_immediate_work);
            }

            if (shutdown_requested_) {
                do_shutdown = true;
                if (has_pending_scene_) {
                    frame = std::move(pending_scene_);
                    has_pending_scene_ = false;
                    pending_scene_resize_seq_ = 0;
                    pending_scene_frame_seq_ = 0;
                }
                if (has_retry_frame) {
                    discarded_frame = std::move(retry_frame);
                    has_retry_frame = false;
                    retry_frame_resize_seq = 0;
                    retry_frame_seq = 0;
                }
                clear_proof_state(discarded_proof);
                preview_ops = std::exchange(pending_preview_updates_, {});
                capture_req = std::exchange(pending_capture_, std::nullopt);
            } else {
                if (resize_dirty_) {
                    has_resize = true;
                    resize_w = latest_resize_w_;
                    resize_h = latest_resize_h_;
                    resize_dirty_ = false;
                    clear_proof_state(discarded_proof);
                    reap_polls_sent = kMaxBoundedReapPolls;
                }

                preview_ops = std::exchange(pending_preview_updates_, {});

                if (pending_capture_.has_value()) {
                    capture_req = std::move(pending_capture_);
                    pending_capture_.reset();
                }

                if (has_pending_scene_) {
                    // A newer scene preempts any retained retry or proof scene immediately.
                    if (has_retry_frame) {
                        discarded_frame = std::move(retry_frame);
                        has_retry_frame = false;
                        retry_frame_resize_seq = 0;
                        retry_frame_seq = 0;
                        consecutive_retries = 0;
                    }
                    clear_proof_state(discarded_proof);
                    reap_polls_sent = kMaxBoundedReapPolls;

                    if (latest_resize_w_ == 0
                        || latest_resize_h_ == 0
                        || pending_scene_resize_seq_ != latest_resize_seq_
                        || pending_scene_.viewport_width != latest_resize_w_
                        || pending_scene_.viewport_height != latest_resize_h_) {
                        // Drop stale or zero-size frame outside the lock.
                        frame = std::move(pending_scene_);
                        has_pending_scene_ = false;
                        pending_scene_resize_seq_ = 0;
                        pending_scene_frame_seq_ = 0;
                    } else {
                        has_frame = true;
                        frame = std::move(pending_scene_);
                        frame_resize_seq = pending_scene_resize_seq_;
                        frame_seq = pending_scene_frame_seq_;
                        has_pending_scene_ = false;
                        pending_scene_resize_seq_ = 0;
                        pending_scene_frame_seq_ = 0;
                    }
                } else if (has_retry_frame) {
                    // Preempt retained retry scene if resized, minimized, or superseded.
                    if (latest_resize_w_ == 0
                        || latest_resize_h_ == 0
                        || retry_frame_resize_seq != latest_resize_seq_
                        || retry_frame.viewport_width != latest_resize_w_
                        || retry_frame.viewport_height != latest_resize_h_) {
                        discarded_frame = std::move(retry_frame);
                        has_retry_frame = false;
                        retry_frame_resize_seq = 0;
                        retry_frame_seq = 0;
                        consecutive_retries = 0;
                    } else if (std::chrono::steady_clock::now() >= next_retry_at) {
                        has_frame = true;
                        frame = std::move(retry_frame);
                        frame_resize_seq = retry_frame_resize_seq;
                        frame_seq = retry_frame_seq;
                        has_retry_frame = false;
                        retry_frame_resize_seq = 0;
                        retry_frame_seq = 0;
                    }
                } else if (want_proof_frame) {
                    if (latest_resize_w_ == 0
                        || latest_resize_h_ == 0
                        || proof_scene_resize_seq != latest_resize_seq_
                        || proof_scene.viewport_width != latest_resize_w_
                        || proof_scene.viewport_height != latest_resize_h_) {
                        clear_proof_state(discarded_proof);
                    } else if (std::chrono::steady_clock::now() >= next_followup_at) {
                        has_frame = true;
                        is_proof_frame = true;
                        frame = std::move(proof_scene);
                        frame_resize_seq = proof_scene_resize_seq;
                        frame_seq = proof_scene_frame_seq;
                        has_proof_scene = false;
                        proof_scene_resize_seq = 0;
                        proof_scene_frame_seq = 0;
                        ++proof_frames_sent;
                    }
                } else if (want_reap_poll && std::chrono::steady_clock::now() >= next_followup_at) {
                    do_reap_only = true;
                }
            }
        }

        // Destroy any superseded/stale scene buffers strictly outside mailbox_mutex_.
        discarded_frame = FrameScene{};
        discarded_proof = FrameScene{};

        if (do_shutdown) {
            frame = FrameScene{};
            capture_req.reset();
            break;
        }

        if (has_resize) {
            renderer.notify_resize(resize_w, resize_h);
            if (resize_w == 0 || resize_h == 0) {
                renderer.reap_retired_resources();
                if (renderer.retirement_followup() == VulkanRenderer::RetirementFollowup::WaitReap) {
                    reap_polls_sent = 0u;
                    next_followup_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(16);
                }
            }
        }

        // Apply atomic preview texture Clear / Upload strictly on this owner thread BEFORE
        // presenting `frame`, so an old texture can never flash after a doc switch or clear.
        // VulkanRenderer tracks exact staged/prepared/active generations internally; failed
        // uploads never mark the requested generation active.
        for (uint32_t index = 0; index < preview_ops.size(); ++index) {
            auto& op = preview_ops[index];
            if (op.kind == PreviewTextureOpKind::None) continue;
            if (op.kind == PreviewTextureOpKind::Clear) {
                renderer.clear_preview_image(index);
                continue;
            }
            std::string upload_err;
            if (!op.image || !renderer.upload_preview_image(std::move(*op.image), op.generation, upload_err, index)) {
                renderer.clear_preview_image(index);
                if (renderer.has_fatal_error()) {
                    if (upload_err.empty()) {
                        upload_err = "Vulkan preview upload encountered a fatal device error.";
                    }
                    frame = FrameScene{};
                    retry_frame = FrameScene{};
                    proof_scene = FrameScene{};
                    renderer.shutdown();
                    finish_and_mark_surface_released(true, RenderEventKind::FatalError, std::move(upload_err));
                    return;
                }
                if (!upload_err.empty()) {
                    RenderEvent ev{};
                    ev.kind = RenderEventKind::NonFatalError;
                    ev.message = std::move(upload_err);
                    push_event(std::move(ev));
                }
            }
        }
        if (has_preview_updates(preview_ops)
            && renderer.retirement_followup() == VulkanRenderer::RetirementFollowup::WaitReap) {
            reap_polls_sent = 0u;
            next_followup_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(16);
        }

        // Execute any offscreen viewport capture request strictly on this Vulkan owner thread
        // without touching the live swapchain.
        if (capture_req.has_value()) {
            ViewportCaptureRequest req = std::move(*capture_req);
            capture_req.reset();

            OffscreenCaptureResult cap = renderer.render_offscreen_tiles_bgra8(
                req.total_width, req.total_height, req.tiles
            );
            req.tiles.clear();

            if (renderer.has_fatal_error()) {
                std::string fatal_msg = cap.error.empty()
                    ? std::string("Vulkan device error during offscreen viewport export.")
                    : std::move(cap.error);
                frame = FrameScene{};
                retry_frame = FrameScene{};
                proof_scene = FrameScene{};
                renderer.shutdown();
                finish_and_mark_surface_released(true, RenderEventKind::FatalError, std::move(fatal_msg));
                return;
            }
            if (!cap.cancelled) {
                RenderEvent ev{};
                ev.kind = RenderEventKind::ViewportCaptured;
                ev.capture_request_id = req.request_id;
                ev.capture_ok = cap.ok;
                ev.capture_width = cap.width;
                ev.capture_height = cap.height;
                ev.capture_bgra_pixels = std::move(cap.bgra_pixels);
                ev.message = std::move(cap.error);
                push_event(std::move(ev));
            }
        }

        if (do_reap_only && !has_frame) {
            renderer.reap_retired_resources();
            if (renderer.has_fatal_error()) {
                frame = FrameScene{};
                retry_frame = FrameScene{};
                proof_scene = FrameScene{};
                renderer.shutdown();
                finish_and_mark_surface_released(
                    true,
                    RenderEventKind::FatalError,
                    "Vulkan device was lost while reaping retired swapchains."
                );
                return;
            }
            ++reap_polls_sent;
            if (renderer.retirement_followup() == VulkanRenderer::RetirementFollowup::WaitReap
                && reap_polls_sent < kMaxBoundedReapPolls) {
                next_followup_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(16);
            } else {
                reap_polls_sent = kMaxBoundedReapPolls;
            }
            continue;
        }

        if (!has_frame) {
            frame = FrameScene{};
            continue;
        }

        // Re-check immediately before present_frame_ex to avoid presenting a stale frame or
        // touching WSI if a resize/minimize/shutdown, newer scene, or preview mutation raced.
        bool refresh_text_display_settings = false;
        {
            std::lock_guard<std::mutex> lock(mailbox_mutex_);
            if (shutdown_requested_) {
                do_shutdown = true;
            } else if (resize_dirty_
                       || latest_resize_seq_ != frame_resize_seq
                       || latest_resize_w_ == 0
                       || latest_resize_h_ == 0
                       || has_pending_scene_
                       || (!frame.preview_draws.empty() && has_preview_updates(pending_preview_updates_))) {
                has_frame = false;
            } else {
                refresh_text_display_settings = std::exchange(text_display_settings_dirty_, false);
            }
        }
        if (do_shutdown) {
            frame = FrameScene{};
            retry_frame = FrameScene{};
            proof_scene = FrameScene{};
            break;
        }
        if (!has_frame) {
            frame = FrameScene{};
            consecutive_retries = 0;
            continue;
        }

        std::string vk_err;
        bool viewer_composition_skipped = false;
        if (refresh_text_display_settings) renderer.invalidate_text_display_settings();
        const auto attempt_start = std::chrono::steady_clock::now();
        const PresentStatus st = renderer.present_frame_ex(
            frame, nullptr, vk_err, VulkanRenderer::kDefaultAcquireTimeoutNs, &viewer_composition_skipped
        );
        const auto attempt_elapsed = std::chrono::steady_clock::now() - attempt_start;

        switch (st) {
            case PresentStatus::Presented: {
                if (std::string text_warn = renderer.take_nonfatal_warning(); !text_warn.empty()) {
                    RenderEvent warn_ev{};
                    warn_ev.kind = RenderEventKind::NonFatalError;
                    warn_ev.message = std::move(text_warn);
                    push_event(std::move(warn_ev));
                }
                consecutive_retries = 0;
                if (frame_seq > 0) {
                    const uint64_t prev_seq = last_presented_frame_seq_.load(std::memory_order_relaxed);
                    if (frame_seq > prev_seq) {
                        if (frame.maximized_viewer) {
                            std::lock_guard lock(mailbox_mutex_);
                            last_presented_viewer_ = PresentedViewer{
                                frame_seq, frame.maximized_viewer->pose, !viewer_composition_skipped};
                        }
                        last_presented_frame_seq_.store(frame_seq, std::memory_order_release);
                        if (present_wake_enabled_.load(std::memory_order_acquire)) notify_ui();
                    }
                }
                const uint64_t active_gen_id = renderer.active_swapchain_generation_id();
                if (active_gen_id != proof_target_gen_id) {
                    proof_target_gen_id = active_gen_id;
                    proof_frames_sent = 0;
                }
                const auto followup = renderer.retirement_followup();
                if (followup == VulkanRenderer::RetirementFollowup::PresentProofFrame) {
                    const uint32_t budget = renderer.fallback_proof_frame_budget();
                    if (proof_frames_sent < budget) {
                        // Retain ONLY this single last-presented scene to drive strictly bounded
                        // proof frames on legacy 1.1 WSI until real re-acquisition fence proof.
                        has_proof_scene = true;
                        proof_scene = std::move(frame);
                        proof_scene_resize_seq = frame_resize_seq;
                        proof_scene_frame_seq = frame_seq;
                        next_followup_at = std::chrono::steady_clock::now();
                    } else {
                        frame = FrameScene{};
                    }
                    reap_polls_sent = kMaxBoundedReapPolls;
                } else if (followup == VulkanRenderer::RetirementFollowup::WaitReap) {
                    frame = FrameScene{};
                    reap_polls_sent = 0;
                    next_followup_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(16);
                } else {
                    frame = FrameScene{};
                    proof_target_gen_id = 0;
                    proof_frames_sent = 0;
                    reap_polls_sent = kMaxBoundedReapPolls;
                }
                break;
            }

            case PresentStatus::SkippedMinimized:
                consecutive_retries = 0;
                proof_target_gen_id = 0;
                proof_frames_sent = 0;
                reap_polls_sent = kMaxBoundedReapPolls;
                frame = FrameScene{};
                break;

            case PresentStatus::Cancelled:
                consecutive_retries = 0;
                frame = FrameScene{};
                break;

            case PresentStatus::PreviewError: {
                // Non-fatal preview lazy-init/upload error occurred BEFORE vkAcquireNextImageKHR.
                // Only the failed slot was cleared. The slot-generation check suppresses
                // that image when the same scene is presented again.
                consecutive_retries = 0;
                if (!vk_err.empty()) {
                    RenderEvent ev{};
                    ev.kind = RenderEventKind::NonFatalError;
                    ev.message = std::move(vk_err);
                    push_event(std::move(ev));
                }
                bool preempted = false;
                {
                    std::lock_guard<std::mutex> lock(mailbox_mutex_);
                    preempted = shutdown_requested_
                        || resize_dirty_
                        || latest_resize_seq_ != frame_resize_seq
                        || latest_resize_w_ == 0
                        || latest_resize_h_ == 0
                        || has_pending_scene_;
                }
                if (!preempted) {
                    has_retry_frame = true;
                    retry_frame = std::move(frame);
                    retry_frame_resize_seq = frame_resize_seq;
                    retry_frame_seq = frame_seq;
                    next_retry_at = std::chrono::steady_clock::now();
                } else {
                    frame = FrameScene{};
                }
                break;
            }

            case PresentStatus::RetryNeeded: {
                // Transient WSI timeout / OUT_OF_DATE / storm-coalescing delay: retain ONLY this
                // latest scene unless already preempted by shutdown, resize, or a newer scene.
                bool preempted = false;
                {
                    std::lock_guard<std::mutex> lock(mailbox_mutex_);
                    preempted = shutdown_requested_
                        || resize_dirty_
                        || latest_resize_seq_ != frame_resize_seq
                        || latest_resize_w_ == 0
                        || latest_resize_h_ == 0
                        || has_pending_scene_;
                }
                if (preempted) {
                    consecutive_retries = 0;
                    frame = FrameScene{};
                } else if (is_proof_frame) {
                    // For a legacy proof frame, stay strictly within proof_budget and back off.
                    const uint32_t budget = renderer.fallback_proof_frame_budget();
                    if (proof_frames_sent < budget) {
                        ++consecutive_retries;
                        std::chrono::milliseconds delay{2};
                        if (attempt_elapsed < std::chrono::milliseconds(4)) {
                            const uint32_t shift = std::min<uint32_t>(consecutive_retries - 1u, 3u);
                            delay = std::chrono::milliseconds(2u << shift);
                        }
                        has_proof_scene = true;
                        proof_scene = std::move(frame);
                        proof_scene_resize_seq = frame_resize_seq;
                        proof_scene_frame_seq = frame_seq;
                        next_followup_at = std::chrono::steady_clock::now() + delay;
                    } else {
                        consecutive_retries = 0;
                        frame = FrameScene{};
                    }
                } else {
                    ++consecutive_retries;
                    // Event-driven backoff: if present_frame_ex returned immediately (e.g. rapid
                    // OUT_OF_DATE or storm settle), step 2ms -> 4ms -> 8ms -> 16ms so we never
                    // spin CPU while still preempting instantaneously on any mailbox event.
                    std::chrono::milliseconds delay{1};
                    if (attempt_elapsed < std::chrono::milliseconds(4)) {
                        const uint32_t shift = std::min<uint32_t>(consecutive_retries - 1u, 3u);
                        delay = std::chrono::milliseconds(2u << shift); // 2, 4, 8, 16 ms
                    }
                    has_retry_frame = true;
                    retry_frame = std::move(frame);
                    retry_frame_resize_seq = frame_resize_seq;
                    retry_frame_seq = frame_seq;
                    next_retry_at = std::chrono::steady_clock::now() + delay;
                }
                break;
            }

            case PresentStatus::FatalError: {
                consecutive_retries = 0;
                frame = FrameScene{};
                retry_frame = FrameScene{};
                proof_scene = FrameScene{};
                bool shutting_down = false;
                {
                    std::lock_guard<std::mutex> lock(mailbox_mutex_);
                    shutting_down = shutdown_requested_;
                }
                if (shutting_down) {
                    renderer.shutdown();
                    finish_and_mark_surface_released(false, RenderEventKind::SurfaceReleased, {});
                    return;
                }
                if (vk_err.empty()) {
                    vk_err = "Vulkan device or swapchain failure.";
                }
                // Release device/swapchain/surface on this owner thread BEFORE signaling fatal
                // error so the UI thread never blocks message dispatch on active WSI.
                renderer.shutdown();
                finish_and_mark_surface_released(true, RenderEventKind::FatalError, std::move(vk_err));
                return;
            }
        }
    }

    // Normal shutdown path: destroy device/swapchain/surface on this owner thread, then notify UI.
    retry_frame = FrameScene{};
    proof_scene = FrameScene{};
    renderer.shutdown();
    finish_and_mark_surface_released(false, RenderEventKind::SurfaceReleased, {});
}

} // namespace cn::app
