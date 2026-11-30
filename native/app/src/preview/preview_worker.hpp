#pragma once

#include "backend/http_client.hpp"
#include "core/json.hpp"
#include "preview/preview_types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace cn::app::preview {

enum class PreviewSubmitStatus : uint8_t {
    Queued,
    ClearedOutput,
    IgnoredNonImage,
    IgnoredWrongTarget,
    StaleRevision,
    RejectedInvalidPayload,
    RejectedTooLarge,
    Stopped,
};

struct PreviewReadyUpdate {
    enum class Kind : uint8_t {
        None,
        ImageReady,
        OutputCleared,
        DecodeError,
    };

    Kind kind = Kind::None;
    uint64_t generation = 0; // monotonic generation snapshot to compare against ready_generation()
    PreviewProducerIdentity producer;
    DecodedPreviewImage image;
    std::string error;
    bool expired_410 = false;       // true when HandleV1 POST /preview/image returned HTTP 410 (handle-wide)
    int http_status = 0;            // HTTP status code for HandleV1 errors (e.g. 410 handle-wide, 422 tier-only)
    uint32_t failed_tier_width = 0; // requested tier dimensions associated with DecodeError
    uint32_t failed_tier_height = 0;
};

// Persistent on-demand background preview fetcher & WIC decoder with a latest-only work mailbox.
// Guarantees:
//   - Zero threads spawned until the first valid preview decode/fetch job is submitted.
//   - At most ONE persistent worker thread (reuses COM + IWICImagingFactory across frames).
//   - Latest-only mailbox coalesces continuous resize/zoom/generator updates (never buffers backlogs).
//   - Promptly cancels in-flight loopback HTTP sockets when superseded by a newer job, context change,
//     clear, or shutdown (always cancelling HttpCancelToken outside internal mutexes).
//   - Double-barrier stale rejection (worker-side and consumer-side) by producer node/output,
//     immutable preview handle/output version, and document/run/selection revision.
//   - Never performs HTTP I/O, decode, or disk waits on the UI or SSE thread.
//   - Never holds any raw BackendManager reference; receives only cheap immutable port/token/handle metadata.
//   - Clean stop & thread join in stop() / destructor.
class PreviewWorker {
public:
    using NotifyCallback = std::function<void()>;

    PreviewWorker() = default;
    ~PreviewWorker();
    PreviewWorker(const PreviewWorker&) = delete;
    PreviewWorker& operator=(const PreviewWorker&) = delete;

    // Called on the worker/submitter thread (never under internal locks) when a decoded image,
    // output-clear, or decode error becomes available for the UI thread to poll.
    void set_notify_callback(NotifyCallback cb);

    // Configures decode size, memory safety bounds, and HTTP fetch timeouts.
    void set_limits(const PreviewLimits& limits);
    PreviewLimits limits() const;

    // Updates active document/run/selection revisions and target filter.
    // Immediately discards stale pending/ready items and cancels any superseded in-flight socket
    // when identity or revisions change. Non-blocking: never waits on an in-flight decode.
    void set_context(const PreviewContext& ctx);
    PreviewContext context() const;

    // Discards any pending job, unconsumed ready image, and pending error, and cancels any
    // in-flight HTTP fetch without stopping the persistent worker thread.
    void clear_pending_and_ready();

    // Promptly cancels any currently in-flight loopback HTTP fetch (outside internal locks).
    void cancel_in_flight();

    // Ingests a legacy data-URL backend "node-broadcast" SSE JSON object directly.
    // Performs zero-copy tier selection and enqueues ONLY the selected tier into the latest-only mailbox.
    // Optional expected_doc_rev / expected_run_rev reject late SSE events from an earlier graph/run.
    PreviewSubmitStatus submit_broadcast(
        const JsonValue& broadcast_data,
        std::optional<uint64_t> expected_doc_rev = std::nullopt,
        std::optional<uint64_t> expected_run_rev = std::nullopt
    );

    // Direct submission of a pre-selected PreviewDecodeRequest (HandleV1 or LegacyDataUrl).
    // Overwrites any unstarted pending job, clears superseded unpolled outcomes, and cancels in-flight sockets.
    PreviewSubmitStatus submit_request(PreviewDecodeRequest request);

    // Lock-free generation counter bumped whenever poll_update() has new data to consume.
    uint64_t ready_generation() const noexcept {
        return ready_generation_.load(std::memory_order_acquire);
    }

    // Non-blocking UI-thread poll: retrieves the latest ready image, output-clear, or decode error
    // iff its producer/revisions still match expected_ctx.
    PreviewReadyUpdate poll_update(const PreviewContext& expected_ctx);

    PreviewWorkerStats stats() const;
    bool is_worker_running() const noexcept {
        return worker_running_.load(std::memory_order_acquire);
    }

    // Cleanly cancels any in-flight fetch, stops, and joins the persistent worker thread. Idempotent.
    void stop();

private:
    void worker_loop();
    void ensure_worker_started_locked();

    mutable std::mutex mutex_;
    std::condition_variable cv_;

    PreviewContext context_{};
    PreviewLimits limits_{};
    NotifyCallback notify_cb_;

    // Latest-only single-slot input mailbox.
    std::optional<PreviewDecodeRequest> pending_job_;

    // Shared cancellation handle for the currently running HandleV1 socket (cancelled outside mutex_).
    std::shared_ptr<HttpCancelToken> active_fetch_cancel_;

    // Single generation-tagged latest-only published outcome (ImageReady, OutputCleared, or DecodeError).
    // Prevents an unpolled older image from ever overriding or dropping a newer result/error.
    PreviewReadyUpdate published_{};

    // Tracks the producer that most recently matched auto-follow mode so unrelated
    // non-image nodes broadcasting null outputs cannot clear another node's preview.
    std::string last_active_node_id_;
    std::optional<int> last_active_output_id_;

    uint64_t next_sequence_ = 0;
    uint64_t latest_valid_sequence_ = 0;
    std::atomic<uint64_t> ready_generation_{0};
    std::atomic<bool> worker_running_{false};

    bool worker_started_ = false;
    bool stop_requested_ = false;
    std::thread worker_thread_;

    PreviewWorkerStats stats_{};
};

} // namespace cn::app::preview
