#include "preview/preview_worker.hpp"

#include "preview/preview_payload.hpp"
#include "preview/wic_decoder.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <utility>

namespace cn::app::preview {
namespace {

std::string normalize_mime_type(std::string_view header_val) {
    if (const size_t semi = header_val.find(';'); semi != std::string_view::npos) {
        header_val = header_val.substr(0, semi);
    }
    while (!header_val.empty()
        && (header_val.front() == ' ' || header_val.front() == '\t'
            || header_val.front() == '\r' || header_val.front() == '\n')) {
        header_val.remove_prefix(1);
    }
    while (!header_val.empty()
        && (header_val.back() == ' ' || header_val.back() == '\t'
            || header_val.back() == '\r' || header_val.back() == '\n')) {
        header_val.remove_suffix(1);
    }
    std::string lower;
    lower.reserve(header_val.size());
    for (unsigned char c : header_val) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    return lower;
}

std::string extract_backend_error_message(std::string_view body) {
    if (body.empty() || body.size() > 16384u) {
        return {};
    }
    const JsonParseResult parsed = parse_json(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        return {};
    }
    if (const JsonValue* err_v = parsed.value.find("error"); err_v && err_v->is_string() && !err_v->as_string().empty()) {
        return err_v->as_string();
    }
    if (const JsonValue* msg_v = parsed.value.find("message"); msg_v && msg_v->is_string() && !msg_v->as_string().empty()) {
        return msg_v->as_string();
    }
    return {};
}

} // namespace

PreviewWorker::~PreviewWorker() {
    stop();
}

void PreviewWorker::set_notify_callback(NotifyCallback cb) {
    std::lock_guard<std::mutex> lock(mutex_);
    notify_cb_ = std::move(cb);
}

void PreviewWorker::set_limits(const PreviewLimits& limits) {
    std::lock_guard<std::mutex> lock(mutex_);
    limits_ = limits;
}

PreviewLimits PreviewWorker::limits() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return limits_;
}

void PreviewWorker::set_context(const PreviewContext& ctx) {
    std::shared_ptr<HttpCancelToken> to_cancel;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool identity_changed = !context_.same_target_and_revisions(ctx);
        context_ = ctx;

        if (identity_changed) {
            latest_valid_sequence_ = ++next_sequence_;
            if (pending_job_.has_value() && !pending_job_->producer.matches_context(context_)) {
                pending_job_.reset();
                ++stats_.stale_dropped;
            }
            if (published_.kind != PreviewReadyUpdate::Kind::None
                && !published_.producer.matches_context(context_)) {
                if (published_.kind == PreviewReadyUpdate::Kind::ImageReady) {
                    ++stats_.stale_dropped;
                }
                published_ = PreviewReadyUpdate{};
            }
            to_cancel = active_fetch_cancel_;
            last_active_node_id_.clear();
            last_active_output_id_.reset();
        }
    }
    if (to_cancel) {
        to_cancel->cancel();
    }
}

PreviewContext PreviewWorker::context() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return context_;
}

void PreviewWorker::clear_pending_and_ready() {
    std::shared_ptr<HttpCancelToken> to_cancel;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        latest_valid_sequence_ = ++next_sequence_;
        pending_job_.reset();
        published_ = PreviewReadyUpdate{};
        last_active_node_id_.clear();
        last_active_output_id_.reset();
        to_cancel = active_fetch_cancel_;
    }
    if (to_cancel) {
        to_cancel->cancel();
    }
}

void PreviewWorker::cancel_in_flight() {
    std::shared_ptr<HttpCancelToken> to_cancel;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        to_cancel = active_fetch_cancel_;
    }
    if (to_cancel) {
        to_cancel->cancel();
    }
}

void PreviewWorker::ensure_worker_started_locked() {
    if (worker_started_ || stop_requested_) {
        return;
    }
    std::thread spawned([this]() { worker_loop(); });
    worker_thread_ = std::move(spawned);
    worker_started_ = true;
    worker_running_.store(true, std::memory_order_release);
}

PreviewSubmitStatus PreviewWorker::submit_broadcast(
    const JsonValue& broadcast_data,
    std::optional<uint64_t> expected_doc_rev,
    std::optional<uint64_t> expected_run_rev
) {
    PreviewContext ctx;
    PreviewLimits lim;
    std::string active_node;
    std::optional<int> active_output;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_requested_) {
            return PreviewSubmitStatus::Stopped;
        }
        if ((expected_doc_rev.has_value() && *expected_doc_rev != context_.document_revision)
            || (expected_run_rev.has_value() && *expected_run_rev != context_.run_revision)) {
            ++stats_.stale_dropped;
            return PreviewSubmitStatus::StaleRevision;
        }
        ctx = context_;
        lim = limits_;
        active_node = last_active_node_id_;
        active_output = last_active_output_id_;
    }

    // Zero-copy parse outside internal mutex.
    const ParsedNodeBroadcastView view = parse_node_broadcast_view(broadcast_data, lim);
    if (!view.valid_envelope) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.ignored_non_image;
        return PreviewSubmitStatus::IgnoredNonImage;
    }

    if (!ctx.target_node_id.empty() && view.node_id != ctx.target_node_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.ignored_wrong_target;
        return PreviewSubmitStatus::IgnoredWrongTarget;
    }

    const ParsedImageOutputView* selected_out = select_broadcast_output_view(view, ctx.target_output_id);
    if (selected_out == nullptr) {
        // Check if the watched output was explicitly cleared to null in this broadcast.
        std::optional<int> cleared_id;
        if (ctx.target_output_id.has_value()) {
            const auto it = std::find(
                view.cleared_output_ids.begin(),
                view.cleared_output_ids.end(),
                *ctx.target_output_id
            );
            if (it != view.cleared_output_ids.end()) {
                cleared_id = *it;
            }
        } else if (view.outputs.empty() && !view.cleared_output_ids.empty()) {
            const bool matches_pinned = !ctx.target_node_id.empty() && view.node_id == ctx.target_node_id;
            const bool matches_active = !active_node.empty() && view.node_id == active_node;
            if (matches_active && active_output.has_value()) {
                const auto it = std::find(
                    view.cleared_output_ids.begin(),
                    view.cleared_output_ids.end(),
                    *active_output
                );
                if (it != view.cleared_output_ids.end()) {
                    cleared_id = *it;
                }
            } else if (matches_pinned) {
                cleared_id = view.cleared_output_ids.front();
            }
        }

        if (cleared_id.has_value()) {
            NotifyCallback cb;
            std::shared_ptr<HttpCancelToken> to_cancel;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_requested_) {
                    return PreviewSubmitStatus::Stopped;
                }
                if (!context_.same_target_and_revisions(ctx)) {
                    ++stats_.stale_dropped;
                    return PreviewSubmitStatus::StaleRevision;
                }
                PreviewProducerIdentity prod;
                prod.node_id = std::string(view.node_id);
                prod.output_id = *cleared_id;
                prod.document_revision = ctx.document_revision;
                prod.run_revision = ctx.run_revision;
                prod.selection_revision = ctx.selection_revision;
                prod.broadcast_sequence = ++next_sequence_;
                latest_valid_sequence_ = prod.broadcast_sequence;

                pending_job_.reset();
                published_ = PreviewReadyUpdate{};
                published_.kind = PreviewReadyUpdate::Kind::OutputCleared;
                published_.producer = std::move(prod);
                published_.generation = ready_generation_.fetch_add(1u, std::memory_order_release) + 1u;
                to_cancel = active_fetch_cancel_;
                ++stats_.cleared_outputs;
                cb = notify_cb_;
            }
            if (to_cancel) {
                to_cancel->cancel();
            }
            if (cb) {
                cb();
            }
            return PreviewSubmitStatus::ClearedOutput;
        }

        if (view.rejected_url_count > 0u) {
            NotifyCallback cb;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_requested_) {
                    return PreviewSubmitStatus::Stopped;
                }
                if (!context_.same_target_and_revisions(ctx)) {
                    ++stats_.stale_dropped;
                    return PreviewSubmitStatus::StaleRevision;
                }
                PreviewProducerIdentity prod;
                prod.node_id = std::string(view.node_id);
                prod.output_id = ctx.target_output_id.value_or(0);
                prod.document_revision = ctx.document_revision;
                prod.run_revision = ctx.run_revision;
                prod.selection_revision = ctx.selection_revision;
                prod.broadcast_sequence = ++next_sequence_;
                latest_valid_sequence_ = prod.broadcast_sequence;

                published_ = PreviewReadyUpdate{};
                published_.kind = PreviewReadyUpdate::Kind::DecodeError;
                published_.producer = std::move(prod);
                published_.error = view.first_rejection_reason.empty()
                    ? "Preview broadcast contained only invalid or disallowed preview entries."
                    : view.first_rejection_reason;
                published_.generation = ready_generation_.fetch_add(1u, std::memory_order_release) + 1u;
                ++stats_.rejected_invalid;
                cb = notify_cb_;
            }
            if (cb) {
                cb();
            }
            return PreviewSubmitStatus::RejectedInvalidPayload;
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (!view.outputs.empty()) {
            ++stats_.ignored_wrong_target;
            return PreviewSubmitStatus::IgnoredWrongTarget;
        }
        ++stats_.ignored_non_image;
        return PreviewSubmitStatus::IgnoredNonImage;
    }

    if (selected_out->transport == PreviewTransportKind::HandleV1) {
        // Handle-v1 requires backend_port + run_token (supplied via PreviewHost -> submit_request).
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.rejected_invalid;
        return PreviewSubmitStatus::RejectedInvalidPayload;
    }

    const ParsedPreviewTierView* chosen_tier = select_preview_tier_view(*selected_out, ctx.target_width_px, lim);
    if (chosen_tier == nullptr) {
        NotifyCallback cb;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_requested_) {
                return PreviewSubmitStatus::Stopped;
            }
            if (!context_.same_target_and_revisions(ctx)) {
                ++stats_.stale_dropped;
                return PreviewSubmitStatus::StaleRevision;
            }
            PreviewProducerIdentity prod;
            prod.node_id = std::string(view.node_id);
            prod.output_id = selected_out->output_id;
            prod.document_revision = ctx.document_revision;
            prod.run_revision = ctx.run_revision;
            prod.selection_revision = ctx.selection_revision;
            prod.broadcast_sequence = ++next_sequence_;
            latest_valid_sequence_ = prod.broadcast_sequence;

            published_ = PreviewReadyUpdate{};
            published_.kind = PreviewReadyUpdate::Kind::DecodeError;
            published_.producer = std::move(prod);
            published_.error = "No preview tier satisfies configured decode dimension/memory limits.";
            published_.generation = ready_generation_.fetch_add(1u, std::memory_order_release) + 1u;
            ++stats_.rejected_invalid;
            cb = notify_cb_;
        }
        if (cb) {
            cb();
        }
        return PreviewSubmitStatus::RejectedTooLarge;
    }

    PreviewDecodeRequest req;
    req.transport = PreviewTransportKind::LegacyDataUrl;
    req.producer.node_id = std::string(view.node_id);
    req.producer.output_id = selected_out->output_id;
    req.producer.document_revision = ctx.document_revision;
    req.producer.run_revision = ctx.run_revision;
    req.producer.selection_revision = ctx.selection_revision;
    req.source_width = selected_out->source_width;
    req.source_height = selected_out->source_height;
    req.source_channels = selected_out->source_channels;
    req.tier_width = chosen_tier->width;
    req.tier_height = chosen_tier->height;
    req.format = chosen_tier->format;
    req.data_url = std::make_shared<const std::string>(chosen_tier->data_url);

    return submit_request(std::move(req));
}

PreviewSubmitStatus PreviewWorker::submit_request(PreviewDecodeRequest request) {
    std::shared_ptr<HttpCancelToken> to_cancel;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_requested_) {
            return PreviewSubmitStatus::Stopped;
        }
        if (!request.producer.matches_context(context_)) {
            ++stats_.stale_dropped;
            return PreviewSubmitStatus::StaleRevision;
        }
        if (!request.is_valid_payload()) {
            ++stats_.rejected_invalid;
            return PreviewSubmitStatus::RejectedInvalidPayload;
        }
        if (request.transport == PreviewTransportKind::HandleV1) {
            if (!is_valid_preview_handle(request.preview_handle)) {
                ++stats_.rejected_invalid;
                return PreviewSubmitStatus::RejectedInvalidPayload;
            }
            if (!is_tier_dimensions_within_limits(request.tier_width, request.tier_height, limits_)) {
                ++stats_.rejected_invalid;
                return PreviewSubmitStatus::RejectedTooLarge;
            }
            if (request.producer.preview_handle.empty()) {
                request.producer.preview_handle = request.preview_handle;
            }
        }

        // Advance sequence and atomically clear any unpolled stale outcome so an older
        // unpolled image can never override or drop this newer request's result/error.
        // PreviewHost already coalesces exact live identity; never skip queuing against a
        // cancelled/invalidated in-flight socket.
        request.producer.broadcast_sequence = ++next_sequence_;
        latest_valid_sequence_ = request.producer.broadcast_sequence;
        last_active_node_id_ = request.producer.node_id;
        last_active_output_id_ = request.producer.output_id;

        if (published_.kind != PreviewReadyUpdate::Kind::None
            && published_.producer.broadcast_sequence < latest_valid_sequence_) {
            if (published_.kind == PreviewReadyUpdate::Kind::ImageReady) {
                ++stats_.stale_dropped;
            }
            published_ = PreviewReadyUpdate{};
        }

        if (pending_job_.has_value()) {
            ++stats_.coalesced; // latest-only mailbox overwrites older unstarted frame/tier
        }
        pending_job_ = std::move(request);
        ++stats_.submitted;

        // Cancel any superseded in-flight loopback socket outside mutex_.
        to_cancel = active_fetch_cancel_;

        ensure_worker_started_locked();
    }
    if (to_cancel) {
        to_cancel->cancel();
    }
    cv_.notify_one();
    return PreviewSubmitStatus::Queued;
}

PreviewReadyUpdate PreviewWorker::poll_update(const PreviewContext& expected_ctx) {
    std::lock_guard<std::mutex> lock(mutex_);
    PreviewReadyUpdate upd;
    upd.generation = ready_generation_.load(std::memory_order_relaxed);
    if (published_.kind == PreviewReadyUpdate::Kind::None) {
        return upd;
    }

    PreviewReadyUpdate candidate = std::move(published_);
    published_ = PreviewReadyUpdate{};
    if (candidate.producer.matches_context(expected_ctx)
        && candidate.producer.broadcast_sequence >= latest_valid_sequence_) {
        candidate.generation = upd.generation;
        return candidate;
    }
    ++stats_.stale_dropped;
    return upd;
}

PreviewWorkerStats PreviewWorker::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void PreviewWorker::stop() {
    std::thread to_join;
    std::shared_ptr<HttpCancelToken> to_cancel;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_requested_ = true;
        latest_valid_sequence_ = ++next_sequence_;
        notify_cb_ = nullptr;
        pending_job_.reset();
        published_ = PreviewReadyUpdate{};
        to_cancel = active_fetch_cancel_;
        to_join = std::move(worker_thread_);
    }
    if (to_cancel) {
        to_cancel->cancel();
    }
    cv_.notify_all();

    if (to_join.joinable()) {
        to_join.join();
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        active_fetch_cancel_.reset();
        worker_started_ = false;
        worker_running_.store(false, std::memory_order_release);
    }
}

void PreviewWorker::worker_loop() {
    WicDecoderSession decoder;
    std::string init_error;
    const bool decoder_ready = decoder.initialize(init_error);

    for (;;) {
        PreviewDecodeRequest job;
        PreviewLimits lim;
        std::shared_ptr<HttpCancelToken> cancel_tok;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() { return stop_requested_ || pending_job_.has_value(); });
            if (stop_requested_) {
                break;
            }
            job = std::move(*pending_job_);
            pending_job_.reset();
            lim = limits_;
            if (job.transport == PreviewTransportKind::HandleV1) {
                cancel_tok = std::make_shared<HttpCancelToken>();
                active_fetch_cancel_ = cancel_tok;
            } else {
                active_fetch_cancel_.reset();
            }
        }

        // Fetch (HandleV1) and WIC decode completely outside mutex_ (zero UI/SSE thread stalls).
        DecodedPreviewImage decoded;
        std::string err;
        bool ok = false;
        bool was_cancelled = false;
        bool is_expired_410 = false;
        int error_http_status = 0;
        bool counted_fetch_ok = false;
        bool counted_fetch_err = false;

        if (!decoder_ready) {
            err = init_error.empty() ? "WIC decoder failed to initialize on worker thread." : init_error;
        } else if (job.transport == PreviewTransportKind::HandleV1) {
            JsonValue req_obj = JsonValue::make_object();
            req_obj.set("token", job.run_token);
            req_obj.set("handle", job.preview_handle);
            req_obj.set("width", job.tier_width);
            req_obj.set("height", job.tier_height);
            const std::string req_body = req_obj.stringify_js();

            const HttpResponse resp = loopback_http_request(
                job.backend_port,
                "POST",
                "/preview/image",
                req_body,
                lim.fetch_connect_timeout_ms,
                lim.fetch_recv_timeout_ms,
                cancel_tok.get(),
                lim.max_encoded_bytes
            );

            if (resp.cancelled || (cancel_tok && cancel_tok->is_cancelled())) {
                was_cancelled = true;
            } else if (!resp.ok) {
                counted_fetch_err = true;
                err = resp.error.empty()
                    ? "Failed fetching preview image from local backend."
                    : resp.error;
            } else if (resp.status_code == 410) {
                is_expired_410 = true;
                error_http_status = 410;
                const std::string detail = extract_backend_error_message(resp.body);
                err = detail.empty()
                    ? "Preview image is no longer cached on the backend (expired or evicted)."
                    : detail;
            } else if (resp.status_code != 200) {
                counted_fetch_err = true;
                error_http_status = resp.status_code;
                const std::string detail = extract_backend_error_message(resp.body);
                if (!detail.empty()) {
                    err = detail;
                } else {
                    err = "Backend /preview/image rejected request (HTTP "
                        + std::to_string(resp.status_code) + ").";
                }
            } else {
                const std::string mime = normalize_mime_type(resp.header_value("content-type"));
                PreviewImageFormat actual_fmt = job.format;
                bool mime_ok = false;
                if (mime == "image/png") {
                    actual_fmt = PreviewImageFormat::Png;
                    mime_ok = true;
                } else if (mime == "image/jpeg") {
                    actual_fmt = PreviewImageFormat::Jpeg;
                    mime_ok = true;
                }

                if (!mime_ok) {
                    counted_fetch_err = true;
                    error_http_status = 200;
                    err = mime.empty()
                        ? "Backend /preview/image returned missing Content-Type."
                        : ("Backend /preview/image returned unexpected Content-Type '" + mime + "'.");
                } else if (actual_fmt != job.format) {
                    counted_fetch_err = true;
                    error_http_status = 200;
                    err = (job.format == PreviewImageFormat::Png)
                        ? ("Backend /preview/image returned Content-Type '" + mime + "' for advertised PNG tier.")
                        : ("Backend /preview/image returned Content-Type '" + mime + "' for advertised JPEG tier.");
                } else if (resp.body.empty()) {
                    counted_fetch_err = true;
                    error_http_status = 200;
                    err = "Backend /preview/image returned an empty image body.";
                } else if (cancel_tok && cancel_tok->is_cancelled()) {
                    was_cancelled = true;
                } else {
                    counted_fetch_ok = true;
                    ok = decoder.decode_encoded_request(
                        job,
                        reinterpret_cast<const uint8_t*>(resp.body.data()),
                        resp.body.size(),
                        actual_fmt,
                        lim,
                        decoded,
                        err
                    );
                    if (!ok) {
                        error_http_status = 200;
                    }
                }
            }
        } else {
            ok = decoder.decode_request(job, lim, decoded, err);
        }

        NotifyCallback cb;
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (active_fetch_cancel_ == cancel_tok) {
                active_fetch_cancel_.reset();
            }

            if (counted_fetch_ok) {
                ++stats_.fetched_ok;
            }
            if (was_cancelled) {
                ++stats_.fetch_cancelled;
                continue;
            }
            if (stop_requested_) {
                break;
            }
            if (!job.producer.matches_context(context_)
                || job.producer.broadcast_sequence < latest_valid_sequence_) {
                ++stats_.stale_dropped;
                continue;
            }
            if (published_.kind != PreviewReadyUpdate::Kind::None
                && job.producer.broadcast_sequence < published_.producer.broadcast_sequence) {
                ++stats_.stale_dropped;
                continue;
            }

            if (published_.kind == PreviewReadyUpdate::Kind::ImageReady) {
                ++stats_.unconsumed_replaced;
            }

            PreviewReadyUpdate outcome{};
            outcome.producer = job.producer;
            if (ok) {
                outcome.kind = PreviewReadyUpdate::Kind::ImageReady;
                outcome.image = std::move(decoded);
                ++stats_.decoded_ok;
            } else {
                outcome.kind = PreviewReadyUpdate::Kind::DecodeError;
                outcome.expired_410 = is_expired_410;
                outcome.http_status = error_http_status;
                outcome.failed_tier_width = job.tier_width;
                outcome.failed_tier_height = job.tier_height;
                outcome.error = err.empty() ? "Preview decode failed." : std::move(err);
                if (is_expired_410) {
                    ++stats_.fetch_expired_410;
                } else if (counted_fetch_err) {
                    ++stats_.fetch_errors;
                } else {
                    ++stats_.decode_errors;
                }
            }
            outcome.generation = ready_generation_.fetch_add(1u, std::memory_order_release) + 1u;
            published_ = std::move(outcome);
            cb = notify_cb_;
            should_notify = static_cast<bool>(cb);
        }

        if (should_notify) {
            cb();
        }
    }

    decoder.shutdown();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active_fetch_cancel_.reset();
    }
    worker_running_.store(false, std::memory_order_release);
}

} // namespace cn::app::preview
