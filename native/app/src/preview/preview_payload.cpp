#include "preview/preview_payload.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace cn::app::preview {
namespace {

char ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

bool starts_with_icase(std::string_view text, std::string_view prefix) noexcept {
    if (text.size() < prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (ascii_lower(text[i]) != ascii_lower(prefix[i])) {
            return false;
        }
    }
    return true;
}

bool parse_output_id_key(std::string_view key, int& out_id) noexcept {
    if (key.empty() || key.size() > 10u) {
        return false;
    }
    if (key.size() > 1u && key[0] == '0') {
        return false;
    }
    uint64_t val = 0;
    for (char ch : key) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10ULL + static_cast<uint64_t>(ch - '0');
        if (val > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            return false;
        }
    }
    out_id = static_cast<int>(val);
    return true;
}

bool json_positive_u32(const JsonValue* v, uint32_t max_val, uint32_t& out) noexcept {
    if (!v || !v->is_number()) {
        return false;
    }
    const double d = v->as_number();
    if (!std::isfinite(d) || d < 1.0 || d > static_cast<double>(max_val)) {
        return false;
    }
    if (std::floor(d) != d) {
        return false;
    }
    out = static_cast<uint32_t>(d);
    return true;
}

template <typename TierT, typename EligibleFn>
const TierT* select_tier_impl(
    const std::vector<TierT>& tiers,
    uint32_t target_width_px,
    EligibleFn&& is_eligible
) noexcept {
    auto better_largest = [](const TierT* candidate, const TierT* current) noexcept {
        if (!current) return true;
        if (candidate->width != current->width) return candidate->width > current->width;
        if (candidate->height != current->height) return candidate->height > current->height;
        return candidate->format == PreviewImageFormat::Png && current->format != PreviewImageFormat::Png;
    };

    auto better_smallest_ge = [](const TierT* candidate, const TierT* current) noexcept {
        if (!current) return true;
        if (candidate->width != current->width) return candidate->width < current->width;
        if (candidate->height != current->height) return candidate->height < current->height;
        return candidate->format == PreviewImageFormat::Png && current->format != PreviewImageFormat::Png;
    };

    const TierT* largest = nullptr;
    const TierT* smallest_ge = nullptr;

    for (const TierT& t : tiers) {
        if (!is_eligible(t)) {
            continue;
        }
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

} // namespace

bool is_valid_preview_handle(std::string_view handle) noexcept {
    if (handle.size() != 32u) {
        return false;
    }
    for (char ch : handle) {
        const bool is_digit = (ch >= '0' && ch <= '9');
        const bool is_lower_hex = (ch >= 'a' && ch <= 'f');
        if (!is_digit && !is_lower_hex) {
            return false;
        }
    }
    return true;
}

bool parse_preview_tier_format(std::string_view fmt, PreviewImageFormat& out_format) noexcept {
    if (fmt == "png") {
        out_format = PreviewImageFormat::Png;
        return true;
    }
    if (fmt == "jpeg") {
        out_format = PreviewImageFormat::Jpeg;
        return true;
    }
    return false;
}

bool parse_preview_data_url(
    std::string_view url,
    const PreviewLimits& limits,
    PreviewImageFormat& out_format,
    std::string_view& out_base64,
    std::string& out_error
) {
    if (url.empty()) {
        out_error = "Preview URL is empty.";
        return false;
    }
    if (url.size() > limits.max_data_url_chars) {
        out_error = "Preview data URL exceeds maximum configured size limit.";
        return false;
    }

    // Strict allowlist: ONLY inline base64 PNG or JPEG data URLs.
    // Explicitly refuses file://, http://, https://, filesystem paths, SVG, etc.
    static constexpr std::string_view kPngPrefix = "data:image/png;base64,";
    static constexpr std::string_view kJpgPrefix = "data:image/jpg;base64,";
    static constexpr std::string_view kJpegPrefix = "data:image/jpeg;base64,";

    size_t prefix_len = 0;
    if (starts_with_icase(url, kPngPrefix)) {
        out_format = PreviewImageFormat::Png;
        prefix_len = kPngPrefix.size();
    } else if (starts_with_icase(url, kJpgPrefix)) {
        out_format = PreviewImageFormat::Jpeg;
        prefix_len = kJpgPrefix.size();
    } else if (starts_with_icase(url, kJpegPrefix)) {
        out_format = PreviewImageFormat::Jpeg;
        prefix_len = kJpegPrefix.size();
    } else {
        out_error = "Rejected preview URL: only inline data:image/png;base64 or data:image/jpg;base64 URLs are allowed.";
        return false;
    }

    const std::string_view payload = url.substr(prefix_len);
    if (payload.empty()) {
        out_error = "Preview data URL has an empty base64 payload.";
        return false;
    }

    // Quick upper-bound check before allocating or decoding.
    const uint64_t approx_bytes = (static_cast<uint64_t>(payload.size()) / 4ULL) * 3ULL;
    if (approx_bytes > static_cast<uint64_t>(limits.max_encoded_bytes) + 3ULL) {
        // Exact non-whitespace length is checked during decode; only fast-reject when
        // payload cannot possibly fit unless mostly whitespace.
        size_t non_ws = 0;
        for (char c : payload) {
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                ++non_ws;
            }
        }
        const uint64_t exact_upper = (static_cast<uint64_t>(non_ws) / 4ULL) * 3ULL;
        if (exact_upper > static_cast<uint64_t>(limits.max_encoded_bytes) + 2ULL) {
            out_error = "Preview encoded payload exceeds maximum configured byte limit.";
            return false;
        }
    }

    out_base64 = payload;
    return true;
}

bool decode_preview_base64(
    std::string_view base64_payload,
    size_t max_decoded_bytes,
    std::vector<uint8_t>& out_bytes,
    std::string& out_error
) {
    out_bytes.clear();

    static constexpr std::array<int8_t, 256> kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) {
            t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
            t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
        }
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    if (base64_payload.empty() || max_decoded_bytes == 0u) {
        out_error = "Base64 payload is empty.";
        return false;
    }

    // Reserve a bounded initial capacity (never allocate unbounded memory from untrusted input length).
    const size_t est = (base64_payload.size() / 4u) * 3u;
    out_bytes.reserve(std::min(est, max_decoded_bytes));

    uint32_t quantum = 0;
    int q_chars = 0;
    int pad_count = 0;
    bool seen_pad = false;

    for (unsigned char ch : base64_payload) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        if (ch == '=') {
            seen_pad = true;
            ++pad_count;
            if (pad_count > 2) {
                out_bytes.clear();
                out_error = "Invalid base64 padding (more than two '=' characters).";
                return false;
            }
            continue;
        }
        if (seen_pad) {
            out_bytes.clear();
            out_error = "Invalid base64 data after '=' padding.";
            return false;
        }
        const int8_t val = kTable[ch];
        if (val < 0) {
            out_bytes.clear();
            out_error = "Invalid character in preview base64 payload.";
            return false;
        }
        quantum = (quantum << 6u) | static_cast<uint32_t>(val);
        ++q_chars;
        if (q_chars == 4) {
            if (out_bytes.size() > max_decoded_bytes || (max_decoded_bytes - out_bytes.size()) < 3u) {
                out_bytes.clear();
                out_error = "Decoded preview image stream exceeds maximum configured byte limit.";
                return false;
            }
            out_bytes.push_back(static_cast<uint8_t>((quantum >> 16u) & 0xFFu));
            out_bytes.push_back(static_cast<uint8_t>((quantum >> 8u) & 0xFFu));
            out_bytes.push_back(static_cast<uint8_t>(quantum & 0xFFu));
            quantum = 0;
            q_chars = 0;
        }
    }

    if (q_chars == 1) {
        out_bytes.clear();
        out_error = "Truncated base64 quantum (1 trailing character).";
        return false;
    }

    if (q_chars == 0) {
        if (pad_count != 0) {
            out_bytes.clear();
            out_error = "Unexpected base64 padding on complete 4-character block.";
            return false;
        }
    } else if (q_chars == 2) {
        if (pad_count != 0 && pad_count != 2) {
            out_bytes.clear();
            out_error = "Malformed base64 padding for 2-character tail.";
            return false;
        }
        if (out_bytes.size() > max_decoded_bytes || (max_decoded_bytes - out_bytes.size()) < 1u) {
            out_bytes.clear();
            out_error = "Decoded preview image stream exceeds maximum configured byte limit.";
            return false;
        }
        out_bytes.push_back(static_cast<uint8_t>((quantum >> 4u) & 0xFFu));
    } else if (q_chars == 3) {
        if (pad_count != 0 && pad_count != 1) {
            out_bytes.clear();
            out_error = "Malformed base64 padding for 3-character tail.";
            return false;
        }
        if (out_bytes.size() > max_decoded_bytes || (max_decoded_bytes - out_bytes.size()) < 2u) {
            out_bytes.clear();
            out_error = "Decoded preview image stream exceeds maximum configured byte limit.";
            return false;
        }
        out_bytes.push_back(static_cast<uint8_t>((quantum >> 10u) & 0xFFu));
        out_bytes.push_back(static_cast<uint8_t>((quantum >> 2u) & 0xFFu));
    }

    if (out_bytes.empty()) {
        out_error = "Decoded preview base64 payload is empty.";
        return false;
    }
    return true;
}

bool is_tier_dimensions_within_limits(
    uint32_t width,
    uint32_t height,
    const PreviewLimits& limits
) noexcept {
    if (width == 0u || height == 0u) {
        return false;
    }
    if (width > limits.max_decode_dimension || height > limits.max_decode_dimension) {
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixels > limits.max_decode_pixels) {
        return false;
    }
    if (pixels > limits.max_decoded_bytes / 4ULL) {
        return false;
    }
    return true;
}

bool is_tier_within_limits(
    uint32_t width,
    uint32_t height,
    size_t data_url_chars,
    const PreviewLimits& limits
) noexcept {
    if (!is_tier_dimensions_within_limits(width, height, limits)) {
        return false;
    }
    if (data_url_chars == 0u || data_url_chars > limits.max_data_url_chars) {
        return false;
    }
    return true;
}

ParsedNodeBroadcastView parse_node_broadcast_view(
    const JsonValue& broadcast_data,
    const PreviewLimits& limits
) {
    ParsedNodeBroadcastView result;
    if (!broadcast_data.is_object()) {
        return result;
    }

    const JsonValue* node_id_v = broadcast_data.find("nodeId");
    if (!node_id_v || !node_id_v->is_string() || node_id_v->as_string().empty()) {
        return result;
    }
    result.node_id = node_id_v->as_string();

    const JsonValue* data_map_v = broadcast_data.find("data");
    if (!data_map_v || !data_map_v->is_object()) {
        return result;
    }
    const JsonValue* sizes_v = broadcast_data.find("previewSizes");
    result.has_preview_sizes = (sizes_v != nullptr && !sizes_v->is_null());
    result.valid_envelope = true;

    size_t processed_outputs = 0;
    for (const auto& [key, val] : data_map_v->as_object()) {
        if (processed_outputs >= limits.max_outputs_per_broadcast) {
            break;
        }
        int output_id = 0;
        if (!parse_output_id_key(key, output_id)) {
            continue;
        }
        ++processed_outputs;

        if (val.is_null()) {
            result.cleared_output_ids.push_back(output_id);
            continue;
        }
        if (!val.is_object()) {
            continue; // Non-image broadcast (text, number, bool, etc.)
        }

        const JsonValue* handle_v = val.find("previewHandle");
        const JsonValue* tiers_v = val.find("previewTiers");
        const JsonValue* unavail_v = val.find("previewUnavailable");
        const JsonValue* legacy_previews_v = val.find("previews");

        const bool is_handle_v1 = (handle_v != nullptr) || (tiers_v != nullptr) || (unavail_v != nullptr);
        if (!is_handle_v1 && (!legacy_previews_v || !legacy_previews_v->is_array())) {
            // Regular ImageOutput ({width, height, channels}) or non-image object: safely ignore.
            continue;
        }

        uint32_t src_w = 0;
        uint32_t src_h = 0;
        uint32_t src_c = 0;
        if (!json_positive_u32(val.find("width"), limits.max_source_dimension, src_w)
            || !json_positive_u32(val.find("height"), limits.max_source_dimension, src_h)
            || !json_positive_u32(val.find("channels"), 4u, src_c)) {
            ++result.rejected_url_count;
            if (result.first_rejection_reason.empty()) {
                result.first_rejection_reason = "Image broadcast output has invalid width, height, or channels.";
            }
            continue;
        }

        if (is_handle_v1) {
            ParsedImageOutputView out_view;
            out_view.output_id = output_id;
            out_view.transport = PreviewTransportKind::HandleV1;
            out_view.source_width = src_w;
            out_view.source_height = src_h;
            out_view.source_channels = src_c;

            if (unavail_v != nullptr && !unavail_v->is_null()) {
                if (!unavail_v->is_string()) {
                    ++result.rejected_url_count;
                    if (result.first_rejection_reason.empty()) {
                        result.first_rejection_reason = "Preview broadcast has non-string previewUnavailable field.";
                    }
                    continue;
                }
                out_view.preview_unavailable = unavail_v->as_string();
            }

            if (handle_v != nullptr && !handle_v->is_null()) {
                if (!handle_v->is_string()) {
                    ++result.rejected_url_count;
                    if (result.first_rejection_reason.empty()) {
                        result.first_rejection_reason = "Preview broadcast has non-string previewHandle.";
                    }
                    continue;
                }
                const std::string_view hv = handle_v->as_string();
                if (!hv.empty()) {
                    if (!is_valid_preview_handle(hv)) {
                        ++result.rejected_url_count;
                        if (result.first_rejection_reason.empty()) {
                            result.first_rejection_reason = "Rejected invalid previewHandle (expected 32 lowercase hex characters).";
                        }
                        continue;
                    }
                    out_view.preview_handle = hv;
                }
            }

            if (tiers_v != nullptr && !tiers_v->is_array()) {
                ++result.rejected_url_count;
                if (result.first_rejection_reason.empty()) {
                    result.first_rejection_reason = "Preview broadcast has non-array previewTiers.";
                }
                continue;
            }

            if (tiers_v != nullptr) {
                const auto& arr = tiers_v->as_array();
                if (!arr.empty() && out_view.preview_handle.empty()) {
                    ++result.rejected_url_count;
                    if (result.first_rejection_reason.empty()) {
                        result.first_rejection_reason = "Preview broadcast has previewTiers without a valid previewHandle.";
                    }
                    continue;
                }

                const size_t tier_cap = std::min(arr.size(), limits.max_tiers_per_output);
                out_view.tiers.reserve(tier_cap);

                for (size_t i = 0; i < tier_cap; ++i) {
                    const JsonValue& item = arr[i];
                    if (!item.is_object()) {
                        ++out_view.rejected_tier_count;
                        ++result.rejected_url_count;
                        if (result.first_rejection_reason.empty()) {
                            result.first_rejection_reason = "Handle-v1 preview tier entry is not a JSON object.";
                        }
                        continue;
                    }

                    uint32_t tw = 0;
                    uint32_t th = 0;
                    if (!json_positive_u32(item.find("width"), limits.max_source_dimension, tw)
                        || !json_positive_u32(item.find("height"), limits.max_source_dimension, th)) {
                        ++out_view.rejected_tier_count;
                        ++result.rejected_url_count;
                        if (result.first_rejection_reason.empty()) {
                            result.first_rejection_reason = "Handle-v1 preview tier has invalid width or height.";
                        }
                        continue;
                    }

                    const JsonValue* fmt_v = item.find("format");
                    PreviewImageFormat fmt = PreviewImageFormat::Png;
                    if (!fmt_v || !fmt_v->is_string() || !parse_preview_tier_format(fmt_v->as_string(), fmt)) {
                        ++out_view.rejected_tier_count;
                        ++result.rejected_url_count;
                        if (result.first_rejection_reason.empty()) {
                            result.first_rejection_reason = "Handle-v1 preview tier has unsupported format (expected 'png' or 'jpeg').";
                        }
                        continue;
                    }

                    // Contract guarantees exact one entry per dimensional tier.
                    bool dup_dim = false;
                    for (const auto& existing : out_view.tiers) {
                        if (existing.width == tw && existing.height == th) {
                            dup_dim = true;
                            break;
                        }
                    }
                    if (dup_dim) {
                        ++out_view.rejected_tier_count;
                        ++result.rejected_url_count;
                        if (result.first_rejection_reason.empty()) {
                            result.first_rejection_reason = "Handle-v1 previewTiers contained duplicate dimensional tier.";
                        }
                        continue;
                    }

                    ParsedPreviewTierView tier;
                    tier.width = tw;
                    tier.height = th;
                    tier.format = fmt;
                    out_view.tiers.push_back(tier);
                }
            }

            // Preserve handle-v1 output when it has valid tiers OR explicitly reports previewUnavailable
            // with empty previewTiers (so View Image enumerates all outputs with honest reasons).
            const bool empty_tiers_reported = (tiers_v != nullptr && tiers_v->as_array().empty());
            if (!out_view.tiers.empty() || !out_view.preview_unavailable.empty() || empty_tiers_reported) {
                result.outputs.push_back(std::move(out_view));
            }
            continue;
        }

        // Legacy data-URL path: data[outputId] = {width, height, channels, previews: [{width, height, url}]}
        ParsedImageOutputView out_view;
        out_view.output_id = output_id;
        out_view.transport = PreviewTransportKind::LegacyDataUrl;
        out_view.source_width = src_w;
        out_view.source_height = src_h;
        out_view.source_channels = src_c;

        const auto& arr = legacy_previews_v->as_array();
        const size_t tier_cap = std::min(arr.size(), limits.max_tiers_per_output);
        out_view.tiers.reserve(tier_cap);

        for (size_t i = 0; i < tier_cap; ++i) {
            const JsonValue& item = arr[i];
            if (!item.is_object()) {
                ++out_view.rejected_tier_count;
                ++result.rejected_url_count;
                if (result.first_rejection_reason.empty()) {
                    result.first_rejection_reason = "Preview tier entry is not a JSON object.";
                }
                continue;
            }

            uint32_t tw = 0;
            uint32_t th = 0;
            if (!json_positive_u32(item.find("width"), limits.max_source_dimension, tw)
                || !json_positive_u32(item.find("height"), limits.max_source_dimension, th)) {
                ++out_view.rejected_tier_count;
                ++result.rejected_url_count;
                if (result.first_rejection_reason.empty()) {
                    result.first_rejection_reason = "Preview tier has invalid width or height.";
                }
                continue;
            }

            const JsonValue* url_v = item.find("url");
            if (!url_v || !url_v->is_string()) {
                ++out_view.rejected_tier_count;
                ++result.rejected_url_count;
                if (result.first_rejection_reason.empty()) {
                    result.first_rejection_reason = "Preview tier is missing a string URL.";
                }
                continue;
            }

            PreviewImageFormat fmt = PreviewImageFormat::Png;
            std::string_view b64_view;
            std::string url_err;
            if (!parse_preview_data_url(url_v->as_string(), limits, fmt, b64_view, url_err)) {
                ++out_view.rejected_tier_count;
                ++result.rejected_url_count;
                if (result.first_rejection_reason.empty()) {
                    result.first_rejection_reason = std::move(url_err);
                }
                continue;
            }

            ParsedPreviewTierView tier;
            tier.width = tw;
            tier.height = th;
            tier.format = fmt;
            tier.data_url = url_v->as_string();
            out_view.tiers.push_back(tier);
        }

        if (!out_view.tiers.empty()) {
            result.outputs.push_back(std::move(out_view));
        }
    }

    std::sort(
        result.outputs.begin(),
        result.outputs.end(),
        [](const ParsedImageOutputView& a, const ParsedImageOutputView& b) noexcept {
            return a.output_id < b.output_id;
        }
    );
    std::sort(result.cleared_output_ids.begin(), result.cleared_output_ids.end());
    return result;
}

ParsedNodeBroadcast parse_node_broadcast(
    const JsonValue& broadcast_data,
    const PreviewLimits& limits
) {
    const ParsedNodeBroadcastView view = parse_node_broadcast_view(broadcast_data, limits);
    ParsedNodeBroadcast owned;
    owned.valid_envelope = view.valid_envelope;
    owned.has_preview_sizes = view.has_preview_sizes;
    owned.node_id = std::string(view.node_id);
    owned.cleared_output_ids = view.cleared_output_ids;
    owned.rejected_url_count = view.rejected_url_count;
    owned.first_rejection_reason = view.first_rejection_reason;
    owned.outputs.reserve(view.outputs.size());
    for (const auto& ov : view.outputs) {
        ParsedImageOutput out;
        out.output_id = ov.output_id;
        out.transport = ov.transport;
        out.source_width = ov.source_width;
        out.source_height = ov.source_height;
        out.source_channels = ov.source_channels;
        out.preview_handle = std::string(ov.preview_handle);
        out.preview_unavailable = std::string(ov.preview_unavailable);
        out.rejected_tier_count = ov.rejected_tier_count;
        out.tiers.reserve(ov.tiers.size());
        for (const auto& tv : ov.tiers) {
            ParsedPreviewTier t;
            t.width = tv.width;
            t.height = tv.height;
            t.format = tv.format;
            t.data_url = std::string(tv.data_url);
            out.tiers.push_back(std::move(t));
        }
        owned.outputs.push_back(std::move(out));
    }
    return owned;
}

ParsedNodeBroadcast parse_node_broadcast_json(
    std::string_view sse_event_data_json,
    const PreviewLimits& limits
) {
    const JsonParseResult parsed = parse_json(sse_event_data_json);
    if (!parsed.ok || !parsed.value.is_object()) {
        return {};
    }
    return parse_node_broadcast(parsed.value, limits);
}

const ParsedImageOutputView* select_broadcast_output_view(
    const ParsedNodeBroadcastView& broadcast,
    std::optional<int> preferred_output_id
) noexcept {
    if (broadcast.outputs.empty()) {
        return nullptr;
    }
    if (preferred_output_id.has_value()) {
        for (const auto& out : broadcast.outputs) {
            if (out.output_id == *preferred_output_id) {
                return &out;
            }
        }
        return nullptr;
    }
    return &broadcast.outputs.front();
}

const ParsedImageOutput* select_broadcast_output(
    const ParsedNodeBroadcast& broadcast,
    std::optional<int> preferred_output_id
) noexcept {
    if (broadcast.outputs.empty()) {
        return nullptr;
    }
    if (preferred_output_id.has_value()) {
        for (const auto& out : broadcast.outputs) {
            if (out.output_id == *preferred_output_id) {
                return &out;
            }
        }
        return nullptr;
    }
    return &broadcast.outputs.front();
}

const ParsedPreviewTierView* select_preview_tier_view(
    const ParsedImageOutputView& output,
    uint32_t target_width_px,
    const PreviewLimits& limits,
    uint64_t pixel_budget
) noexcept {
    return select_tier_impl(output.tiers, target_width_px, [&](const ParsedPreviewTierView& t) noexcept {
        return static_cast<uint64_t>(t.width) * t.height <= pixel_budget
            && (output.transport == PreviewTransportKind::HandleV1
                ? is_tier_dimensions_within_limits(t.width, t.height, limits)
                : is_tier_within_limits(t.width, t.height, t.data_url.size(), limits));
    });
}

const ParsedPreviewTier* select_preview_tier(
    const ParsedImageOutput& output,
    uint32_t target_width_px,
    const PreviewLimits& limits
) noexcept {
    if (output.transport == PreviewTransportKind::HandleV1) {
        return select_tier_impl(output.tiers, target_width_px, [&](const ParsedPreviewTier& t) noexcept {
            return is_tier_dimensions_within_limits(t.width, t.height, limits);
        });
    }
    return select_tier_impl(output.tiers, target_width_px, [&](const ParsedPreviewTier& t) noexcept {
        return is_tier_within_limits(t.width, t.height, t.data_url.size(), limits);
    });
}

const PreviewTierDescriptor* select_preview_tier_descriptor(
    const std::vector<PreviewTierDescriptor>& tiers,
    uint32_t target_width_px,
    const PreviewLimits& limits,
    uint64_t pixel_budget
) noexcept {
    return select_tier_impl(tiers, target_width_px, [&](const PreviewTierDescriptor& t) noexcept {
        return static_cast<uint64_t>(t.width) * t.height <= pixel_budget
            && is_tier_dimensions_within_limits(t.width, t.height, limits);
    });
}

} // namespace cn::app::preview
