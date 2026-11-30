#pragma once

#include "core/json.hpp"
#include "preview/preview_types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app::preview {

// Non-owning view into a parsed backend node-broadcast JSON object (avoids copying
// multi-megabyte legacy base64 preview URLs and parses compact handle-v1 metadata zero-copy).
struct ParsedPreviewTierView {
    uint32_t width = 0;
    uint32_t height = 0;
    PreviewImageFormat format = PreviewImageFormat::Png;
    std::string_view data_url; // populated for LegacyDataUrl; empty for HandleV1
};

struct ParsedImageOutputView {
    int output_id = 0;
    PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint32_t source_channels = 0;
    std::string_view preview_handle;      // 32 lower-hex opaque handle for HandleV1
    std::string_view preview_unavailable; // human-readable reason when no tier is available
    std::vector<ParsedPreviewTierView> tiers;
    size_t rejected_tier_count = 0;
};

struct ParsedNodeBroadcastView {
    bool valid_envelope = false;
    bool has_preview_sizes = false;             // true when broadcast carries a "previewSizes" marker
    std::string_view node_id;
    std::vector<ParsedImageOutputView> outputs; // sorted by ascending output_id
    std::vector<int> cleared_output_ids;        // outputs whose broadcast value was explicitly null
    size_t rejected_url_count = 0;              // tiers/outputs rejected for disallowed/invalid fields
    std::string first_rejection_reason;
};

// Owning equivalents for callers that outlive the source JsonValue.
struct ParsedPreviewTier {
    uint32_t width = 0;
    uint32_t height = 0;
    PreviewImageFormat format = PreviewImageFormat::Png;
    std::string data_url; // populated for LegacyDataUrl; empty for HandleV1
};

struct ParsedImageOutput {
    int output_id = 0;
    PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint32_t source_channels = 0;
    std::string preview_handle;
    std::string preview_unavailable;
    std::vector<ParsedPreviewTier> tiers;
    size_t rejected_tier_count = 0;
};

struct ParsedNodeBroadcast {
    bool valid_envelope = false;
    bool has_preview_sizes = false;
    std::string node_id;
    std::vector<ParsedImageOutput> outputs; // sorted by ascending output_id
    std::vector<int> cleared_output_ids;
    size_t rejected_url_count = 0;
    std::string first_rejection_reason;
};

// Strictly validates an opaque handle-v1 server handle: exactly 32 lowercase hex characters [0-9a-f].
bool is_valid_preview_handle(std::string_view handle) noexcept;

// Strictly parses a handle-v1 tier format string ("png" or "jpeg").
bool parse_preview_tier_format(std::string_view fmt, PreviewImageFormat& out_format) noexcept;

// Strictly validates a backend legacy preview data URL.
// Accepts ONLY:
//   - "data:image/png;base64,<base64>"
//   - "data:image/jpg;base64,<base64>"
//   - "data:image/jpeg;base64,<base64>"
// Refuses all file://, http://, https://, filesystem paths, non-base64 data URLs,
// and unsupported image MIME types.
bool parse_preview_data_url(
    std::string_view url,
    const PreviewLimits& limits,
    PreviewImageFormat& out_format,
    std::string_view& out_base64,
    std::string& out_error
);

// Strict bounded RFC 4648 base64 decoder into a byte vector.
// Rejects invalid characters, malformed padding, empty payloads, or outputs exceeding max_decoded_bytes.
bool decode_preview_base64(
    std::string_view base64_payload,
    size_t max_decoded_bytes,
    std::vector<uint8_t>& out_bytes,
    std::string& out_error
);

// Checks whether a preview tier's declared dimensions fit within PreviewLimits (transport-independent).
bool is_tier_dimensions_within_limits(
    uint32_t width,
    uint32_t height,
    const PreviewLimits& limits
) noexcept;

// Checks whether a legacy data-URL preview tier's declared dimensions and URL length fit within PreviewLimits.
bool is_tier_within_limits(
    uint32_t width,
    uint32_t height,
    size_t data_url_chars,
    const PreviewLimits& limits
) noexcept;

// Parses a backend "node-broadcast" SSE JSON payload (data = {nodeId, data: {outputId: ...}, ...}).
// Supports both handle-v1 ({width, height, channels, previewHandle, previewTiers, previewUnavailable})
// and legacy data URLs ({width, height, channels, previews: [{width, height, url}]}).
// Ignores non-image outputs (text, numbers, metadata-only ImageOutput without preview fields).
// Zero-copy view variant: returned string_views borrow from broadcast_data.
ParsedNodeBroadcastView parse_node_broadcast_view(
    const JsonValue& broadcast_data,
    const PreviewLimits& limits = PreviewLimits{}
);

// Owning parse variants.
ParsedNodeBroadcast parse_node_broadcast(
    const JsonValue& broadcast_data,
    const PreviewLimits& limits = PreviewLimits{}
);

ParsedNodeBroadcast parse_node_broadcast_json(
    std::string_view sse_event_data_json,
    const PreviewLimits& limits = PreviewLimits{}
);

// Picks the requested output_id if specified, else the lowest valid output_id (matching
// imageCompare.ts getComparePair / getSideA ordering).
const ParsedImageOutputView* select_broadcast_output_view(
    const ParsedNodeBroadcastView& broadcast,
    std::optional<int> preferred_output_id
) noexcept;

const ParsedImageOutput* select_broadcast_output(
    const ParsedNodeBroadcast& broadcast,
    std::optional<int> preferred_output_id
) noexcept;

// Picks the appropriate preview tier for target_width_px (physical device pixels), matching
// src/renderer/helpers/imageCompare.ts pickImage:
//   - Filters to tiers that satisfy PreviewLimits.
//   - If target_width_px == 0: returns the largest eligible tier (original lossless dims when available).
//   - Otherwise: returns the smallest eligible tier with width >= target_width_px,
//     or the largest eligible tier if all are narrower.
//   - Ties on identical dimensions prefer lossless PNG over JPEG.
// Returns nullptr if no tier satisfies PreviewLimits.
const ParsedPreviewTierView* select_preview_tier_view(
    const ParsedImageOutputView& output,
    uint32_t target_width_px,
    const PreviewLimits& limits = PreviewLimits{},
    uint64_t pixel_budget = UINT64_MAX
) noexcept;

const ParsedPreviewTier* select_preview_tier(
    const ParsedImageOutput& output,
    uint32_t target_width_px,
    const PreviewLimits& limits = PreviewLimits{}
) noexcept;

const PreviewTierDescriptor* select_preview_tier_descriptor(
    const std::vector<PreviewTierDescriptor>& tiers,
    uint32_t target_width_px,
    const PreviewLimits& limits = PreviewLimits{},
    uint64_t pixel_budget = UINT64_MAX
) noexcept;

} // namespace cn::app::preview
