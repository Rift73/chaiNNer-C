#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app::preview {

// One dock slot plus the preview service's PREVIEW_MAX_HANDLES run leases, two dedicated
// startup splash logo layer slots (background.png & front.png), and two bounded short-lived
// provisional seek-overlay slots (one dock, one inline/Side A/modal).
// Only a requested slot allocates descriptors or image storage.
inline constexpr uint32_t kMaxInlinePreviewTextureSlots = 257u;
inline constexpr uint32_t kSplashBgTextureSlot = 257u;
inline constexpr uint32_t kSplashFrontTextureSlot = 258u;
inline constexpr uint32_t kProvisionalDockTextureSlot = 259u;
inline constexpr uint32_t kProvisionalInlineTextureSlot = 260u;
inline constexpr uint32_t kFirstVsviewTextureSlot = 261u;
inline constexpr uint32_t kVsviewTextureSlots = 8u;
inline constexpr uint32_t kMaxPreviewTextureSlots = kFirstVsviewTextureSlot + kVsviewTextureSlots;

// Supported preview image formats:
//   - Legacy data URLs: "data:image/png;base64,..." / "data:image/jpg;base64,..." / "data:image/jpeg;base64,..."
//   - Lazy handle-v1:   raw HTTP image/png or image/jpeg ("png" | "jpeg" in previewTiers)
enum class PreviewImageFormat : uint8_t {
    Png,
    Jpeg,
};

// Preview delivery transport negotiated per /run.
enum class PreviewTransportKind : uint8_t {
    LegacyDataUrl, // Inline base64 data URLs inside node-broadcast SSE events
    HandleV1,      // Opaque 32-hex handle + tier list in SSE; lazy raw binary POST /preview/image fetch
};

// Cheap immutable descriptor for one available dimensional preview tier (no pixel/base64 payload).
struct PreviewTierDescriptor {
    uint32_t width = 0;
    uint32_t height = 0;
    PreviewImageFormat format = PreviewImageFormat::Png;

    bool operator==(const PreviewTierDescriptor& rhs) const noexcept {
        return width == rhs.width && height == rhs.height && format == rhs.format;
    }
    bool operator!=(const PreviewTierDescriptor& rhs) const noexcept { return !(*this == rhs); }
};

// Bounded decoding and payload safety limits.
// Defaults safely cover standard backend preview tiers (256..2048+grace and up to 4096x4096
// full-size previews) while staying within Vulkan 1.1's guaranteed 4096 maxImageDimension2D.
// Callers may raise max_decode_dimension up to VulkanPreviewRenderer::max_texture_dimension()
// (capped at backend FULL_SIZE_PREVIEW_PIXELS = 8192x8192) when desired.
struct PreviewLimits {
    // True source image metadata bounds (backend can run larger images while sending smaller tiers).
    uint32_t max_source_dimension = 65536u;

    // Decoded preview texture bounds.
    uint32_t max_decode_dimension = 4096u;
    uint64_t max_decode_pixels = 16777216ULL;        // 4096 * 4096 pixels
    uint64_t max_decoded_bytes = 67108864ULL;        // 64 MiB RGBA8
    size_t max_encoded_bytes = 64u * 1024u * 1024u;  // 64 MiB PNG/JPEG stream (also HTTP body cap)
    size_t max_data_url_chars = 96u * 1024u * 1024u; // 96 MiB legacy base64 data URL

    // Structural broadcast JSON limits.
    size_t max_outputs_per_broadcast = 64u;
    size_t max_tiers_per_output = 16u;

    // Bounded loopback HTTP timeouts for lazy POST /preview/image fetches.
    int fetch_connect_timeout_ms = 2000;
    int fetch_recv_timeout_ms = 15000;
};

// Compositing layer inside VulkanRenderer's existing render pass.
enum class PreviewLayer : uint8_t {
    AboveCanvasBelowChrome, // Draws over graph canvas, underneath toolbar/status bar/chrome overlays
    AboveChrome,            // Draws above chrome (e.g. docked preview pane surface)
    InsideCanvasCard,       // Draws after a card's body and before its controls and later cards
};

// Backdrop mode behind the preview image (mirrors src/renderer/helpers/imageCompare.ts).
enum class PreviewBackdrop : uint8_t {
    Theme,       // RGBA checker behind 4-channel / alpha images; theme dark color otherwise
    White,       // solid white behind image and empty pane area
    Black,       // solid black behind image and empty pane area
    Checker,     // always draw classic light RGBA checkerboard behind image
    DarkChecker, // dark-theme checkerboard behind image with alpha
    Transparent, // composite straight-alpha RGBA image directly over framebuffer (e.g. splash logo layers)
};

// Cycles Theme -> White -> Black -> Theme (matches imageCompare.ts nextPreviewBackground).
inline constexpr PreviewBackdrop next_preview_backdrop(PreviewBackdrop current) noexcept {
    switch (current) {
        case PreviewBackdrop::Theme:
            return PreviewBackdrop::White;
        case PreviewBackdrop::White:
            return PreviewBackdrop::Black;
        case PreviewBackdrop::Black:
        case PreviewBackdrop::Checker:
        case PreviewBackdrop::DarkChecker:
        case PreviewBackdrop::Transparent:
            return PreviewBackdrop::Theme;
    }
    return PreviewBackdrop::Theme;
}

// Active graph/run/selection context used to reject stale decodes before publishing or displaying.
struct PreviewContext {
    uint64_t document_revision = 0;      // bump on LoadDocument / graph replacement
    uint64_t run_revision = 0;           // bump when starting/resetting a chain run
    uint64_t selection_revision = 0;     // bump when selected node/output target changes
    std::string target_node_id;          // empty => follow any node that broadcasts image previews
    std::optional<int> target_output_id; // nullopt => pick lowest valid image output id
    uint32_t target_width_px = 1024u;    // desired display width in device px (0 => largest eligible tier)

    bool same_target_and_revisions(const PreviewContext& rhs) const noexcept {
        return document_revision == rhs.document_revision
            && run_revision == rhs.run_revision
            && selection_revision == rhs.selection_revision
            && target_node_id == rhs.target_node_id
            && target_output_id == rhs.target_output_id;
    }

    bool operator==(const PreviewContext& rhs) const noexcept {
        return same_target_and_revisions(rhs) && target_width_px == rhs.target_width_px;
    }
    bool operator!=(const PreviewContext& rhs) const noexcept { return !(*this == rhs); }
};

// Producer & revision identity carried from broadcast ingestion through fetch/WIC decode to GPU display.
struct PreviewProducerIdentity {
    std::string node_id;
    int output_id = 0;
    uint64_t document_revision = 0;
    uint64_t run_revision = 0;
    uint64_t selection_revision = 0;
    uint64_t broadcast_sequence = 0;
    uint64_t output_version = 0; // monotonic output version, including across a frame seek
    std::string preview_handle;  // 32 lower-hex opaque server handle for HandleV1 (empty for LegacyDataUrl)

    bool matches_context(const PreviewContext& ctx) const noexcept {
        if (document_revision != ctx.document_revision) return false;
        if (run_revision != ctx.run_revision) return false;
        if (selection_revision != ctx.selection_revision) return false;
        if (!ctx.target_node_id.empty() && node_id != ctx.target_node_id) return false;
        if (ctx.target_output_id.has_value() && output_id != *ctx.target_output_id) return false;
        return true;
    }

    // Presentation may change selection or move between the card and the viewer.
    // The immutable pixels still belong to the same document, run and output version.
    bool same_stream(const PreviewProducerIdentity& rhs) const noexcept {
        return document_revision == rhs.document_revision
            && run_revision == rhs.run_revision
            && node_id == rhs.node_id
            && output_id == rhs.output_id;
    }

    bool same_output(const PreviewProducerIdentity& rhs) const noexcept {
        return same_stream(rhs)
            && output_version == rhs.output_version
            && (output_version != 0u || broadcast_sequence == rhs.broadcast_sequence)
            && preview_handle == rhs.preview_handle;
    }

    bool operator==(const PreviewProducerIdentity& rhs) const noexcept {
        return node_id == rhs.node_id
            && output_id == rhs.output_id
            && document_revision == rhs.document_revision
            && run_revision == rhs.run_revision
            && selection_revision == rhs.selection_revision
            && broadcast_sequence == rhs.broadcast_sequence
            && output_version == rhs.output_version
            && preview_handle == rhs.preview_handle;
    }
    bool operator!=(const PreviewProducerIdentity& rhs) const noexcept { return !(*this == rhs); }
};

// Single selected preview tier ready for background fetch (HandleV1) or base64 decode (LegacyDataUrl) + WIC decode.
struct PreviewDecodeRequest {
    PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
    PreviewProducerIdentity producer;

    // True source image dimensions reported by backend (preserved even when showing a smaller tier).
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint32_t source_channels = 0;

    // Selected tier declared dimensions & format.
    uint32_t tier_width = 0;
    uint32_t tier_height = 0;
    PreviewImageFormat format = PreviewImageFormat::Png;

    // LegacyDataUrl: strictly validated "data:image/png;base64,..." or "data:image/jpg;base64,..." URL.
    // Shared immutable storage avoids copying multi-megabyte base64 strings between cache and worker.
    std::shared_ptr<const std::string> data_url;

    // HandleV1: owned loopback port + run correlation token + 32 lower-hex immutable output handle.
    uint16_t backend_port = 0;
    std::string run_token;
    std::string preview_handle;

    std::string_view url_view() const noexcept {
        return data_url ? std::string_view(*data_url) : std::string_view{};
    }

    bool is_valid_payload() const noexcept {
        if (source_width == 0u || source_height == 0u || source_channels == 0u || source_channels > 4u) {
            return false;
        }
        if (transport == PreviewTransportKind::HandleV1) {
            return backend_port != 0u
                && !run_token.empty()
                && preview_handle.size() == 32u
                && tier_width > 0u
                && tier_height > 0u;
        }
        return !url_view().empty();
    }
};

// Metadata for a decoded or uploaded preview image/texture (pure CPU, no Vulkan dependency).
struct PreviewTextureMetadata {
    bool valid = false;
    PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
    PreviewImageFormat format = PreviewImageFormat::Png;
    uint32_t texture_width = 0;
    uint32_t texture_height = 0;
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint32_t source_channels = 0;
    bool has_alpha = false;
    uint64_t texture_generation = 0;
    PreviewProducerIdentity producer;
    uint64_t input_signature = 0;
};

// Decoded straight-alpha RGBA8 preview image ready for Vulkan texture upload.
struct DecodedPreviewImage {
    PreviewTransportKind transport = PreviewTransportKind::LegacyDataUrl;
    PreviewProducerIdentity producer;

    // True source image metadata from backend broadcast.
    uint32_t source_width = 0;
    uint32_t source_height = 0;
    uint32_t source_channels = 0;

    // Declared tier dimensions from backend broadcast.
    uint32_t tier_width = 0;
    uint32_t tier_height = 0;

    // Actual WIC-decoded pixel dimensions (always validated against PreviewLimits).
    uint32_t decoded_width = 0;
    uint32_t decoded_height = 0;

    PreviewImageFormat format = PreviewImageFormat::Png;
    bool has_alpha = false; // true when source_channels == 4 or decoded WIC source carries alpha

    // Tightly packed top-to-bottom straight-alpha RGBA8 (decoded_width * decoded_height * 4 bytes).
    // A single-slot decode owns its pixels directly. Fanout promotes the allocation to a shared immutable owner.
    std::vector<uint8_t> pixels;
    std::shared_ptr<const std::vector<uint8_t>> shared_pixels;
    // An HDR viewer can also supply opaque RGBA16F in linear scRGB (1.0 = 80 cd/m²).
    std::shared_ptr<const std::vector<uint16_t>> scrgb;

    std::span<const uint8_t> pixel_bytes() const noexcept {
        if (shared_pixels) return std::span<const uint8_t>(*shared_pixels);
        return std::span<const uint8_t>(pixels);
    }

    DecodedPreviewImage share_for_fanout() {
        if (!shared_pixels && !pixels.empty()) {
            shared_pixels = std::make_shared<const std::vector<uint8_t>>(std::move(pixels));
            pixels.clear();
        }
        // The empty owned buffer makes this copy share the bytes and preserve all metadata.
        return *this;
    }

    bool valid() const noexcept {
        if (decoded_width == 0 || decoded_height == 0 || source_width == 0 || source_height == 0) {
            return false;
        }
        const uint64_t expected = static_cast<uint64_t>(decoded_width)
            * static_cast<uint64_t>(decoded_height) * 4ULL;
        return pixel_bytes().size() == expected && (!scrgb || scrgb->size() == expected);
    }
};

struct PreviewWorkerStats {
    uint64_t submitted = 0;
    uint64_t coalesced = 0;
    uint64_t stale_dropped = 0;
    uint64_t unconsumed_replaced = 0;
    uint64_t decoded_ok = 0;
    uint64_t decode_errors = 0;
    uint64_t ignored_non_image = 0;
    uint64_t ignored_wrong_target = 0;
    uint64_t rejected_invalid = 0;
    uint64_t cleared_outputs = 0;
    uint64_t fetched_ok = 0;
    uint64_t fetch_cancelled = 0;
    uint64_t fetch_expired_410 = 0;
    uint64_t fetch_errors = 0;
};

} // namespace cn::app::preview
