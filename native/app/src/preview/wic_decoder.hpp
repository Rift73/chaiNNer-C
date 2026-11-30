#pragma once

#include "preview/preview_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cn::app::preview {

enum class WicImageFormat : uint8_t { Png, Jpeg, Gif, Bmp, Tiff };

// Thread-affine Windows Imaging Component (WIC/COM) decoder session.
// Initialize, use, and shut down on the same background worker thread.
// Decodes in-memory data with a specified Windows bitmap codec.
class WicDecoderSession {
public:
    WicDecoderSession() noexcept = default;
    ~WicDecoderSession() noexcept;
    WicDecoderSession(const WicDecoderSession&) = delete;
    WicDecoderSession& operator=(const WicDecoderSession&) = delete;

    // Initializes COM (COINIT_MULTITHREADED if not already initialized on this thread)
    // and creates a persistent IWICImagingFactory.
    bool initialize(std::string& out_error);

    // Releases IWICImagingFactory and calls CoUninitialize() if this session initialized COM.
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return factory_ != nullptr; }

    // Decodes an in-memory PNG or JPEG byte stream into tightly packed straight-alpha RGBA8.
    // Validates magic bytes, actual WIC container GUID against expected_format, exact advertised
    // tier dimensions (when expected_width/expected_height > 0), and memory budgets BEFORE pixel allocation.
    bool decode_encoded_bytes(
        const uint8_t* data,
        size_t size,
        PreviewImageFormat expected_format,
        const PreviewLimits& limits,
        uint32_t& out_width,
        uint32_t& out_height,
        bool& out_has_alpha,
        std::vector<uint8_t>& out_rgba,
        std::string& out_error,
        uint32_t expected_width = 0,
        uint32_t expected_height = 0
    );

    // Decodes a single frame from a supported in-memory Windows clipboard image.
    bool decode_bitmap_bytes(
        const uint8_t* data,
        size_t size,
        WicImageFormat format,
        const PreviewLimits& limits,
        uint32_t& out_width,
        uint32_t& out_height,
        bool& out_has_alpha,
        std::vector<uint8_t>& out_rgba,
        std::string& out_error,
        uint32_t expected_width = 0,
        uint32_t expected_height = 0
    );

    // End-to-end decode of a legacy data-URL PreviewDecodeRequest: validates data URL, base64 decodes
    // into bounded memory, decodes via WIC to straight RGBA8, and preserves true source metadata.
    bool decode_request(
        const PreviewDecodeRequest& req,
        const PreviewLimits& limits,
        DecodedPreviewImage& out_image,
        std::string& out_error
    );

    // Direct decode of raw PNG/JPEG bytes fetched via HandleV1 POST /preview/image (zero base64).
    // Validates source metadata, magic bytes, dimensions, and limits, preserving true source metadata.
    bool decode_encoded_request(
        const PreviewDecodeRequest& req,
        const uint8_t* encoded_data,
        size_t encoded_size,
        PreviewImageFormat actual_format,
        const PreviewLimits& limits,
        DecodedPreviewImage& out_image,
        std::string& out_error
    );

private:
    void* factory_ = nullptr; // opaque IWICImagingFactory* to keep Windows headers out of public API
    bool com_initialized_ = false;
};

// Encodes tightly packed top-down 32bpp BGRA8 pixels into an in-memory PNG byte buffer using
// Windows Imaging Component's built-in PNG encoder (safe to invoke on background worker threads).
bool encode_bgra8_to_png_wic(
    const uint8_t* bgra_pixels,
    uint32_t width,
    uint32_t height,
    std::vector<uint8_t>& out_png,
    std::string& out_error,
    bool include_alpha = true
);

} // namespace cn::app::preview
