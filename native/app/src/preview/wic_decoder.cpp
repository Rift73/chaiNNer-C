#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#if defined(_MSC_VER)
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "windowscodecs.lib")
#endif
#endif

#include "preview/wic_decoder.hpp"

#include "preview/preview_payload.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

namespace cn::app::preview {
namespace {

#ifdef _WIN32
template <typename T>
class ComPtr {
public:
    ComPtr() noexcept = default;
    ~ComPtr() noexcept { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;

    void reset() noexcept {
        if (ptr_) {
            ptr_->Release();
            ptr_ = nullptr;
        }
    }

    T* get() const noexcept { return ptr_; }
    T* operator->() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    T** put() noexcept {
        reset();
        return &ptr_;
    }

private:
    T* ptr_ = nullptr;
};

std::string format_hresult(const char* op, HRESULT hr) {
    char buf[128]{};
    std::snprintf(
        buf,
        sizeof(buf),
        "%s failed (HRESULT 0x%08lX).",
        op,
        static_cast<unsigned long>(hr)
    );
    return std::string(buf);
}

bool guid_equal(const GUID& a, const GUID& b) noexcept {
    return std::memcmp(&a, &b, sizeof(GUID)) == 0;
}

bool wic_pixel_format_has_alpha(const WICPixelFormatGUID& fmt) noexcept {
    return guid_equal(fmt, GUID_WICPixelFormat32bppRGBA)
        || guid_equal(fmt, GUID_WICPixelFormat32bppBGRA)
        || guid_equal(fmt, GUID_WICPixelFormat32bppPRGBA)
        || guid_equal(fmt, GUID_WICPixelFormat32bppPBGRA)
        || guid_equal(fmt, GUID_WICPixelFormat64bppRGBA)
        || guid_equal(fmt, GUID_WICPixelFormat64bppPRGBA)
        || guid_equal(fmt, GUID_WICPixelFormat16bppBGRA5551)
        || guid_equal(fmt, GUID_WICPixelFormat128bppRGBAFloat)
        || guid_equal(fmt, GUID_WICPixelFormat128bppPRGBAFloat);
}
#endif

bool check_magic_bytes(const uint8_t* data, size_t size, WicImageFormat format) noexcept {
    if (!data) {
        return false;
    }
    switch (format) {
        case WicImageFormat::Png: {
            static constexpr uint8_t kPngSig[8] = {
                0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au
            };
            return size >= sizeof(kPngSig) && std::memcmp(data, kPngSig, sizeof(kPngSig)) == 0;
        }
        case WicImageFormat::Jpeg: {
            return size >= 3u && data[0] == 0xFFu && data[1] == 0xD8u && data[2] == 0xFFu;
        }
        case WicImageFormat::Gif:
            return size >= 6u && (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0);
        case WicImageFormat::Bmp:
            return size >= 2u && data[0] == 'B' && data[1] == 'M';
        case WicImageFormat::Tiff:
            return size >= 4u
                && (std::memcmp(data, "II\x2A\0", 4) == 0 || std::memcmp(data, "MM\0\x2A", 4) == 0);
    }
    return false;
}

} // namespace

WicDecoderSession::~WicDecoderSession() noexcept {
    shutdown();
}

bool WicDecoderSession::initialize(std::string& out_error) {
    out_error.clear();
#ifdef _WIN32
    if (factory_ != nullptr) {
        return true;
    }

    const HRESULT com_hr = ::CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (SUCCEEDED(com_hr)) {
        com_initialized_ = true;
    } else if (com_hr == RPC_E_CHANGED_MODE) {
        // COM is already initialized on this thread in STA mode; WIC supports both STA and MTA.
        com_initialized_ = false;
    } else {
        out_error = format_hresult("CoInitializeEx", com_hr);
        return false;
    }

    IWICImagingFactory* raw_factory = nullptr;
    HRESULT hr = ::CoCreateInstance(
        CLSID_WICImagingFactory,
        nullptr,
        CLSCTX_INPROC_SERVER,
        __uuidof(IWICImagingFactory),
        reinterpret_cast<void**>(&raw_factory)
    );
    if (hr == REGDB_E_CLASSNOTREG) {
        hr = ::CoCreateInstance(
            CLSID_WICImagingFactory1,
            nullptr,
            CLSCTX_INPROC_SERVER,
            __uuidof(IWICImagingFactory),
            reinterpret_cast<void**>(&raw_factory)
        );
    }
    if (FAILED(hr) || raw_factory == nullptr) {
        if (com_initialized_) {
            ::CoUninitialize();
            com_initialized_ = false;
        }
        out_error = format_hresult("CoCreateInstance(WICImagingFactory)", hr);
        return false;
    }

    factory_ = raw_factory;
    return true;
#else
    out_error = "WIC image decoding is only available on Windows.";
    return false;
#endif
}

void WicDecoderSession::shutdown() noexcept {
#ifdef _WIN32
    if (factory_ != nullptr) {
        reinterpret_cast<IWICImagingFactory*>(factory_)->Release();
        factory_ = nullptr;
    }
    if (com_initialized_) {
        ::CoUninitialize();
        com_initialized_ = false;
    }
#else
    factory_ = nullptr;
    com_initialized_ = false;
#endif
}

bool WicDecoderSession::decode_encoded_bytes(
    const uint8_t* data,
    size_t size,
    PreviewImageFormat expected_format,
    const PreviewLimits& limits,
    uint32_t& out_width,
    uint32_t& out_height,
    bool& out_has_alpha,
    std::vector<uint8_t>& out_rgba,
    std::string& out_error,
    uint32_t expected_width,
    uint32_t expected_height
) {
    const auto format = expected_format == PreviewImageFormat::Png ? WicImageFormat::Png : WicImageFormat::Jpeg;
    return decode_bitmap_bytes(data, size, format, limits, out_width, out_height, out_has_alpha,
                               out_rgba, out_error, expected_width, expected_height);
}

bool WicDecoderSession::decode_bitmap_bytes(
    const uint8_t* data,
    size_t size,
    WicImageFormat format,
    const PreviewLimits& limits,
    uint32_t& out_width,
    uint32_t& out_height,
    bool& out_has_alpha,
    std::vector<uint8_t>& out_rgba,
    std::string& out_error,
    uint32_t expected_width,
    uint32_t expected_height
) {
    out_width = 0;
    out_height = 0;
    out_has_alpha = false;
    out_rgba.clear();
    out_error.clear();

#ifdef _WIN32
    if (factory_ == nullptr) {
        out_error = "WIC decoder session is not initialized.";
        return false;
    }
    if (data == nullptr || size == 0u) {
        out_error = "Encoded preview image buffer is empty.";
        return false;
    }
    if (size > limits.max_encoded_bytes || size > static_cast<size_t>(std::numeric_limits<DWORD>::max())) {
        out_error = "Encoded preview image exceeds configured maximum byte limit.";
        return false;
    }
    if (!check_magic_bytes(data, size, format)) {
        out_error = "Encoded image does not match its declared bitmap format.";
        return false;
    }

    auto* factory = reinterpret_cast<IWICImagingFactory*>(factory_);

    ComPtr<IWICStream> stream;
    HRESULT hr = factory->CreateStream(stream.put());
    if (FAILED(hr) || !stream) {
        out_error = format_hresult("IWICImagingFactory::CreateStream", hr);
        return false;
    }

    hr = stream->InitializeFromMemory(
        reinterpret_cast<WICInProcPointer>(const_cast<uint8_t*>(data)),
        static_cast<DWORD>(size)
    );
    if (FAILED(hr)) {
        out_error = format_hresult("IWICStream::InitializeFromMemory", hr);
        return false;
    }

    // Use the specific Windows decoder for the declared format instead of auto-detecting codecs.
    const GUID* container = nullptr;
    switch (format) {
        case WicImageFormat::Png: container = &GUID_ContainerFormatPng; break;
        case WicImageFormat::Jpeg: container = &GUID_ContainerFormatJpeg; break;
        case WicImageFormat::Gif: container = &GUID_ContainerFormatGif; break;
        case WicImageFormat::Bmp: container = &GUID_ContainerFormatBmp; break;
        case WicImageFormat::Tiff: container = &GUID_ContainerFormatTiff; break;
    }
    if (!container) return false;

    ComPtr<IWICBitmapDecoder> decoder;
    hr = factory->CreateDecoder(*container, &GUID_VendorMicrosoftBuiltIn, decoder.put());
    if (FAILED(hr) || !decoder) {
        hr = factory->CreateDecoder(*container, nullptr, decoder.put());
    }
    if (FAILED(hr) || !decoder) {
        out_error = format_hresult("IWICImagingFactory::CreateDecoder", hr);
        return false;
    }

    hr = decoder->Initialize(stream.get(), WICDecodeMetadataCacheOnDemand);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapDecoder::Initialize", hr);
        return false;
    }

    // Verify the instantiated WIC decoder's actual container GUID strictly matches the expected media type.
    GUID actual_container{};
    hr = decoder->GetContainerFormat(&actual_container);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapDecoder::GetContainerFormat", hr);
        return false;
    }
    if (!guid_equal(actual_container, *container)) {
        out_error = "Decoded WIC container does not match the declared bitmap format.";
        return false;
    }

    UINT frame_count = 0;
    hr = decoder->GetFrameCount(&frame_count);
    if (FAILED(hr) || frame_count == 0u) {
        out_error = FAILED(hr)
            ? format_hresult("IWICBitmapDecoder::GetFrameCount", hr)
            : "WIC decoder reported zero image frames.";
        return false;
    }

    ComPtr<IWICBitmapFrameDecode> frame;
    hr = decoder->GetFrame(0u, frame.put());
    if (FAILED(hr) || !frame) {
        out_error = format_hresult("IWICBitmapDecoder::GetFrame", hr);
        return false;
    }

    UINT w = 0;
    UINT h = 0;
    hr = frame->GetSize(&w, &h);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapFrameDecode::GetSize", hr);
        return false;
    }
    if (w == 0u || h == 0u) {
        out_error = "Decoded preview image has zero width or height.";
        return false;
    }
    // Enforce exact advertised tier dimensions BEFORE allocating RGBA pixel memory or accepting 1:1.
    if ((expected_width > 0u && static_cast<uint32_t>(w) != expected_width)
        || (expected_height > 0u && static_cast<uint32_t>(h) != expected_height)) {
        out_error = "Decoded preview image dimensions ("
            + std::to_string(w) + "x" + std::to_string(h)
            + ") do not match advertised tier ("
            + std::to_string(expected_width) + "x" + std::to_string(expected_height) + ").";
        return false;
    }
    if (w > limits.max_decode_dimension || h > limits.max_decode_dimension) {
        out_error = "Decoded preview image dimensions exceed configured maximum dimension.";
        return false;
    }

    const uint64_t pixels64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (pixels64 > limits.max_decode_pixels) {
        out_error = "Decoded preview pixel count exceeds configured limit.";
        return false;
    }
    const uint64_t stride64 = static_cast<uint64_t>(w) * 4ULL;
    const uint64_t total_bytes64 = stride64 * static_cast<uint64_t>(h);
    if (stride64 > static_cast<uint64_t>(std::numeric_limits<UINT>::max())
        || total_bytes64 > static_cast<uint64_t>(std::numeric_limits<UINT>::max())
        || total_bytes64 > limits.max_decoded_bytes
        || total_bytes64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        out_error = "Decoded RGBA8 buffer size exceeds configured memory limit.";
        return false;
    }

    WICPixelFormatGUID src_fmt{};
    hr = frame->GetPixelFormat(&src_fmt);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapFrameDecode::GetPixelFormat", hr);
        return false;
    }

    bool has_alpha = wic_pixel_format_has_alpha(src_fmt);
    if (!has_alpha && format == WicImageFormat::Png) {
        ComPtr<IWICPalette> palette;
        if (SUCCEEDED(factory->CreatePalette(palette.put()))
            && SUCCEEDED(frame->CopyPalette(palette.get()))) {
            BOOL pal_alpha = FALSE;
            if (SUCCEEDED(palette->HasAlpha(&pal_alpha)) && pal_alpha == TRUE) {
                has_alpha = true;
            }
        }
    }

    const UINT stride = static_cast<UINT>(stride64);
    const UINT buffer_size = static_cast<UINT>(total_bytes64);
    std::vector<uint8_t> rgba(static_cast<size_t>(total_bytes64));

    if (guid_equal(src_fmt, GUID_WICPixelFormat32bppRGBA)) {
        hr = frame->CopyPixels(nullptr, stride, buffer_size, rgba.data());
        if (FAILED(hr)) {
            out_error = format_hresult("IWICBitmapFrameDecode::CopyPixels", hr);
            return false;
        }
    } else {
        ComPtr<IWICFormatConverter> converter;
        hr = factory->CreateFormatConverter(converter.put());
        if (FAILED(hr) || !converter) {
            out_error = format_hresult("IWICImagingFactory::CreateFormatConverter", hr);
            return false;
        }

        BOOL can_rgba = FALSE;
        const HRESULT can_rgba_hr = converter->CanConvert(src_fmt, GUID_WICPixelFormat32bppRGBA, &can_rgba);
        if (SUCCEEDED(can_rgba_hr) && can_rgba == TRUE) {
            hr = converter->Initialize(
                frame.get(),
                GUID_WICPixelFormat32bppRGBA,
                WICBitmapDitherTypeNone,
                nullptr,
                0.0,
                WICBitmapPaletteTypeCustom
            );
            if (FAILED(hr)) {
                out_error = format_hresult("IWICFormatConverter::Initialize(32bppRGBA)", hr);
                return false;
            }
            hr = converter->CopyPixels(nullptr, stride, buffer_size, rgba.data());
            if (FAILED(hr)) {
                out_error = format_hresult("IWICFormatConverter::CopyPixels(32bppRGBA)", hr);
                return false;
            }
        } else {
            BOOL can_bgra = FALSE;
            const HRESULT can_bgra_hr = converter->CanConvert(src_fmt, GUID_WICPixelFormat32bppBGRA, &can_bgra);
            if (FAILED(can_bgra_hr) || can_bgra != TRUE) {
                out_error = "WIC cannot convert decoded preview pixel format to 32bpp RGBA or BGRA.";
                return false;
            }
            hr = converter->Initialize(
                frame.get(),
                GUID_WICPixelFormat32bppBGRA,
                WICBitmapDitherTypeNone,
                nullptr,
                0.0,
                WICBitmapPaletteTypeCustom
            );
            if (FAILED(hr)) {
                out_error = format_hresult("IWICFormatConverter::Initialize(32bppBGRA)", hr);
                return false;
            }
            hr = converter->CopyPixels(nullptr, stride, buffer_size, rgba.data());
            if (FAILED(hr)) {
                out_error = format_hresult("IWICFormatConverter::CopyPixels(32bppBGRA)", hr);
                return false;
            }
            // Swizzle BGRA -> straight RGBA in place while preserving alpha byte untouched.
            for (size_t i = 0; i + 3u < rgba.size(); i += 4u) {
                const uint8_t b = rgba[i];
                rgba[i] = rgba[i + 2u];
                rgba[i + 2u] = b;
            }
        }
    }

    // Catch grayscale/RGB PNGs using a tRNS transparency key chunk.
    if (!has_alpha && format == WicImageFormat::Png) {
        for (size_t i = 3u; i < rgba.size(); i += 4u) {
            if (rgba[i] != 255u) {
                has_alpha = true;
                break;
            }
        }
    }

    out_width = static_cast<uint32_t>(w);
    out_height = static_cast<uint32_t>(h);
    out_has_alpha = has_alpha;
    out_rgba = std::move(rgba);
    return true;
#else
    (void)data;
    (void)size;
    (void)format;
    (void)limits;
    (void)expected_width;
    (void)expected_height;
    out_error = "WIC image decoding is only available on Windows.";
    return false;
#endif
}

bool WicDecoderSession::decode_encoded_request(
    const PreviewDecodeRequest& req,
    const uint8_t* encoded_data,
    size_t encoded_size,
    PreviewImageFormat actual_format,
    const PreviewLimits& limits,
    DecodedPreviewImage& out_image,
    std::string& out_error
) {
    out_image = DecodedPreviewImage{};
    out_error.clear();

    if (req.source_width == 0u || req.source_height == 0u
        || req.source_width > limits.max_source_dimension
        || req.source_height > limits.max_source_dimension
        || req.source_channels == 0u || req.source_channels > 4u) {
        out_error = "Preview decode request has invalid source image metadata.";
        return false;
    }
    if (req.transport == PreviewTransportKind::HandleV1
        && (req.tier_width == 0u || req.tier_height == 0u)) {
        out_error = "Handle-v1 preview decode request is missing advertised tier dimensions.";
        return false;
    }
    if (actual_format != req.format) {
        out_error = (req.format == PreviewImageFormat::Png)
            ? "Preview response media type does not match advertised PNG tier."
            : "Preview response media type does not match advertised JPEG tier.";
        return false;
    }

    uint32_t dec_w = 0;
    uint32_t dec_h = 0;
    bool dec_alpha = false;
    std::vector<uint8_t> rgba;
    if (!decode_encoded_bytes(
            encoded_data,
            encoded_size,
            actual_format,
            limits,
            dec_w,
            dec_h,
            dec_alpha,
            rgba,
            out_error,
            req.tier_width,
            req.tier_height)) {
        return false;
    }

    out_image.transport = req.transport;
    out_image.producer = req.producer;
    out_image.source_width = req.source_width;
    out_image.source_height = req.source_height;
    out_image.source_channels = req.source_channels;
    out_image.tier_width = (req.tier_width > 0u) ? req.tier_width : dec_w;
    out_image.tier_height = (req.tier_height > 0u) ? req.tier_height : dec_h;
    out_image.decoded_width = dec_w;
    out_image.decoded_height = dec_h;
    out_image.format = actual_format;
    out_image.has_alpha = (req.source_channels == 4u) || dec_alpha;
    out_image.pixels = std::move(rgba);
    return true;
}

bool WicDecoderSession::decode_request(
    const PreviewDecodeRequest& req,
    const PreviewLimits& limits,
    DecodedPreviewImage& out_image,
    std::string& out_error
) {
    out_image = DecodedPreviewImage{};
    out_error.clear();

    if (req.source_width == 0u || req.source_height == 0u
        || req.source_width > limits.max_source_dimension
        || req.source_height > limits.max_source_dimension
        || req.source_channels == 0u || req.source_channels > 4u) {
        out_error = "Preview decode request has invalid source image metadata.";
        return false;
    }

    PreviewImageFormat parsed_format = PreviewImageFormat::Png;
    std::string_view b64_payload;
    if (!parse_preview_data_url(req.url_view(), limits, parsed_format, b64_payload, out_error)) {
        return false;
    }
    if (parsed_format != req.format) {
        out_error = "Preview decode request format does not match data URL MIME type.";
        return false;
    }

    std::vector<uint8_t> encoded_bytes;
    if (!decode_preview_base64(b64_payload, limits.max_encoded_bytes, encoded_bytes, out_error)) {
        return false;
    }

    return decode_encoded_request(
        req,
        encoded_bytes.data(),
        encoded_bytes.size(),
        parsed_format,
        limits,
        out_image,
        out_error
    );
}

bool encode_bgra8_to_png_wic(
    const uint8_t* bgra_pixels,
    uint32_t width,
    uint32_t height,
    std::vector<uint8_t>& out_png,
    std::string& out_error,
    bool include_alpha
) {
    out_png.clear();
    out_error.clear();

#ifdef _WIN32
    if (!bgra_pixels || width == 0u || height == 0u) {
        out_error = "Cannot encode empty image to PNG.";
        return false;
    }
    const uint64_t stride64 = static_cast<uint64_t>(width) * 4ULL;
    const uint64_t total64 = stride64 * static_cast<uint64_t>(height);
    if (stride64 > static_cast<uint64_t>(std::numeric_limits<UINT>::max())
        || total64 > static_cast<uint64_t>(std::numeric_limits<UINT>::max())) {
        out_error = "Exported image dimensions exceed WIC buffer limits.";
        return false;
    }

    const HRESULT com_hr = ::CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool com_init = SUCCEEDED(com_hr);
    if (!com_init && com_hr != RPC_E_CHANGED_MODE) {
        out_error = format_hresult("CoInitializeEx", com_hr);
        return false;
    }
    struct ComUninitGuard {
        bool active = false;
        ~ComUninitGuard() {
            if (active) ::CoUninitialize();
        }
    } com_guard{com_init};

    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = ::CoCreateInstance(
        CLSID_WICImagingFactory,
        nullptr,
        CLSCTX_INPROC_SERVER,
        __uuidof(IWICImagingFactory),
        reinterpret_cast<void**>(factory.put())
    );
    if (hr == REGDB_E_CLASSNOTREG) {
        hr = ::CoCreateInstance(
            CLSID_WICImagingFactory1,
            nullptr,
            CLSCTX_INPROC_SERVER,
            __uuidof(IWICImagingFactory),
            reinterpret_cast<void**>(factory.put())
        );
    }
    if (FAILED(hr) || !factory) {
        out_error = format_hresult("CoCreateInstance(WICImagingFactory)", hr);
        return false;
    }

    ComPtr<IStream> mem_stream;
    hr = ::CreateStreamOnHGlobal(nullptr, TRUE, mem_stream.put());
    if (FAILED(hr) || !mem_stream) {
        out_error = format_hresult("CreateStreamOnHGlobal", hr);
        return false;
    }

    ComPtr<IWICBitmapEncoder> encoder;
    hr = factory->CreateEncoder(GUID_ContainerFormatPng, &GUID_VendorMicrosoftBuiltIn, encoder.put());
    if (FAILED(hr) || !encoder) {
        hr = factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, encoder.put());
    }
    if (FAILED(hr) || !encoder) {
        out_error = format_hresult("IWICImagingFactory::CreateEncoder(PNG)", hr);
        return false;
    }

    hr = encoder->Initialize(mem_stream.get(), WICBitmapEncoderNoCache);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapEncoder::Initialize", hr);
        return false;
    }

    ComPtr<IWICBitmapFrameEncode> frame;
    hr = encoder->CreateNewFrame(frame.put(), nullptr);
    if (FAILED(hr) || !frame) {
        out_error = format_hresult("IWICBitmapEncoder::CreateNewFrame", hr);
        return false;
    }

    hr = frame->Initialize(nullptr);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapFrameEncode::Initialize", hr);
        return false;
    }

    hr = frame->SetSize(static_cast<UINT>(width), static_cast<UINT>(height));
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapFrameEncode::SetSize", hr);
        return false;
    }

    WICPixelFormatGUID target_fmt = include_alpha ? GUID_WICPixelFormat32bppBGRA : GUID_WICPixelFormat24bppBGR;
    hr = frame->SetPixelFormat(&target_fmt);
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapFrameEncode::SetPixelFormat", hr);
        return false;
    }
    if (!include_alpha && !guid_equal(target_fmt, GUID_WICPixelFormat24bppBGR)) {
        out_error = "WIC PNG encoder did not accept the requested RGB format.";
        return false;
    }

    const UINT stride = static_cast<UINT>(stride64);
    const UINT total_bytes = static_cast<UINT>(total64);
    if (guid_equal(target_fmt, GUID_WICPixelFormat32bppBGRA)) {
        hr = frame->WritePixels(
            static_cast<UINT>(height),
            stride,
            total_bytes,
            const_cast<BYTE*>(reinterpret_cast<const BYTE*>(bgra_pixels))
        );
        if (FAILED(hr)) {
            out_error = format_hresult("IWICBitmapFrameEncode::WritePixels", hr);
            return false;
        }
    } else {
        ComPtr<IWICBitmap> src_bitmap;
        hr = factory->CreateBitmapFromMemory(
            static_cast<UINT>(width),
            static_cast<UINT>(height),
            GUID_WICPixelFormat32bppBGRA,
            stride,
            total_bytes,
            const_cast<BYTE*>(reinterpret_cast<const BYTE*>(bgra_pixels)),
            src_bitmap.put()
        );
        if (FAILED(hr) || !src_bitmap) {
            out_error = format_hresult("IWICImagingFactory::CreateBitmapFromMemory", hr);
            return false;
        }

        ComPtr<IWICFormatConverter> converter;
        hr = factory->CreateFormatConverter(converter.put());
        if (FAILED(hr) || !converter) {
            out_error = format_hresult("IWICImagingFactory::CreateFormatConverter", hr);
            return false;
        }
        hr = converter->Initialize(
            src_bitmap.get(),
            target_fmt,
            WICBitmapDitherTypeNone,
            nullptr,
            0.0,
            WICBitmapPaletteTypeCustom
        );
        if (FAILED(hr)) {
            out_error = format_hresult("IWICFormatConverter::Initialize", hr);
            return false;
        }
        hr = frame->WriteSource(converter.get(), nullptr);
        if (FAILED(hr)) {
            out_error = format_hresult("IWICBitmapFrameEncode::WriteSource", hr);
            return false;
        }
    }

    hr = frame->Commit();
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapFrameEncode::Commit", hr);
        return false;
    }
    hr = encoder->Commit();
    if (FAILED(hr)) {
        out_error = format_hresult("IWICBitmapEncoder::Commit", hr);
        return false;
    }

    STATSTG stat{};
    hr = mem_stream->Stat(&stat, STATFLAG_NONAME);
    if (FAILED(hr)) {
        out_error = format_hresult("IStream::Stat", hr);
        return false;
    }
    const ULONGLONG png_size = stat.cbSize.QuadPart;
    if (png_size == 0u || png_size > static_cast<ULONGLONG>(std::numeric_limits<size_t>::max())) {
        out_error = "WIC PNG encoder produced an invalid byte stream size.";
        return false;
    }

    HGLOBAL hglobal = nullptr;
    hr = ::GetHGlobalFromStream(mem_stream.get(), &hglobal);
    if (FAILED(hr) || !hglobal) {
        out_error = format_hresult("GetHGlobalFromStream", hr);
        return false;
    }

    const void* locked = ::GlobalLock(hglobal);
    if (!locked) {
        out_error = "GlobalLock failed reading WIC PNG stream.";
        return false;
    }
    const auto* ptr = static_cast<const uint8_t*>(locked);
    out_png.assign(ptr, ptr + static_cast<size_t>(png_size));
    ::GlobalUnlock(hglobal);
    return true;
#else
    (void)bgra_pixels;
    (void)width;
    (void)height;
    (void)include_alpha;
    out_error = "WIC PNG encoding is only available on Windows.";
    return false;
#endif
}

} // namespace cn::app::preview
