#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>

#include "core/clipboard_image.hpp"

#include "atomic_file.hpp"
#include "preview/wic_decoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <vector>

namespace cn::app {
namespace {

using preview::WicImageFormat;
constexpr size_t kMaxClipboardBytes = 256u * 1024u * 1024u;
constexpr std::array<uint8_t, 8> kPngSignature{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};

struct ClipboardFormat {
    UINT id;
    WicImageFormat image_format;
    bool packed_dib = false;
};

const auto& clipboard_formats() noexcept {
    static const std::array formats{
        ClipboardFormat{::RegisterClipboardFormatW(L"PNG"), WicImageFormat::Png},
        ClipboardFormat{::RegisterClipboardFormatW(L"image/png"), WicImageFormat::Png},
        ClipboardFormat{CF_DIBV5, WicImageFormat::Bmp, true},
        ClipboardFormat{CF_DIB, WicImageFormat::Bmp, true},
        ClipboardFormat{::RegisterClipboardFormatW(L"JFIF"), WicImageFormat::Jpeg},
        ClipboardFormat{::RegisterClipboardFormatW(L"image/jpeg"), WicImageFormat::Jpeg},
        ClipboardFormat{::RegisterClipboardFormatW(L"GIF"), WicImageFormat::Gif},
        ClipboardFormat{::RegisterClipboardFormatW(L"image/gif"), WicImageFormat::Gif},
        ClipboardFormat{::RegisterClipboardFormatW(L"BMP"), WicImageFormat::Bmp},
        ClipboardFormat{::RegisterClipboardFormatW(L"image/bmp"), WicImageFormat::Bmp},
        ClipboardFormat{CF_TIFF, WicImageFormat::Tiff},
        ClipboardFormat{::RegisterClipboardFormatW(L"TIFF"), WicImageFormat::Tiff},
        ClipboardFormat{::RegisterClipboardFormatW(L"image/tiff"), WicImageFormat::Tiff},
    };
    return formats;
}

bool offered(UINT format) noexcept {
    return format != 0 && ::IsClipboardFormatAvailable(format) != FALSE;
}

struct ClipboardBitmap {
    ClipboardFormat format{};
    std::vector<uint8_t> bytes;
};

ClipboardBitmap capture_clipboard_bitmap(uint32_t sequence, uint32_t chain_format) {
    if (!::OpenClipboard(nullptr)) return {};
    struct CloseClipboard {
        ~CloseClipboard() { ::CloseClipboard(); }
    } close;

    // A newer clipboard item must not satisfy an earlier Paste. A chain owns
    // the paste even when its bytes cannot be read or parsed.
    if ((sequence != 0 && ::GetClipboardSequenceNumber() != sequence) || offered(chain_format)) {
        return {};
    }

    for (const auto& format : clipboard_formats()) {
        if (!offered(format.id)) continue;
        const auto memory = ::GetClipboardData(format.id);
        if (!memory) continue;
        const size_t size = ::GlobalSize(memory);
        const size_t prefix = format.packed_dib ? sizeof(BITMAPFILEHEADER) : 0u;
        if (size == 0u || size > kMaxClipboardBytes - prefix) continue;
        const auto* data = static_cast<const uint8_t*>(::GlobalLock(memory));
        if (!data) continue;
        struct GlobalUnlock {
            HGLOBAL memory;
            ~GlobalUnlock() { ::GlobalUnlock(memory); }
        } unlock{memory};
        if (format.image_format == WicImageFormat::Png
            && (size < kPngSignature.size() || std::memcmp(data, kPngSignature.data(), kPngSignature.size()) != 0)) {
            continue;
        }

        ClipboardBitmap bitmap{format, std::vector<uint8_t>(prefix + size)};
        std::memcpy(bitmap.bytes.data() + prefix, data, size);
        return bitmap;
    }
    return {};
}

bool add_bmp_header(std::vector<uint8_t>& bytes) {
    const auto dib = std::span<const uint8_t>(bytes).subspan(sizeof(BITMAPFILEHEADER));
    if (dib.size() < sizeof(BITMAPCOREHEADER)) return false;

    DWORD header_size = 0;
    std::memcpy(&header_size, dib.data(), sizeof(header_size));
    if (header_size > dib.size()) return false;

    uint64_t pixel_offset = header_size;
    if (header_size == sizeof(BITMAPCOREHEADER)) {
        BITMAPCOREHEADER header{};
        std::memcpy(&header, dib.data(), sizeof(header));
        if (header.bcBitCount == 0u || header.bcPlanes != 1u) return false;
        if (header.bcBitCount <= 8u) pixel_offset += (1u << header.bcBitCount) * sizeof(RGBTRIPLE);
    } else {
        if (header_size != sizeof(BITMAPINFOHEADER) && header_size != 52u && header_size != 56u
            && header_size != sizeof(BITMAPV4HEADER) && header_size != sizeof(BITMAPV5HEADER)) {
            return false;
        }
        BITMAPINFOHEADER header{};
        std::memcpy(&header, dib.data(), sizeof(header));
        if (header.biBitCount == 0u || header.biPlanes != 1u) return false;
        if (header_size == sizeof(BITMAPINFOHEADER) && header.biCompression == BI_BITFIELDS) {
            pixel_offset += 3u * sizeof(DWORD);
        }
        const uint64_t color_count = header.biClrUsed != 0u ? header.biClrUsed
            : header.biBitCount <= 8u ? (1u << header.biBitCount) : 0u;
        pixel_offset += color_count * sizeof(RGBQUAD);
    }
    if (pixel_offset >= dib.size()) return false;

    // A clipboard DIB is the BMP file body. Keep its masks and packed pixel data intact.
    BITMAPFILEHEADER file{};
    file.bfType = 0x4d42u; // BM
    file.bfSize = static_cast<DWORD>(bytes.size());
    file.bfOffBits = static_cast<DWORD>(sizeof(file) + pixel_offset);
    std::memcpy(bytes.data(), &file, sizeof(file));
    return true;
}

std::span<const uint8_t> png_file_bytes(std::span<const uint8_t> data) noexcept {
    // Win32 GlobalSize can include allocation padding. The file ends at IEND.
    size_t pos = kPngSignature.size();
    while (pos <= data.size() && data.size() - pos >= 12u) {
        const uint32_t length = (static_cast<uint32_t>(data[pos]) << 24u)
            | (static_cast<uint32_t>(data[pos + 1u]) << 16u)
            | (static_cast<uint32_t>(data[pos + 2u]) << 8u)
            | data[pos + 3u];
        if (length > data.size() - pos - 12u) return {};
        if (length == 0u && std::memcmp(data.data() + pos + 4u, "IEND", 4u) == 0) {
            return data.first(pos + 12u);
        }
        pos += 12u + length;
    }
    return {};
}

std::string png_filename(std::span<const uint8_t> png) {
    std::array<uint8_t, 32> digest{};
    const NTSTATUS result = ::BCryptHash(
        BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
        const_cast<uint8_t*>(png.data()), static_cast<ULONG>(png.size()),
        digest.data(), static_cast<ULONG>(digest.size())
    );
    if (result < 0) return {};

    constexpr char kHex[] = "0123456789abcdef";
    std::string name = "chaiNNer-clipboard-";
    for (const uint8_t byte : std::span(digest).first<16>()) {
        name += kHex[byte >> 4u];
        name += kHex[byte & 0x0fu];
    }
    return name + ".png";
}

void publish_png(const std::filesystem::path& path, std::span<const uint8_t> png) {
    std::error_code stat_error;
    if (std::filesystem::file_size(cn::files::write_path(path), stat_error) == png.size() && !stat_error) return;

    cn::files::AtomicTarget target(path);
    target.check();
    const HANDLE file = ::CreateFileW(target.temp().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw cn::files::FileError(static_cast<int>(::GetLastError()), true, path);
    }

    DWORD error = ERROR_SUCCESS;
    for (size_t pos = 0; pos < png.size();) {
        DWORD written = 0;
        const auto chunk = static_cast<DWORD>(std::min(png.size() - pos, size_t{1024u * 1024u}));
        if (!::WriteFile(file, png.data() + pos, chunk, &written, nullptr)) {
            error = ::GetLastError();
            break;
        }
        if (written == 0u) {
            error = ERROR_WRITE_FAULT;
            break;
        }
        pos += written;
    }
    if (error == ERROR_SUCCESS && !::FlushFileBuffers(file)) {
        error = ::GetLastError();
    }
    if (!::CloseHandle(file) && error == ERROR_SUCCESS) error = ::GetLastError();
    if (error != ERROR_SUCCESS) throw cn::files::FileError(static_cast<int>(error), true, path);
    (void)target.commit();
}

} // namespace

bool is_clipboard_image_available() noexcept {
    return std::ranges::any_of(clipboard_formats(), [](const auto& item) { return offered(item.id); });
}

std::filesystem::path store_clipboard_image(
    uint32_t clipboard_sequence,
    uint32_t chain_clipboard_format,
    std::string& out_error
) {
    out_error.clear();
    auto captured = capture_clipboard_bitmap(clipboard_sequence, chain_clipboard_format);
    if (captured.bytes.empty() || (captured.format.packed_dib && !add_bmp_header(captured.bytes))) return {};

    const bool source_png = captured.format.image_format == WicImageFormat::Png;
    std::span<const uint8_t> input = captured.bytes;
    if (source_png) {
        input = png_file_bytes(input);
        if (input.empty()) return {};
    }

    preview::WicDecoderSession decoder;
    if (!decoder.initialize(out_error)) return {};
    preview::PreviewLimits limits;
    limits.max_decode_dimension = 16384u;
    limits.max_decode_pixels = kMaxClipboardBytes / 4u;
    limits.max_decoded_bytes = kMaxClipboardBytes;
    limits.max_encoded_bytes = kMaxClipboardBytes;
    uint32_t width = 0, height = 0;
    bool has_alpha = false;
    std::vector<uint8_t> rgba;
    std::string decode_error;
    if (!decoder.decode_bitmap_bytes(input.data(), input.size(), captured.format.image_format, limits,
                                     width, height, has_alpha, rgba, decode_error)) return {};

    bool transparent = false;
    for (size_t i = 3u; i < rgba.size(); i += 4u) {
        if (rgba[i] != 255u) {
            transparent = true;
            break;
        }
    }

    std::vector<uint8_t> encoded_png;
    std::span<const uint8_t> png = input;
    if (!source_png || !transparent) {
        // Stock encodes opaque clipboard images as RGB. An existing transparent
        // PNG keeps its original bytes, including RGB beneath transparent pixels.
        captured.bytes = std::vector<uint8_t>{};
        for (size_t i = 0; i < rgba.size(); i += 4u) std::swap(rgba[i], rgba[i + 2u]);
        if (!preview::encode_bgra8_to_png_wic(rgba.data(), width, height, encoded_png, out_error, transparent)) {
            return {};
        }
        png = encoded_png;
    }
    rgba = std::vector<uint8_t>{};

    const auto name = png_filename(png);
    if (name.empty()) {
        out_error = "Could not hash the clipboard PNG.";
        return {};
    }
    auto path = std::filesystem::temp_directory_path() / name;
    publish_png(path, png);
    return path;
}

} // namespace cn::app
