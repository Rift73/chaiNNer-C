#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "update/tar_reader.hpp"

#include "atomic_file.hpp"
#include "update/install_files.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

constexpr size_t kChunk = 1u << 20;
constexpr size_t kBlock = 512;

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using Handle = std::unique_ptr<void, HandleCloser>;

// The archive's bytes as tar reads them: the gzip stream inflated, its CRC-32 and size checked by zlib.
class GzipStream {
public:
    GzipStream(const fs::path& path, const std::atomic<bool>& cancel)
        : name_(path_utf8(path.filename())), cancel_(cancel), input_(kChunk) {
        const HANDLE handle = ::CreateFileW(cn::files::write_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("The archive " + path_utf8(path) + " cannot be opened (Windows error "
                                     + std::to_string(::GetLastError()) + ").");
        }
        file_.reset(handle);
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(handle, &size)) damaged("its size cannot be read");
        size_ = static_cast<uint64_t>(size.QuadPart);
        // 16 + the window: a gzip stream only, with its header and trailer
        if (inflateInit2(&stream_, 16 + MAX_WBITS) != Z_OK) throw std::runtime_error("zlib cannot start to inflate.");
    }

    ~GzipStream() { inflateEnd(&stream_); }

    GzipStream(const GzipStream&) = delete;
    GzipStream& operator=(const GzipStream&) = delete;

    [[noreturn]] void damaged(std::string_view detail) const {
        throw std::runtime_error("The archive " + name_ + " is damaged: " + std::string(detail) + ".");
    }

    // The share of the archive's file read so far.
    double fraction() const { return size_ == 0 ? 1.0 : static_cast<double>(consumed_) / static_cast<double>(size_); }

    // Up to `count` bytes into `out`; fewer only where the stream ends.
    size_t read(unsigned char* out, size_t count) {
        size_t done = 0;
        while (done < count && !ended_) {
            if (cancel_.load()) throw std::runtime_error("The unpacking was cancelled.");
            stream_.next_out = out + done;
            stream_.avail_out = static_cast<uInt>(std::min(count - done, kChunk));
            const uInt before = stream_.avail_out;
            const int status = inflate(&stream_, Z_NO_FLUSH);
            done += before - stream_.avail_out;
            if (status == Z_STREAM_END) {
                ended_ = true;
            } else if (status != Z_OK && status != Z_BUF_ERROR) {
                damaged("it does not inflate");
            } else if (stream_.avail_in == 0 && stream_.avail_out != 0) {
                // zlib has given all it has of the input read so far
                fill();
            }
        }
        return done;
    }

    // Exactly `count` bytes, else the archive is cut short.
    void read_exact(unsigned char* out, size_t count) {
        if (read(out, count) != count) damaged("it is cut short");
    }

    // After the tar's end: only zeros may follow, then nothing after the gzip stream.
    void finish() {
        std::vector<unsigned char> rest(kChunk);
        while (!ended_) {
            const size_t count = read(rest.data(), rest.size());
            if (std::any_of(rest.begin(), rest.begin() + static_cast<std::ptrdiff_t>(count),
                            [](unsigned char c) { return c != 0; })) {
                damaged("it has data after its end");
            }
        }
        if (stream_.avail_in != 0 || consumed_ != size_) damaged("it has data after its gzip stream");
    }

private:
    void fill() {
        if (consumed_ == size_) damaged("it is cut short");
        DWORD read = 0;
        const DWORD want = static_cast<DWORD>(std::min<uint64_t>(size_ - consumed_, kChunk));
        if (!::ReadFile(file_.get(), input_.data(), want, &read, nullptr)) {
            throw std::runtime_error("The archive " + name_ + " cannot be read (Windows error "
                                     + std::to_string(::GetLastError()) + ").");
        }
        if (read == 0) damaged("it is cut short");
        consumed_ += read;
        stream_.next_in = input_.data();
        stream_.avail_in = read;
    }

    std::string name_;
    const std::atomic<bool>& cancel_;
    Handle file_;
    uint64_t size_ = 0;
    uint64_t consumed_ = 0;
    std::vector<unsigned char> input_;
    z_stream stream_{};
    bool ended_ = false;
};

// A header's text field: up to its first NUL.
std::string_view text_field(const unsigned char* header, size_t offset, size_t length) {
    const auto* begin = reinterpret_cast<const char*>(header + offset);
    return std::string_view(begin, std::find(begin, begin + length, '\0') - begin);
}

// A header's octal number: digits, then spaces or NULs; the base-256 form is not read.
uint64_t octal_field(const GzipStream& gzip, const unsigned char* header, size_t offset, size_t length) {
    uint64_t value = 0;
    size_t at = offset;
    while (at < offset + length && header[at] == ' ') ++at;
    const size_t digits = at;
    for (; at < offset + length && header[at] >= '0' && header[at] <= '7'; ++at) {
        if (value > (UINT64_MAX >> 3u)) gzip.damaged("a header's number is too large");
        value = (value << 3u) | static_cast<uint64_t>(header[at] - '0');
    }
    if (at == digits) gzip.damaged("a header's number is not octal");
    for (; at < offset + length; ++at) {
        if (header[at] != ' ' && header[at] != '\0') gzip.damaged("a header's number is not octal");
    }
    return value;
}

std::string_view kind_of(char type) {
    switch (type) {
        case '1': return "hard link";
        case '2': return "symlink";
        case '3': return "character device";
        case '4': return "block device";
        case '6': return "FIFO";
        case '7': return "contiguous file";
        case 'x': return "pax header";
        case 'g': return "pax global header";
        case 'L': return "GNU long name";
        case 'K': return "GNU long link name";
        default: return "unknown entry";
    }
}

void write_file(GzipStream& gzip, const std::string& name, uint64_t size, const fs::path& destination) {
    const HANDLE raw = ::CreateFileW(cn::files::write_path(destination).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                     FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("The archive's file " + name + " cannot be written to " + path_utf8(destination)
                                 + " (Windows error " + std::to_string(::GetLastError()) + ").");
    }
    const Handle out(raw);
    std::vector<unsigned char> buffer(static_cast<size_t>(std::min<uint64_t>(size, kChunk)));
    uint64_t left = size;
    while (left > 0) {
        const size_t count = static_cast<size_t>(std::min<uint64_t>(left, kChunk));
        gzip.read_exact(buffer.data(), count);
        DWORD done = 0;
        if (!::WriteFile(out.get(), buffer.data(), static_cast<DWORD>(count), &done, nullptr) || done != count) {
            throw std::runtime_error("The archive's file " + name + " cannot be written to " + path_utf8(destination)
                                     + " (Windows error " + std::to_string(::GetLastError()) + ").");
        }
        left -= count;
    }
    // the data's padding to a whole block
    std::array<unsigned char, kBlock> padding{};
    if (const size_t tail = static_cast<size_t>(size % kBlock); tail != 0) gzip.read_exact(padding.data(), kBlock - tail);
}

} // namespace

void unpack_tar_gz(const fs::path& archive, const fs::path& folder, const std::function<void(double)>& progress,
                   const std::atomic<bool>& cancel) {
    GzipStream gzip(archive, cancel);
    std::set<std::string> names;
    std::array<unsigned char, kBlock> header{};
    while (true) {
        if (gzip.read(header.data(), kBlock) != kBlock) gzip.damaged("it is cut short or has no end");
        if (std::all_of(header.begin(), header.end(), [](unsigned char c) { return c == 0; })) break;

        // the checksum: the header's bytes added up with its own field read as spaces
        uint64_t sum = 0;
        for (size_t i = 0; i < kBlock; ++i) sum += (i >= 148u && i < 156u) ? ' ' : header[i];
        if (octal_field(gzip, header.data(), 148, 8) != sum) gzip.damaged("a header's checksum is wrong");
        if (std::string_view(reinterpret_cast<const char*>(&header[257]), 8) != std::string_view("ustar\0" "00", 8)) {
            gzip.damaged("it is not a ustar archive");
        }

        const std::string_view base = text_field(header.data(), 0, 100);
        const std::string_view prefix = text_field(header.data(), 345, 155);
        std::string name = prefix.empty() ? std::string(base) : std::string(prefix) + "/" + std::string(base);
        const char type = static_cast<char>(header[156]);
        const uint64_t size = octal_field(gzip, header.data(), 124, 12);
        if (type != '0' && type != '\0' && type != '5') {
            throw std::runtime_error("The archive holds the " + std::string(kind_of(type)) + " \"" + name
                                     + "\": only files and folders are unpacked.");
        }
        const bool is_folder = type == '5';
        if (is_folder && name.ends_with('/')) name.pop_back();
        // a name outside ASCII is in an encoding this reader does not guess
        if (!std::all_of(name.begin(), name.end(), [](char c) { return static_cast<unsigned char>(c) < 0x80u; })
            || !is_plain_relative_name(name)) {
            throw std::runtime_error("The archive holds \"" + name + "\", which is outside its folder.");
        }
        std::string folded = name;
        for (char& c : folded) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        if (!names.insert(folded).second) throw std::runtime_error("The archive holds \"" + name + "\" twice.");

        const fs::path destination = folder / utf8_path(name);
        if (is_folder) {
            if (size != 0) gzip.damaged("the folder " + name + " has data");
            fs::create_directories(cn::files::write_path(destination));
            continue;
        }
        fs::create_directories(cn::files::write_path(destination.parent_path()));
        write_file(gzip, name, size, destination);
        progress(gzip.fraction());
    }
    gzip.finish();
    progress(1.0);
}

} // namespace cn::app::update
