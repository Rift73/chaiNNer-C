#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "update/zip_reader.hpp"

#include "atomic_file.hpp"
#include "update/install_files.hpp"

#include <zlib.h>

#include <algorithm>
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

constexpr uint32_t kLocalSignature = 0x04034b50u;
constexpr uint32_t kCentralSignature = 0x02014b50u;
constexpr uint32_t kEndSignature = 0x06054b50u;
constexpr uint32_t kZip64EndSignature = 0x06064b50u;
constexpr uint32_t kZip64LocatorSignature = 0x07064b50u;
constexpr size_t kChunk = 1u << 20;

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using Handle = std::unique_ptr<void, HandleCloser>;

[[noreturn]] void damaged(std::string_view detail) {
    throw std::runtime_error("The release's zip is damaged: " + std::string(detail) + ".");
}

uint16_t u16(const unsigned char* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8u));
}

uint32_t u32(const unsigned char* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) | (static_cast<uint32_t>(p[2]) << 16u)
        | (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t u64(const unsigned char* p) {
    return static_cast<uint64_t>(u32(p)) | (static_cast<uint64_t>(u32(p + 4)) << 32u);
}

class ZipFile {
public:
    explicit ZipFile(const fs::path& path) : path_(path) {
        const HANDLE handle = ::CreateFileW(cn::files::write_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("The release's zip " + path_utf8(path) + " cannot be opened.");
        }
        handle_.reset(handle);
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(handle, &size)) damaged("its size cannot be read");
        size_ = static_cast<uint64_t>(size.QuadPart);
    }

    uint64_t size() const { return size_; }

    std::vector<unsigned char> read(uint64_t offset, size_t count) const {
        if (offset > size_ || count > size_ - offset) damaged("it ends early");
        std::vector<unsigned char> data(count);
        read_into(offset, data.data(), count);
        return data;
    }

    void read_into(uint64_t offset, unsigned char* out, size_t count) const {
        LARGE_INTEGER at{};
        at.QuadPart = static_cast<LONGLONG>(offset);
        if (!::SetFilePointerEx(handle_.get(), at, nullptr, FILE_BEGIN)) damaged("it cannot be read");
        size_t done = 0;
        while (done < count) {
            DWORD read = 0;
            const DWORD want = static_cast<DWORD>(std::min(count - done, kChunk));
            if (!::ReadFile(handle_.get(), out + done, want, &read, nullptr)) {
                throw std::runtime_error("The release's zip " + path_utf8(path_) + " cannot be read.");
            }
            if (read == 0) damaged("it ends early");
            done += read;
        }
    }

private:
    fs::path path_;
    Handle handle_;
    uint64_t size_ = 0;
};

struct Entry {
    std::string name;
    uint16_t made_by = 0;
    uint16_t flags = 0;
    uint16_t method = 0;
    uint32_t crc = 0;
    uint64_t compressed = 0;
    uint64_t size = 0;
    uint64_t offset = 0;
    uint32_t attributes = 0;
};

// Refuses a name that does not stay below the folder as the plain relative path it reads as.
void check_name(const Entry& entry, bool folder) {
    const std::string_view name = folder ? std::string_view(entry.name).substr(0, entry.name.size() - 1u)
                                         : std::string_view(entry.name);
    // a name not marked UTF-8 is in a code page this reader does not guess
    const bool readable = (entry.flags & 0x0800u) != 0
        || std::all_of(name.begin(), name.end(), [](char c) { return static_cast<unsigned char>(c) < 0x80u; });
    if (!readable || !is_plain_relative_name(name)) {
        throw std::runtime_error("The release's zip holds \"" + entry.name + "\", which is outside its folder.");
    }
}

std::vector<Entry> read_directory(const ZipFile& zip) {
    if (zip.size() < 22u) damaged("it has no directory");
    const size_t tail_size = static_cast<size_t>(std::min<uint64_t>(zip.size(), 22u + 65535u));
    const uint64_t tail_start = zip.size() - tail_size;
    const std::vector<unsigned char> tail = zip.read(tail_start, tail_size);
    size_t end = std::string::npos;
    for (size_t at = tail_size - 22u + 1u; at-- > 0;) {
        // the end record whose comment reaches exactly to the end of the file
        if (u32(&tail[at]) == kEndSignature && at + 22u + u16(&tail[at + 20]) == tail_size) {
            end = at;
            break;
        }
    }
    if (end == std::string::npos) damaged("it has no end record");
    const unsigned char* record = &tail[end];
    if (u16(record + 4) != 0 || u16(record + 6) != 0) damaged("it spans several disks");
    uint64_t count = u16(record + 10);
    uint64_t directory_size = u32(record + 12);
    uint64_t directory_offset = u32(record + 16);
    const uint64_t end_offset = tail_start + end;
    if (count == 0xffffu || directory_size == 0xffffffffu || directory_offset == 0xffffffffu) {
        if (end_offset < 20u) damaged("its zip64 locator is missing");
        const std::vector<unsigned char> locator = zip.read(end_offset - 20u, 20u);
        if (u32(locator.data()) != kZip64LocatorSignature) damaged("its zip64 locator is missing");
        const std::vector<unsigned char> zip64 = zip.read(u64(&locator[8]), 56u);
        if (u32(zip64.data()) != kZip64EndSignature) damaged("its zip64 end record is missing");
        count = u64(&zip64[32]);
        directory_size = u64(&zip64[40]);
        directory_offset = u64(&zip64[48]);
    }
    if (directory_offset > end_offset || directory_size > end_offset - directory_offset) {
        damaged("its directory lies outside it");
    }
    const std::vector<unsigned char> directory = zip.read(directory_offset, static_cast<size_t>(directory_size));
    std::vector<Entry> entries;
    size_t at = 0;
    for (uint64_t i = 0; i < count; ++i) {
        if (at + 46u > directory.size() || u32(&directory[at]) != kCentralSignature) damaged("its directory is cut short");
        const unsigned char* header = &directory[at];
        Entry entry;
        entry.made_by = u16(header + 4);
        entry.flags = u16(header + 8);
        entry.method = u16(header + 10);
        entry.crc = u32(header + 16);
        entry.compressed = u32(header + 20);
        entry.size = u32(header + 24);
        const size_t name_length = u16(header + 28);
        const size_t extra_length = u16(header + 30);
        const size_t comment_length = u16(header + 32);
        entry.attributes = u32(header + 38);
        entry.offset = u32(header + 42);
        if (at + 46u + name_length + extra_length + comment_length > directory.size()) {
            damaged("its directory is cut short");
        }
        entry.name.assign(reinterpret_cast<const char*>(header + 46), name_length);
        // the zip64 sizes and offset, for each field the header marks as too large for it
        const unsigned char* extra = header + 46 + name_length;
        for (size_t x = 0; x + 4u <= extra_length;) {
            const uint16_t id = u16(extra + x);
            const size_t length = u16(extra + x + 2);
            if (x + 4u + length > extra_length) damaged("an entry's extra field is cut short");
            if (id == 0x0001u) {
                size_t field = x + 4u;
                for (uint64_t* value : {&entry.size, &entry.compressed, &entry.offset}) {
                    if (*value != 0xffffffffu) continue;
                    if (field + 8u > x + 4u + length) damaged("an entry's zip64 field is cut short");
                    *value = u64(extra + field);
                    field += 8u;
                }
            }
            x += 4u + length;
        }
        entries.push_back(std::move(entry));
        at += 46u + name_length + extra_length + comment_length;
    }
    return entries;
}

void check_cancel(const std::function<bool()>& cancelled) {
    if (cancelled()) throw std::runtime_error(kUnpackCancelled);
}

void write_entry(const ZipFile& zip, const Entry& entry, uint64_t data_start, const fs::path& destination,
                 const std::function<bool()>& cancel) {
    const HANDLE raw = ::CreateFileW(cn::files::write_path(destination).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                     FILE_ATTRIBUTE_NORMAL, nullptr);
    if (raw == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("The release's file " + entry.name + " cannot be written to "
                                 + path_utf8(destination) + " (Windows error " + std::to_string(::GetLastError()) + ").");
    }
    const Handle out(raw);
    const auto write = [&](const unsigned char* data, size_t count) {
        DWORD done = 0;
        if (count > 0 && (!::WriteFile(out.get(), data, static_cast<DWORD>(count), &done, nullptr) || done != count)) {
            throw std::runtime_error("The release's file " + entry.name + " cannot be written to "
                                     + path_utf8(destination) + " (Windows error " + std::to_string(::GetLastError())
                                     + ").");
        }
    };
    uLong crc = crc32(0L, Z_NULL, 0);
    std::vector<unsigned char> input(kChunk);
    uint64_t read = 0;
    uint64_t written = 0;
    if (entry.method == 0) {
        if (entry.compressed != entry.size) damaged("the stored file " + entry.name + " has two sizes");
        while (read < entry.compressed) {
            check_cancel(cancel);
            const size_t count = static_cast<size_t>(std::min<uint64_t>(entry.compressed - read, kChunk));
            zip.read_into(data_start + read, input.data(), count);
            crc = crc32(crc, input.data(), static_cast<uInt>(count));
            write(input.data(), count);
            read += count;
        }
        written = read;
    } else {
        z_stream stream{};
        if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) throw std::runtime_error("zlib cannot start to inflate.");
        struct InflateEnd {
            z_stream* stream;
            ~InflateEnd() { inflateEnd(stream); }
        } ender{&stream};
        std::vector<unsigned char> output(kChunk);
        int status = Z_OK;
        while (status != Z_STREAM_END) {
            if (stream.avail_in == 0) {
                check_cancel(cancel);
                if (read == entry.compressed) damaged("the file " + entry.name + " is cut short");
                const size_t count = static_cast<size_t>(std::min<uint64_t>(entry.compressed - read, kChunk));
                zip.read_into(data_start + read, input.data(), count);
                read += count;
                stream.next_in = input.data();
                stream.avail_in = static_cast<uInt>(count);
            }
            stream.next_out = output.data();
            stream.avail_out = static_cast<uInt>(output.size());
            status = inflate(&stream, Z_NO_FLUSH);
            if (status != Z_OK && status != Z_STREAM_END) damaged("the file " + entry.name + " does not inflate");
            const size_t produced = output.size() - stream.avail_out;
            written += produced;
            if (written > entry.size) damaged("the file " + entry.name + " is larger than its zip says");
            crc = crc32(crc, output.data(), static_cast<uInt>(produced));
            write(output.data(), produced);
        }
        if (stream.avail_in != 0 || read != entry.compressed) damaged("the file " + entry.name + " has data after its end");
    }
    if (written != entry.size || crc != entry.crc) damaged("the file " + entry.name + " does not match its CRC-32");
}

} // namespace

void unpack_zip(const fs::path& zip_path, const fs::path& folder, const std::function<bool()>& cancel) {
    const ZipFile zip(zip_path);
    const std::vector<Entry> entries = read_directory(zip);
    std::set<std::string> files;
    for (const Entry& entry : entries) {
        check_cancel(cancel);
        const bool is_folder = entry.name.ends_with('/');
        check_name(entry, is_folder);
        if ((entry.made_by >> 8u) == 3u) {
            // made on Unix: the kind of entry is in the mode bits
            const uint32_t kind = (entry.attributes >> 16u) & 0170000u;
            if (kind == 0120000u) {
                throw std::runtime_error("The release's zip holds the symlink \"" + entry.name + "\": only files are unpacked.");
            }
            if (kind != 0 && kind != 0100000u && kind != 0040000u) {
                throw std::runtime_error("The release's zip holds the special file \"" + entry.name + "\": only files are unpacked.");
            }
        }
        if ((entry.flags & 0x0041u) != 0) {
            throw std::runtime_error("The release's zip holds the encrypted file \"" + entry.name + "\": it cannot be unpacked.");
        }
        if (entry.method != 0 && entry.method != 8) {
            throw std::runtime_error("The release's zip holds \"" + entry.name + "\" compressed by method "
                                     + std::to_string(entry.method) + ": only stored and deflated files are unpacked.");
        }
        const fs::path destination = folder / utf8_path(entry.name);
        if (is_folder) {
            if (entry.size != 0) damaged("the folder " + entry.name + " has data");
            fs::create_directories(cn::files::write_path(destination));
            continue;
        }
        if ((entry.attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            throw std::runtime_error("The release's zip holds the folder \"" + entry.name + "\" without its slash.");
        }
        std::string folded = entry.name;
        for (char& c : folded) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
        if (!files.insert(folded).second) {
            throw std::runtime_error("The release's zip holds \"" + entry.name + "\" twice.");
        }
        const std::vector<unsigned char> local = zip.read(entry.offset, 30u);
        if (u32(local.data()) != kLocalSignature) damaged("the file " + entry.name + " has no header");
        const uint64_t name_end = entry.offset + 30u + u16(&local[26]);
        const std::vector<unsigned char> local_name = zip.read(entry.offset + 30u, u16(&local[26]));
        if (std::string_view(reinterpret_cast<const char*>(local_name.data()), local_name.size()) != entry.name) {
            damaged("the file " + entry.name + " has another name in its header");
        }
        const uint64_t data_start = name_end + u16(&local[28]);
        if (data_start > zip.size() || entry.compressed > zip.size() - data_start) {
            damaged("the file " + entry.name + " lies outside it");
        }
        fs::create_directories(cn::files::write_path(destination.parent_path()));
        write_entry(zip, entry, data_start, destination, cancel);
    }
}

} // namespace cn::app::update
