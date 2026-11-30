#include "platform/vsview_bridge.hpp"
#include "preview/hdr_color.hpp"
#include "render/windows_display_color.hpp"
#include <DirectXPackedVector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <deque>
#include <fstream>

namespace cn::app {
namespace {

constexpr uint32_t kRingSize = 128;
constexpr uint32_t kMaxWidth = 1920;
constexpr uint32_t kMaxHeight = 1080;
constexpr uint64_t kLeaseMs = 2500;
constexpr uint64_t kDiscoveryIntervalMs = 500;

// VSV1, little-endian. Header, event ring and pixels share the producer's named mutex.
struct Header {
    char magic[4];
    uint32_t producer_pid;
    uint32_t mode;
    uint32_t width;
    uint32_t height;
    uint32_t sequence;
    uint64_t producer_heartbeat;
    uint64_t consumer_heartbeat;
    uint32_t consumer_pid;
    uint32_t write_count;
    uint32_t read_count;
    int32_t frame;
    int32_t output;
    uint32_t capture_us;
};

static_assert(sizeof(Header) == 64 && offsetof(Header, producer_heartbeat) == 24
    && offsetof(Header, consumer_pid) == 40 && offsetof(Header, frame) == 52);
static_assert(sizeof(VsviewInput) == 32);
constexpr size_t kPixelsOffset = sizeof(Header) + kRingSize * sizeof(VsviewInput);
constexpr size_t kMapSize = kPixelsOffset + kMaxWidth * kMaxHeight * 4u;

// Optional trailer after the original map. All accesses use the same mutex
// as the picture. A detached older producer exposes only the original map.
struct FrameWake {
    char magic[4];
    uint32_t pending;
    uint64_t window;
};
static_assert(sizeof(FrameWake) == 16 && kMapSize % alignof(FrameWake) == 0);

struct DirectFrame {
    char magic[4];
    uint32_t consumer_pid, allocation, width, height, encoding, revision;
    float origin_x, origin_y, dx_x, dx_y, dy_x, dy_y;
};
static_assert(sizeof(DirectFrame) == 52);
constexpr size_t kDirectOffset = kMapSize + sizeof(FrameWake);
struct SurfaceState { char magic[4]; uint32_t flags; };
constexpr size_t kSurfaceOffset = kDirectOffset + sizeof(DirectFrame);
struct HdrFrame {
    char magic[4];
    uint32_t consumer_pid;
    int32_t source_primaries, source_transfer, source_matrix, source_range, primaries, transfer;
};
static_assert(sizeof(HdrFrame) == 32);
constexpr size_t kHdrOffset = kSurfaceOffset + sizeof(SurfaceState);

// Coordinates are in source pixels and refer to the centre of each destination pixel.
// Qt paints its controls premultiplied over a transparent hole at the video item.
void composite_sdr(preview::DecodedPreviewImage& canvas, const DirectFrame& f, const uint8_t* source) {
    const auto w = canvas.decoded_width, h = canvas.decoded_height;
    for (uint32_t y = 0; y < h; ++y) {
        const double base_x = f.origin_x + (y + 0.5) * f.dy_x;
        const double base_y = f.origin_y + (y + 0.5) * f.dy_y;
        auto* dst = canvas.pixels.data() + size_t(y) * w * 4;
        for (uint32_t x = 0; x < w; ++x, dst += 4) {
            if (dst[3] == 255) continue;
            const double sx = base_x + (x + 0.5) * f.dx_x;
            const double sy = base_y + (x + 0.5) * f.dx_y;
            if (sx >= 0 && sy >= 0 && sx < f.width && sy < f.height) {
                const uint8_t* rgb = source + (size_t(sy) * f.width + size_t(sx)) * 4;
                if (!dst[3]) {
                    std::memcpy(dst, rgb, 3);
                } else {
                    const unsigned inv = 255 - dst[3];
                    for (unsigned c = 0; c != 3; ++c)
                        dst[c] = static_cast<uint8_t>(std::min(255u, dst[c] + (rgb[c] * inv + 127) / 255));
                }
            }
            dst[3] = 255;
        }
    }
}

void composite_hdr(preview::DecodedPreviewImage& canvas, const DirectFrame& f, const uint16_t* source,
                   int transfer, float sdr_white) {
    using DirectX::PackedVector::XMConvertFloatToHalf;
    using namespace preview::hdr;
    static const auto ui = [] {
        std::array<float, 256> values{};
        for (size_t i = 0; i < values.size(); ++i) values[i] = srgb_to_linear(float(i) / 255.0f);
        return values;
    }();
    const auto& table = transfer_table(transfer);
    auto half = std::make_shared<std::vector<uint16_t>>(canvas.pixels.size());
    const auto w = canvas.decoded_width, h = canvas.decoded_height;
    for (uint32_t y = 0; y < h; ++y) {
        const double bx = f.origin_x + (y + 0.5) * f.dy_x;
        const double by = f.origin_y + (y + 0.5) * f.dy_y;
        for (uint32_t x = 0; x < w; ++x) {
            const size_t offset = (size_t(y) * w + x) * 4;
            auto* qt = canvas.pixels.data() + offset;
            auto* out = half->data() + offset;
            const unsigned alpha = qt[3];
            const double sx = bx + (x + 0.5) * f.dx_x, sy = by + (x + 0.5) * f.dx_y;
            Rgb light{}, fallback{};
            if (alpha != 255 && sx >= 0 && sy >= 0 && sx < f.width && sy < f.height) {
                light = scrgb(source + (size_t(sy) * f.width + size_t(sx)) * 4, table, transfer == kHlg);
                fallback = tone_map(light);
            }
            for (unsigned c = 0; c < 3; ++c) {
                const float a = alpha / 255.0f;
                const unsigned straight = alpha ? std::min(255u, (qt[c] * 255u + alpha / 2) / alpha) : 0u;
                out[c] = XMConvertFloatToHalf(ui[straight] * sdr_white * a + light[c] * (1.0f - a));
                qt[c] = uint8_t(std::min(255L, std::lround(qt[c] + fallback[c] * (255 - alpha))));
            }
            out[3] = 0x3c00;  // half-float 1.0
            qt[3] = 255;
        }
    }
    canvas.scrgb = std::move(half);
}

class TryLock {
public:
    explicit TryLock(HANDLE mutex) : mutex_(mutex), result_(::WaitForSingleObject(mutex, 0)) {}
    ~TryLock() {
        if (result_ == WAIT_OBJECT_0 || result_ == WAIT_ABANDONED) ::ReleaseMutex(mutex_);
    }
    explicit operator bool() const noexcept { return result_ == WAIT_OBJECT_0; }

private:
    HANDLE mutex_;
    DWORD result_;
};

bool fresh(uint64_t heartbeat, uint64_t now) noexcept {
    return heartbeat != 0 && heartbeat <= now && now - heartbeat < kLeaseMs;
}

std::string chain_key(std::string_view node_id) {
    std::string key;
    for (const auto ch : node_id) {
        const auto byte = static_cast<unsigned char>(ch);
        if ((byte & 0xc0u) == 0x80u) continue;  // One replacement per UTF-8 character.
        const bool ascii = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
            || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        key.push_back(ascii ? ch : '_');
    }
    return key;
}

std::wstring mapping_name(const std::filesystem::path& file) {
    std::ifstream stream(file, std::ios::binary);
    std::array<char, 35> data{};
    stream.read(data.data(), data.size());
    auto size = stream.gcount();
    if (size > 32 && data[static_cast<size_t>(size - 1)] == '\n') --size;
    if (size > 32 && data[static_cast<size_t>(size - 1)] == '\r') --size;
    if (size != 32 || !std::all_of(data.begin(), data.begin() + 32, [](char ch) {
            return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
        })) return {};
    return L"Local\\chaiNNerC-vsview-" + std::wstring(data.begin(), data.begin() + 32);
}

void set_update(PreviewTextureUpdates& updates, uint32_t slot, PreviewTextureUpdate update) {
    if (updates.size() <= slot) updates.resize(slot + 1);
    updates[slot] = std::move(update);
}

} // namespace

struct VsviewBridge::Channel {
    explicit Channel(std::filesystem::path file) : discovery_file(std::move(file)) {}
    ~Channel() { close(); }

    void close() noexcept {
        if (data) {
            // If Qt is publishing a frame, lease expiry handles the detach.
            if (TryLock lock(mutex); lock) {
                auto header = read();
                if (header.consumer_pid == ::GetCurrentProcessId()) {
                    if (wake) {
                        wake->window = 0;
                        wake->pending = 0;
                    }
                    if (direct) direct->consumer_pid = 0;
                    if (hdr) hdr->consumer_pid = 0;
                    header.consumer_pid = 0;
                    header.consumer_heartbeat = 0;
                    header.write_count = header.read_count;
                    write(header);
                }
            }
            ::UnmapViewOfFile(data);
            data = nullptr;
            wake = nullptr;
            direct = nullptr;
            surfaces = nullptr;
            hdr = nullptr;
        }
        if (video) ::UnmapViewOfFile(std::exchange(video, nullptr));
        video_allocation = 0;
        video_bytes = 0;
        if (mutex) ::CloseHandle(std::exchange(mutex, nullptr));
        sequence = 0;
        retry_frame = false;
        pending.clear();
    }

    void discover(uint64_t now) {
        if (data || now < next_discovery) return;
        next_discovery = now + kDiscoveryIntervalMs;
        const auto name = mapping_name(discovery_file);
        if (name.empty()) return;
        const HANDLE mapping = ::OpenFileMappingW(FILE_MAP_WRITE, FALSE, name.c_str());
        if (!mapping) return;
        mutex = ::OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, (name + L"-lock").c_str());
        if (mutex) {
            data = static_cast<uint8_t*>(::MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, kHdrOffset + sizeof(HdrFrame)));
            if (data) {
                auto* candidate = reinterpret_cast<HdrFrame*>(data + kHdrOffset);
                if (std::memcmp(candidate->magic, "VSH1", 4) == 0) hdr = candidate;
            } else {
                data = static_cast<uint8_t*>(::MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, kHdrOffset));
            }
            if (data) {
                const auto* candidate = reinterpret_cast<const SurfaceState*>(data + kSurfaceOffset);
                if (std::memcmp(candidate->magic, "VSM1", 4) == 0) surfaces = candidate;
            } else {
                data = static_cast<uint8_t*>(::MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, kSurfaceOffset));
            }
            if (data) {
                auto* candidate = reinterpret_cast<DirectFrame*>(data + kDirectOffset);
                if (std::memcmp(candidate->magic, "VSD2", 4) == 0) direct = candidate;
            } else {
                data = static_cast<uint8_t*>(::MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, kDirectOffset));
            }
            if (data) {
                auto* trailer = reinterpret_cast<FrameWake*>(data + kMapSize);
                if (std::memcmp(trailer->magic, "VSW1", 4) == 0) wake = trailer;
            } else {
                data = static_cast<uint8_t*>(::MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, kMapSize));
            }
            if (direct) base_name = name;
        }
        ::CloseHandle(mapping);
        if (!data) close();
    }

    bool composite(preview::DecodedPreviewImage& image, float sdr_white) {
        if (!direct || !direct->allocation) return true;
        const auto& f = *direct;
        const bool high_depth = f.encoding == 2 && hdr && hdr->primaries == 9 &&
            (hdr->transfer == preview::hdr::kPq || hdr->transfer == preview::hdr::kHlg);
        const size_t pixel_bytes = high_depth ? 8u : 4u;
        if ((!high_depth && f.encoding != 1) || !f.width || !f.height ||
            f.width > std::numeric_limits<size_t>::max() / pixel_bytes / f.height) return false;
        const size_t bytes = size_t(f.width) * f.height * pixel_bytes;
        if (f.allocation != video_allocation || video_bytes != bytes) {
            const auto name = base_name + L"-video-" + std::to_wstring(f.allocation);
            const HANDLE mapping = ::OpenFileMappingW(FILE_MAP_READ, FALSE, name.c_str());
            if (!mapping) return false;
            auto* next = static_cast<const uint8_t*>(::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes));
            ::CloseHandle(mapping);
            if (!next) return false;
            if (video) ::UnmapViewOfFile(video);
            video = next;
            video_bytes = bytes;
            video_allocation = f.allocation;
        }
        if (high_depth) composite_hdr(image, f, reinterpret_cast<const uint16_t*>(video), hdr->transfer, sdr_white);
        else composite_sdr(image, f, video);
        return true;
    }

    Header read() const noexcept {
        Header header{};
        std::memcpy(&header, data, sizeof(header));
        return header;
    }

    void write(const Header& header) const noexcept { std::memcpy(data, &header, sizeof(header)); }

    void flush(Header& header) {
        while (!pending.empty() && header.write_count - header.read_count < kRingSize) {
            const auto offset = sizeof(Header) + (header.write_count % kRingSize) * sizeof(VsviewInput);
            std::memcpy(data + offset, &pending.front(), sizeof(VsviewInput));
            pending.pop_front();
            ++header.write_count;
        }
    }

    std::filesystem::path discovery_file;
    VsviewState state;
    HANDLE mutex = nullptr;
    uint8_t* data = nullptr;
    FrameWake* wake = nullptr;
    DirectFrame* direct = nullptr;
    const SurfaceState* surfaces = nullptr;
    HdrFrame* hdr = nullptr;
    std::wstring base_name;
    const uint8_t* video = nullptr;
    uint32_t video_allocation = 0;
    size_t video_bytes = 0;
    uint64_t next_discovery = 0;
    uint64_t last_contact = 0;
    uint64_t watch_revision = 0;
    uint32_t sequence = 0;
    bool visible = false;
    bool retry_frame = false;
    std::deque<VsviewInput> pending;
};

VsviewBridge::VsviewBridge() = default;
VsviewBridge::~VsviewBridge() = default;

bool VsviewBridge::refresh_display_color(HWND window, bool poll_active_hdr) {
    const auto now = GetTickCount64();
    if (poll_active_hdr && (!hdr_display_ || now < next_color_check_)) return false;
    next_color_check_ = now + 1000;
    const auto color = window_display_color(window);
    if (color.hdr == hdr_display_ && color.sdr_white == sdr_white_) return false;
    hdr_display_ = color.hdr;
    sdr_white_ = color.sdr_white;
    for (const auto& [_, channel] : channels_) channel->sequence = 0;
    return true;
}

void VsviewBridge::set_storage_dir(const std::filesystem::path& storage) {
    directory_ = storage / L"vapoursynth" / L"chains";
}

void VsviewBridge::detach() noexcept { channels_.clear(); }

bool VsviewBridge::synchronize(std::span<const VsviewRequest> requests, PreviewTextureUpdates& updates) {
    bool visibility_changed = false;
    ++watch_revision_;
    for (const auto& request : requests) {
        auto [it, inserted] = channels_.try_emplace(request.node_id);
        if (inserted) {
            auto file = directory_ / chain_key(request.node_id) / L"vsview.bridge";
            it->second = std::make_unique<Channel>(std::move(file));
        }
        auto& channel = *it->second;
        channel.watch_revision = watch_revision_;
        visibility_changed |= inserted || channel.visible != request.visible;
        channel.visible = request.visible;
        if (!channel.visible) clear_picture(channel, updates);
    }
    std::erase_if(channels_, [&](const auto& entry) {
        if (entry.second->watch_revision == watch_revision_) return false;
        clear_picture(*entry.second, updates);
        return true;
    });
    return visibility_changed;
}

void VsviewBridge::clear_picture(Channel& channel, PreviewTextureUpdates& updates) {
    if (!channel.state.width) return;
    set_update(updates, channel.state.texture_slot, {PreviewTextureOpKind::Clear, ++next_generation_, {}});
    channel.state.width = channel.state.height = channel.sequence = 0;
}

void VsviewBridge::poll_channel(Channel& channel, HWND editor, bool draw_enabled, bool frames_only, PreviewTextureUpdates& updates) {
    auto now = ::GetTickCount64();
    if (frames_only && !channel.wake) return;
    if (!frames_only) channel.discover(now);
    if (!channel.data) return;
    auto& state = channel.state;
    {
        TryLock lock(channel.mutex);
        if (!lock && (!channel.last_contact || fresh(channel.last_contact, now))) {
            channel.retry_frame |= frames_only;
            return;
        }
        if (lock && frames_only && !channel.wake->pending) return;
        channel.retry_frame = false;
        auto header = lock ? channel.read() : Header{};
        now = ::GetTickCount64();
        if (lock && std::memcmp(header.magic, "VSV1", 4) == 0 && header.producer_pid != 0
                && fresh(header.producer_heartbeat, now) && header.mode <= static_cast<uint32_t>(VsviewMode::Failed)) {
            channel.last_contact = now;
            const uint32_t pid = ::GetCurrentProcessId();
            const bool other_owner = header.consumer_pid && header.consumer_pid != pid
                && fresh(header.consumer_heartbeat, now);
            const bool invalid_frame = header.sequence && (!header.width || !header.height
                || header.width > kMaxWidth || header.height > kMaxHeight);
            state.producer_pid = header.producer_pid;
            state.mode = invalid_frame ? VsviewMode::Failed : static_cast<VsviewMode>(header.mode);
            if (other_owner) state.mode = VsviewMode::InUse;
            if (!other_owner && state.mode != VsviewMode::Failed && !state.texture_slot) {
                std::array<bool, preview::kVsviewTextureSlots> used{};
                for (const auto& [node_id, other] : channels_) {
                    if (other->state.texture_slot) used[other->state.texture_slot - preview::kFirstVsviewTextureSlot] = true;
                }
                const auto slot = std::ranges::find(used, false);
                if (slot != used.end()) state.texture_slot = preview::kFirstVsviewTextureSlot
                    + static_cast<uint32_t>(slot - used.begin());
                else state.mode = VsviewMode::NoSlot;
            }

            if (state.mode == VsviewMode::InUse || state.mode == VsviewMode::Failed || state.mode == VsviewMode::NoSlot) {
                if (header.consumer_pid == pid) {
                    if (channel.wake) {
                        channel.wake->window = 0;
                        channel.wake->pending = 0;
                    }
                    header.consumer_pid = 0;
                    header.consumer_heartbeat = 0;
                    header.write_count = header.read_count;
                    channel.write(header);
                }
                clear_picture(channel, updates);
                state.texture_slot = 0;
                channel.pending.clear();
                return;
            }

            if (channel.direct) channel.direct->consumer_pid = pid;
            if (channel.hdr) channel.hdr->consumer_pid = pid;
            if (header.consumer_pid != pid || !fresh(header.consumer_heartbeat, now)) {
                // Do not replay commands left by a previous consumer.
                header.write_count = header.read_count;
                channel.pending.clear();
            }
            header.consumer_pid = pid;
            header.consumer_heartbeat = now;
            if (channel.wake) {
                channel.wake->window = channel.visible && draw_enabled ? reinterpret_cast<uintptr_t>(editor) : 0;
                channel.wake->pending = 0;
            }
            channel.flush(header);
            channel.write(header);
            state.frame = header.frame;
            state.output = header.output;
            state.viewer_popup = channel.surfaces && channel.surfaces->flags;

            if (state.mode != VsviewMode::Embedded || !channel.visible || !draw_enabled) return;
            if (!header.sequence || header.sequence == channel.sequence) return;

            const size_t bytes = size_t(header.width) * header.height * 4u;
            preview::DecodedPreviewImage image;
            image.source_width = image.tier_width = image.decoded_width = header.width;
            image.source_height = image.tier_height = image.decoded_height = header.height;
            image.source_channels = 3;
            image.pixels.assign(channel.data + kPixelsOffset, channel.data + kPixelsOffset + bytes);
            if (!channel.composite(image, sdr_white_)) {
                channel.retry_frame = true;
                return;
            }
            state.width = header.width;
            state.height = header.height;
            state.generation = ++next_generation_;
            channel.sequence = header.sequence;
            set_update(updates, state.texture_slot, {PreviewTextureOpKind::Upload, state.generation, std::move(image)});
            return;
        }
    }
    clear_picture(channel, updates);
    channel.close();
    channel.last_contact = 0;
    channel.next_discovery = now + kDiscoveryIntervalMs;
    state = {};
}

bool VsviewBridge::poll(HWND editor, bool draw_enabled, bool frames_only, PreviewTextureUpdates& updates) {
    bool changed = false;
    for (const auto& [node_id, channel] : channels_) {
        const auto previous = channel->state;
        poll_channel(*channel, editor, draw_enabled, frames_only, updates);
        changed |= channel->visible && previous != channel->state;
    }
    return changed;
}

UINT VsviewBridge::service_interval_ms() const noexcept {
    if (channels_.empty()) return 0;
    for (const auto& [id, channel] : channels_) {
        if (channel->retry_frame) return USER_TIMER_MINIMUM;
        if (channel->visible && channel->data && !channel->wake && channel->state.can_toggle()) return 40;
    }
    return static_cast<UINT>(kDiscoveryIntervalMs);
}

const VsviewState* VsviewBridge::state(const std::string& node_id) const {
    const auto it = channels_.find(node_id);
    return it == channels_.end() ? nullptr : &it->second->state;
}

bool VsviewBridge::send(const std::string& node_id, VsviewInput input) {
    const auto it = channels_.find(node_id);
    if (it == channels_.end()) return false;
    auto& channel = *it->second;
    if (!channel.data || !channel.state.can_toggle()) return false;
    auto& pending = channel.pending;
    if (input.kind == VsviewInputKind::Move && !pending.empty() && pending.back().kind == input.kind) {
        pending.back() = input;
    } else {
        if (pending.size() >= kRingSize) {
            pending.clear();
            pending.push_back({VsviewInputKind::ReleaseFocus});
        }
        pending.push_back(input);
    }
    if (TryLock lock(channel.mutex); lock) {
        auto header = channel.read();
        const auto now = ::GetTickCount64();
        if (header.consumer_pid != ::GetCurrentProcessId() || !fresh(header.producer_heartbeat, now)) {
            pending.clear();
            return false;
        }
        channel.flush(header);
        channel.write(header);
    }
    return true;
}

} // namespace cn::app
