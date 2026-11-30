#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "authoring/uuid.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>

namespace cn::app {
namespace {

bool is_hex_digit(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

bool is_valid_utf8_id(std::string_view s) noexcept {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 <= 0x7Fu) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;
            if (b0 == 0xEDu && b1 >= 0xA0u) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false;
            if (b0 == 0xF4u && b1 > 0x8Fu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

std::string format_uuid_bytes_v4(std::array<uint8_t, 16> bytes) {
    bytes[6] = static_cast<uint8_t>((bytes[6] & 0x0Fu) | 0x40u);
    bytes[8] = static_cast<uint8_t>((bytes[8] & 0x3Fu) | 0x80u);

    char buf[37]{};
    std::snprintf(
        buf,
        sizeof(buf),
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        static_cast<unsigned int>(bytes[0]),
        static_cast<unsigned int>(bytes[1]),
        static_cast<unsigned int>(bytes[2]),
        static_cast<unsigned int>(bytes[3]),
        static_cast<unsigned int>(bytes[4]),
        static_cast<unsigned int>(bytes[5]),
        static_cast<unsigned int>(bytes[6]),
        static_cast<unsigned int>(bytes[7]),
        static_cast<unsigned int>(bytes[8]),
        static_cast<unsigned int>(bytes[9]),
        static_cast<unsigned int>(bytes[10]),
        static_cast<unsigned int>(bytes[11]),
        static_cast<unsigned int>(bytes[12]),
        static_cast<unsigned int>(bytes[13]),
        static_cast<unsigned int>(bytes[14]),
        static_cast<unsigned int>(bytes[15])
    );
    return std::string(buf, 36);
}

#ifdef _WIN32
bool try_win32_uuid_create(std::string& out) {
    using UuidCreateFn = long(__stdcall*)(GUID*);
    static const UuidCreateFn fn = []() -> UuidCreateFn {
        HMODULE mod = ::LoadLibraryW(L"rpcrt4.dll");
        if (!mod) return nullptr;
        return reinterpret_cast<UuidCreateFn>(::GetProcAddress(mod, "UuidCreate"));
    }();
    if (!fn) return false;

    GUID guid{};
    constexpr long kRpcSOk = 0L;
    constexpr long kRpcSUuidLocalOnly = 1824L;
    const long status = fn(&guid);
    if (status != kRpcSOk && status != kRpcSUuidLocalOnly) {
        return false;
    }

    char buf[37]{};
    std::snprintf(
        buf,
        sizeof(buf),
        "%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        static_cast<unsigned long>(guid.Data1),
        static_cast<unsigned int>(guid.Data2),
        static_cast<unsigned int>(guid.Data3),
        static_cast<unsigned int>(guid.Data4[0]),
        static_cast<unsigned int>(guid.Data4[1]),
        static_cast<unsigned int>(guid.Data4[2]),
        static_cast<unsigned int>(guid.Data4[3]),
        static_cast<unsigned int>(guid.Data4[4]),
        static_cast<unsigned int>(guid.Data4[5]),
        static_cast<unsigned int>(guid.Data4[6]),
        static_cast<unsigned int>(guid.Data4[7])
    );
    out.assign(buf, 36);
    return true;
}

bool try_win32_bcrypt_random(std::array<uint8_t, 16>& out_bytes) {
    using BCryptGenRandomFn = long(__stdcall*)(void*, unsigned char*, unsigned long, unsigned long);
    static const BCryptGenRandomFn fn = []() -> BCryptGenRandomFn {
        HMODULE mod = ::LoadLibraryW(L"bcrypt.dll");
        if (!mod) return nullptr;
        return reinterpret_cast<BCryptGenRandomFn>(::GetProcAddress(mod, "BCryptGenRandom"));
    }();
    if (!fn) return false;

    constexpr unsigned long kUseSystemPreferredRng = 0x00000002ul;
    const long status = fn(nullptr, out_bytes.data(), static_cast<unsigned long>(out_bytes.size()), kUseSystemPreferredRng);
    return status == 0L;
}
#endif

} // namespace

std::string generate_uuid_v4() {
#ifdef _WIN32
    std::string win_uuid;
    if (try_win32_uuid_create(win_uuid)) {
        return win_uuid;
    }
    std::array<uint8_t, 16> win_bytes{};
    if (try_win32_bcrypt_random(win_bytes)) {
        return format_uuid_bytes_v4(win_bytes);
    }
#endif

    std::array<uint8_t, 16> bytes{};
    std::random_device rd;
    for (size_t i = 0; i < 16; i += 4) {
        const uint32_t w = rd();
        bytes[i + 0] = static_cast<uint8_t>((w >> 0u) & 0xFFu);
        bytes[i + 1] = static_cast<uint8_t>((w >> 8u) & 0xFFu);
        bytes[i + 2] = static_cast<uint8_t>((w >> 16u) & 0xFFu);
        bytes[i + 3] = static_cast<uint8_t>((w >> 24u) & 0xFFu);
    }
    return format_uuid_bytes_v4(bytes);
}

bool is_uuid_string(std::string_view s) noexcept {
    if (s.size() != 36) return false;
    for (size_t i = 0; i < 36; ++i) {
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (s[i] != '-') return false;
        } else if (!is_hex_digit(s[i])) {
            return false;
        }
    }
    return true;
}

bool is_valid_graph_id(std::string_view id) noexcept {
    if (id.empty() || id.size() > 256) {
        return false;
    }
    if (id.front() == ' ' || id.front() == '\t' || id.back() == ' ' || id.back() == '\t') {
        return false;
    }
    for (unsigned char c : id) {
        if (c < 0x20u || c == 0x7Fu) {
            return false;
        }
    }
    return is_valid_utf8_id(id);
}

std::string make_source_handle(std::string_view node_id, int output_id) {
    std::string out;
    out.reserve(node_id.size() + 12);
    out.append(node_id);
    out.push_back('-');
    out.append(std::to_string(output_id));
    return out;
}

std::string make_target_handle(std::string_view node_id, int input_id) {
    std::string out;
    out.reserve(node_id.size() + 12);
    out.append(node_id);
    out.push_back('-');
    out.append(std::to_string(input_id));
    return out;
}

} // namespace cn::app
