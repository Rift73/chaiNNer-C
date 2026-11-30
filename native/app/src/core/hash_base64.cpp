#include "core/hash_base64.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

namespace cn::app {
namespace {

inline uint32_t rotl32(uint32_t x, uint32_t n) noexcept {
    return (x << n) | (x >> (32u - n));
}

constexpr std::array<uint32_t, 64> kMd5Shift = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
};

constexpr std::array<uint32_t, 64> kMd5K = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu,
    0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
    0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
    0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
    0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
    0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u,
    0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u,
    0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
    0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u,
};

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8u)
        | (static_cast<uint32_t>(p[2]) << 16u)
        | (static_cast<uint32_t>(p[3]) << 24u);
}

void md5_compress(std::array<uint32_t, 4>& state, const uint8_t block[64]) noexcept {
    std::array<uint32_t, 16> m{};
    for (size_t i = 0; i < 16; ++i) {
        m[i] = load_le32(block + i * 4);
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];

    for (uint32_t i = 0; i < 64; ++i) {
        uint32_t f = 0;
        uint32_t g = 0;
        if (i < 16) {
            f = (b & c) | ((~b) & d);
            g = i;
        } else if (i < 32) {
            f = (d & b) | ((~d) & c);
            g = (5u * i + 1u) & 15u;
        } else if (i < 48) {
            f = b ^ c ^ d;
            g = (3u * i + 5u) & 15u;
        } else {
            f = c ^ (b | (~d));
            g = (7u * i) & 15u;
        }
        const uint32_t temp = d;
        d = c;
        c = b;
        b = b + rotl32(a + f + kMd5K[i] + m[g], kMd5Shift[i]);
        a = temp;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
}

} // namespace

std::string md5_hex(std::string_view data) {
    std::array<uint32_t, 4> state = {
        0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u
    };

    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    size_t offset = 0;
    while (data.size() - offset >= 64) {
        md5_compress(state, bytes + offset);
        offset += 64;
    }

    uint8_t tail[128]{};
    const size_t rem = data.size() - offset;
    if (rem > 0) {
        std::memcpy(tail, bytes + offset, rem);
    }
    tail[rem] = 0x80u;

    const size_t total_tail = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    for (size_t i = 0; i < 8; ++i) {
        tail[total_tail - 8 + i] = static_cast<uint8_t>((bit_len >> (i * 8u)) & 0xFFu);
    }

    md5_compress(state, tail);
    if (total_tail == 128) {
        md5_compress(state, tail + 64);
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(32);
    for (uint32_t word : state) {
        for (int i = 0; i < 4; ++i) {
            const uint8_t byte = static_cast<uint8_t>((word >> (i * 8)) & 0xFFu);
            out.push_back(kHex[byte >> 4u]);
            out.push_back(kHex[byte & 0x0Fu]);
        }
    }
    return out;
}

std::optional<std::string> base64_decode(std::string_view input) {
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
        t[static_cast<size_t>('-')] = 62; // URL-safe tolerance
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();

    std::string out;
    out.reserve((input.size() * 3) / 4);

    uint32_t accum = 0;
    int bits = 0;
    bool seen_pad = false;

    for (unsigned char ch : input) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            continue;
        }
        if (ch == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) {
            return std::nullopt;
        }
        const int8_t v = kTable[ch];
        if (v < 0) {
            return std::nullopt;
        }
        accum = (accum << 6u) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((accum >> static_cast<uint32_t>(bits)) & 0xFFu));
        }
    }
    return out;
}

std::string utc_iso_timestamp() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t t = system_clock::to_time_t(now);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &t);
#else
    gmtime_r(&t, &utc);
#endif
    char buf[32]{};
    const int n = std::snprintf(
        buf,
        sizeof(buf),
        "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
        utc.tm_year + 1900,
        utc.tm_mon + 1,
        utc.tm_mday,
        utc.tm_hour,
        utc.tm_min,
        utc.tm_sec,
        static_cast<int>(ms.count())
    );
    if (n <= 0) {
        return "1970-01-01T00:00:00.000Z";
    }
    return std::string(buf, static_cast<size_t>(n));
}

} // namespace cn::app
