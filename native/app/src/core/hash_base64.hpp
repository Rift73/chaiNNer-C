#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

// RFC 1321 MD5 digest formatted as 32 lowercase hexadecimal characters,
// matching Node.js crypto.createHash('md5').update(utf8).digest('hex').
std::string md5_hex(std::string_view data);

// Standard Base64 decoder (ignores ASCII whitespace, accepts optional '=' padding).
// Returns std::nullopt on invalid characters.
std::optional<std::string> base64_decode(std::string_view input);

// Formats current UTC timestamp as ISO-8601 "YYYY-MM-DDTHH:MM:SS.mmmZ"
// matching JS Date.prototype.toISOString().
std::string utc_iso_timestamp();

} // namespace cn::app
