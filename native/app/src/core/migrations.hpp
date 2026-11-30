#pragma once

#include "core/json.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

// Entry of the later modern migration table. Legacy and early modern stages run before it.
inline constexpr int kMinSupportedModernMigration = 31;
inline constexpr int kTargetMigration = 47;

// Safely validates and extracts a finite, integral, non-negative JSON migration
// version in [0, INT_MAX] before casting to int.
std::optional<int> parse_migration_version(const JsonValue& value) noexcept;
// Stock versionToMigration for versioned chains with no explicit migration index.
std::optional<int> stock_migration_for_version(std::string_view version) noexcept;

// True iff migration is a supported older modern version [31..46] that migrates into 47.
inline constexpr bool is_supported_modern_migration(int migration) noexcept {
    return migration >= kMinSupportedModernMigration && migration < kTargetMigration;
}

// Deterministic RFC 4122 UUIDv5 matching src/common/util.ts::deriveUniqueId
// (SHA-1 over namespace 48f168a5-48dc-48b3-a7c7-2c3eedb08602 + UTF-8 input).
std::string derive_unique_id(std::string_view input);

// ECMAScript WhiteSpace and LineTerminator characters used by trim() and /\s/.
constexpr bool is_ecmascript_whitespace(char32_t cp) noexcept {
    return cp == U' '
        || (cp >= U'\t' && cp <= U'\r')
        || cp == 0x00A0u
        || cp == 0x1680u
        || (cp >= 0x2000u && cp <= 0x200Au)
        || cp == 0x2028u
        || cp == 0x2029u
        || cp == 0x202Fu
        || cp == 0x205Fu
        || cp == 0x3000u
        || cp == 0xFEFFu;
}

// Trims ECMAScript whitespace from UTF-8 text.
std::string_view trim_ecmascript_whitespace(std::string_view s) noexcept;

// Exact ECMAScript StringToNumber (Number(str)): handles Unicode whitespace,
// empty->0, Infinity/-Infinity, unsigned 0b/0o/0x literals, and StrDecimalLiteral.
double ecmascript_string_to_number(std::string_view raw) noexcept;

struct ChnMigrationResult {
    bool ok = false;
    int target_migration = kTargetMigration;
    std::string error;
    // When ok == false and requires_view_only == true, semantic migration could not
    // preserve all legacy data without loss; `content` is left untouched and callers
    // should open the original chain view-only with `error` as the reason.
    bool requires_view_only = false;
};

// Applies stock migrations [from_migration .. 46] atomically on parsed .chn `content` JSON.
// Caller must verify the original MD5 checksum before calling this function.
// Leaves `content` unmodified on failure or when semantic view-only fallback is required.
ChnMigrationResult migrate_chn_content(JsonValue& content, int from_migration);

} // namespace cn::app
