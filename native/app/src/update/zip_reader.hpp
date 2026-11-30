#pragma once

#include <filesystem>
#include <functional>

namespace cn::app::update {

// Unpacks a release's zip into `folder` (which must exist), one file after another, checking each
// against its CRC-32 and sizes. Strict: only stored and deflated files and folders are unpacked;
// an encrypted entry, another compression method, a link or any other kind of entry, a name that
// reaches outside `folder` (absolute, a drive, `..`, a backslash) or that Windows would read as
// something else (a device name, a trailing dot or space), a name given twice, or a zip that is
// not whole is refused. Throws, saying why, also when `cancelled` answers true (asked before each file
// and before each piece of up to 1 MiB of one); what was written stays for the caller to remove.
void unpack_zip(const std::filesystem::path& zip, const std::filesystem::path& folder,
                const std::function<bool()>& cancelled);

// What unpack_zip and the staging throw when the update is cancelled.
inline constexpr const char* kUnpackCancelled = "The update was cancelled while it was unpacked.";

} // namespace cn::app::update
