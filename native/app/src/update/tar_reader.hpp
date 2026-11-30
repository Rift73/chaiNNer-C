#pragma once

#include <atomic>
#include <filesystem>
#include <functional>

namespace cn::app::update {

// Unpacks a gzip-compressed tar (the integrated Python's archive) into `folder` (which must exist),
// one file after another; `progress` receives 0 to 1 as the archive is read. Strict: only the regular
// files and folders of a ustar archive are unpacked, with the long names its prefix field holds; a
// link, a device, a pax or GNU extension or any other kind of entry, a name that reaches outside
// `folder` (absolute, a drive, `..`, a backslash) or that Windows would read as something else (a
// device name, a trailing dot or space), a name given twice, a header whose checksum is wrong, or an
// archive that is not whole is refused. Throws, saying why, also when `cancel` is set; what was
// written stays for the caller to remove.
void unpack_tar_gz(const std::filesystem::path& archive, const std::filesystem::path& folder,
                   const std::function<void(double)>& progress, const std::atomic<bool>& cancel);

} // namespace cn::app::update
