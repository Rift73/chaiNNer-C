#pragma once

#include "update/release_source.hpp"
#include "update/update_host.hpp"

#include <atomic>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app::update {

// The install this process runs from, and where the installer reports to.
struct InstallContext {
    std::filesystem::path install;
    // The running program's file name.
    std::string executable;
    // `<user data>\update-result.json`: the install itself for a portable install.
    std::filesystem::path result;
};

// While Update now downloads and stages a release: the process and the zip it downloads into, in the
// install, so that the start after an exit that cut the staging short removes the zip and its .part.
inline constexpr std::string_view kDownloadRecord = "update-download.txt";
struct DownloadRecord {
    ProcessMark owner;
    std::filesystem::path zip;
};
std::string download_record_text(const DownloadRecord& record);
// Throws when the record is not whole.
DownloadRecord parse_download_record(std::string_view text);
// At a start: removes the download a staging left (only a `*-update-*.zip` and its .part) and the
// record, unless the process that recorded it still runs.
void remove_cut_download(const std::filesystem::path& install, const UpdateHost& host);

// A release downloaded, checked and unpacked into the install, ready to be swapped in.
struct StagedUpdate {
    std::string release;
    std::filesystem::path zip;
    std::filesystem::path unpacked;
    std::filesystem::path root;
};

// The result of an update the installer finished before this start (update-result.json).
struct UpdateResult {
    bool ok = false;
    std::string release;
    std::string message;
    std::string zip;
};

void write_update_result(const std::filesystem::path& file, const UpdateResult& result);

// The last update's result, once: the file is removed after it is read. Nothing when there is no
// result; throws, after removing it, when it cannot be read, is not whole JSON or has no boolean "ok".
std::optional<UpdateResult> take_update_result(const std::filesystem::path& file);

// The install's staged list, or nothing (warned) when there is none or it is not whole.
std::optional<StagedList> read_staged_list(const std::filesystem::path& install, const UpdateHost& host);

// Throws, saying why, before anything is downloaded: the install cannot be written, an update is
// waiting for the app to close, the install has no release-files.txt, or another running process
// stages an update of it.
void check_can_stage(const InstallContext& context, const UpdateHost& host);

// Unpacks a downloaded zip whose SHA-256 was checked into `<install>\.update-new`, lists every
// staged file of the entries the release owns (update-staged.txt), checks that the installer can run
// and plans the swap, so a refusal shows in the app. On any error, and when `cancelled` answers true
// while it unpacks or lists, the staged folder, its list and the zip are removed, and the error is thrown.
StagedUpdate stage_zip(const InstallContext& context, const UpdateHost& host, const std::string& release,
                       const std::filesystem::path& zip, const std::function<bool()>& cancelled);

// Update now: checks the install, fetches the latest release, downloads its zip for this PC into
// `downloads` under a name of its own, checks it against GitHub's SHA-256 and stages it.
// `progress` receives 0 to 100. `cancel` stops the download and the unpacking; nothing of the
// update is left then.
StagedUpdate stage_update(const InstallContext& context, const UpdateHost& host, HttpSource& source,
                          const std::filesystem::path& downloads, const std::function<void(double)>& progress,
                          const std::atomic<bool>& cancel);

// Removes a staged update that will not be installed: its folder, list and zip. The app calls it at
// quit for every staged update it did not hand to the installer.
void discard_update(const StagedUpdate& update);

// Writes the update's plan (durably, last), the installer and the files a user can finish it with
// into the install, then starts the installer, detached, to run once this process has ended. The
// caller ends the app. Throws when the update may not be installed or the installer does not start,
// and removes those files then; why goes to the result the next start reports, and the zip stays.
void start_installer(const InstallContext& context, const UpdateHost& host, const StagedUpdate& update);

// The entries that swap the staged update into the install.
std::vector<PlanEntry> plan_update(const InstallContext& context, const StagedUpdate& update);

} // namespace cn::app::update
