#include "update/staging.hpp"

#include "atomic_file.hpp"
#include "authoring/uuid.hpp"
#include "update/install_files.hpp"
#include "update/installer_scripts.hpp"
#include "update/zip_reader.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

fs::path in(const fs::path& folder, std::string_view name) {
    return folder / utf8_path(name);
}

// Removes what a failed step leaves; a removal that fails too is warned, so the first error stays the one thrown.
void remove_quietly(const UpdateHost& host, const fs::path& path) {
    try {
        remove_entry(path);
    } catch (const std::exception& error) {
        host.warn(std::string("Unable to remove ") + path_utf8(path) + ": " + error.what());
    }
}

std::vector<std::string> read_release_list(const fs::path& folder) {
    const fs::path file = in(folder, kReleaseFiles);
    if (!entry_exists(file)) {
        throw std::runtime_error(
            path_utf8(folder) + " has no list of its release's files (" + std::string(kReleaseFiles)
            + "): the update is not installed. Install the new release by hand."
        );
    }
    return parse_release_files(read_text_file(file));
}

Platform this_platform() {
    return Platform::Windows;
}

std::string_view this_arch() {
#if defined(_M_X64) || defined(__x86_64__)
    return "x64";
#elif defined(_M_ARM64)
    return "arm64";
#else
    return "ia32";
#endif
}

} // namespace

void write_update_result(const fs::path& file, const UpdateResult& result) {
    JsonValue json = JsonValue::make_object();
    json.set("ok", JsonValue(result.ok));
    json.set("release", JsonValue(result.release));
    json.set("message", JsonValue(result.message));
    json.set("zip", JsonValue(result.zip));
    write_text_file(file, json.stringify_js());
}

std::optional<UpdateResult> take_update_result(const fs::path& file) {
    if (!entry_exists(file)) return std::nullopt;
    std::string text;
    try {
        text = read_text_file(file);
    } catch (const std::exception& error) {
        remove_entry(file);
        throw std::runtime_error(std::string("Could not read the last update's result: ") + error.what());
    }
    remove_entry(file);
    const JsonParseResult parsed = parse_json(text);
    if (!parsed.ok || !parsed.value.is_object()) {
        throw std::runtime_error("Could not read the last update's result: " + (parsed.ok ? "not an object" : parsed.error));
    }
    const auto text_of = [&](std::string_view key) {
        const JsonValue* value = parsed.value.find(key);
        return value != nullptr && value->is_string() ? value->as_string() : std::string{};
    };
    // both installers write a JSON boolean: anything else is not a result, and not a failed update
    const JsonValue* ok = parsed.value.find("ok");
    if (ok == nullptr || !ok->is_bool()) {
        throw std::runtime_error("Could not read the last update's result: its \"ok\" is not true or false");
    }
    return UpdateResult{ok->as_bool(), text_of("release"), text_of("message"), text_of("zip")};
}

std::optional<StagedList> read_staged_list(const fs::path& install, const UpdateHost& host) {
    try {
        return parse_staged_list(read_text_file(in(install, kStagedList)));
    } catch (const std::exception& error) {
        host.warn(std::string("The list of the staged update cannot be read: Error: ") + error.what());
        return std::nullopt;
    }
}

void check_can_stage(const InstallContext& context, const UpdateHost& host) {
    const fs::path& target = context.install;
    check_install_writable(target);
    if (entry_exists(in(target, kJournal))) {
        throw std::runtime_error("An update of this install is already waiting for chaiNNer-C to close.");
    }
    if (!entry_exists(in(target, kReleaseFiles))) {
        throw std::runtime_error(
            "This chaiNNer-C has no list of the files it owns (" + std::string(kReleaseFiles)
            + "), so it cannot update itself safely. Unpack the new release over its folder by hand."
        );
    }
    const std::optional<StagedList> list =
        entry_exists(in(target, kStagedList)) ? read_staged_list(target, host) : std::nullopt;
    if (list && list->owner.pid != host.own.pid && host.is_running(list->owner)) {
        throw std::runtime_error("Another chaiNNer-C is preparing an update of this install.");
    }
}

std::vector<PlanEntry> plan_update(const InstallContext& context, const StagedUpdate& update) {
    return plan_swap({
        folder_entries(context.install),
        folder_entries(update.root),
        read_release_list(update.root),
        read_release_list(context.install),
        context.executable,
    });
}

StagedUpdate stage_zip(const InstallContext& context, const UpdateHost& host, const std::string& release,
                       const fs::path& zip, const std::function<bool()>& cancelled) {
    const fs::path& target = context.install;
    const fs::path unpacked = in(target, kUpdateNew);
    const fs::path list_file = in(target, kStagedList);
    try {
        // what a crashed staging left; the list says which process stages
        remove_entry(unpacked);
        write_durably(list_file, staged_list_text({host.own, {}}));
        fs::create_directory(cn::files::write_path(unpacked));
        unpack_zip(zip, unpacked, cancelled);
        const fs::path root = find_release_root(unpacked, context.executable);
        if (!entry_exists(in(root, kReleaseFiles))) {
            throw std::runtime_error("The release has no " + std::string(kReleaseFiles) + ": it cannot be installed.");
        }
        // the files of the entries the release owns (not the zip's portable marker); last: a whole
        // list means a whole staged release
        const std::vector<std::string> owned = parse_release_files(read_text_file(in(root, kReleaseFiles)));
        std::vector<StagedFile> files;
        std::vector<StagedFile> listed = list_files(root);
        // hashing every file takes a while too; a cancel during it still leaves nothing
        if (cancelled()) throw std::runtime_error(kUnpackCancelled);
        for (StagedFile& file : listed) {
            if (std::find(owned.begin(), owned.end(), file.path.substr(0, file.path.find('/'))) != owned.end()) {
                files.push_back(std::move(file));
            }
        }
        write_durably(list_file, staged_list_text({host.own, files}));
        host.probe_installer(target);
        StagedUpdate update{release, zip, unpacked, root};
        // what the install would refuse (an entry of the user's in the way), said now, in the app
        plan_update(context, update);
        return update;
    } catch (...) {
        remove_quietly(host, unpacked);
        remove_quietly(host, list_file);
        remove_quietly(host, zip);
        throw;
    }
}

std::string download_record_text(const DownloadRecord& record) {
    return "chaiNNer-C download\nowner\t" + std::to_string(record.owner.pid) + "\t" + record.owner.start + "\nzip\t"
        + path_utf8(record.zip) + "\nend\n";
}

DownloadRecord parse_download_record(std::string_view text) {
    std::vector<std::string> lines;
    size_t from = 0;
    while (from < text.size()) {
        const size_t end = text.find('\n', from);
        const std::string_view line = text.substr(from, end == std::string_view::npos ? std::string_view::npos : end - from);
        if (!line.empty()) lines.emplace_back(line);
        if (end == std::string_view::npos) break;
        from = end + 1u;
    }
    constexpr const char* kIncomplete = "The record of the update's download is not complete.";
    if (lines.size() != 4u || lines[0] != "chaiNNer-C download" || lines[3] != "end"
        || !lines[1].starts_with("owner\t") || !lines[2].starts_with("zip\t")) {
        throw std::runtime_error(kIncomplete);
    }
    const std::string owner = lines[1].substr(6);
    const size_t tab = owner.find('\t');
    const std::string pid = owner.substr(0, tab);
    if (tab == std::string::npos || pid.empty() || pid.size() > 19u
        || !std::all_of(pid.begin(), pid.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        throw std::runtime_error(kIncomplete);
    }
    return {{std::stoull(pid), owner.substr(tab + 1u)}, utf8_path(lines[2].substr(4))};
}

void remove_cut_download(const fs::path& install, const UpdateHost& host) {
    const fs::path file = in(install, kDownloadRecord);
    if (!entry_exists(file)) return;
    DownloadRecord record;
    try {
        record = parse_download_record(read_text_file(file));
    } catch (const std::exception& error) {
        host.warn(std::string("The record of a cut-off update download cannot be read: ") + error.what());
        remove_quietly(host, file);
        return;
    }
    if (!(record.owner == host.own) && host.is_running(record.owner)) return;
    // only a name stage_update gives: a record never removes another file
    const std::string name = path_utf8(record.zip.filename());
    if (name.find("-update-") != std::string::npos && name.size() > 4u && name.ends_with(".zip")) {
        fs::path partial = record.zip;
        partial += L".part";
        remove_quietly(host, partial);
        remove_quietly(host, record.zip);
    } else {
        host.warn("The record of a cut-off update download names " + path_utf8(record.zip) + ", which is left alone.");
    }
    remove_quietly(host, file);
}

StagedUpdate stage_update(const InstallContext& context, const UpdateHost& host, HttpSource& source,
                          const fs::path& downloads, const std::function<void(double)>& progress,
                          const std::atomic<bool>& cancel) {
    check_can_stage(context, host);
    const Release release = fetch_latest_release(source, 30'000);
    const ReleaseAsset& asset = find_release_asset(release, this_platform(), this_arch());
    const std::string sha256 = expected_sha256(asset);
    // a name of its own: a file of the asset's name the user keeps in Downloads is left alone
    std::string base = asset.name;
    if (base.size() >= 4u) {
        std::string tail = base.substr(base.size() - 4u);
        std::transform(tail.begin(), tail.end(), tail.begin(), [](char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); });
        if (tail == ".zip") base.resize(base.size() - 4u);
    }
    const fs::path zip = downloads / utf8_path(base + "-update-" + generate_uuid_v4() + ".zip");
    fs::path partial = zip;
    partial += L".part";
    const fs::path record = in(context.install, kDownloadRecord);
    write_text_file(record, download_record_text({host.own, zip}));
    try {
        try {
            source.download(asset.browser_download_url, partial, [&](double fraction) { progress(fraction * 90.0); }, cancel);
            if (file_sha256(partial) != sha256) {
                throw std::runtime_error(asset.name + " does not match GitHub's SHA-256: the download is damaged.");
            }
            fs::rename(cn::files::write_path(partial), cn::files::write_path(zip));
        } catch (...) {
            remove_quietly(host, partial);
            throw;
        }
        StagedUpdate update =
            stage_zip(context, host, release.name.empty() ? release.tag_name : release.name, zip,
                      [&cancel] { return cancel.load(); });
        remove_quietly(host, record);
        progress(100.0);
        return update;
    } catch (...) {
        remove_quietly(host, record);
        throw;
    }
}

void discard_update(const StagedUpdate& update) {
    remove_entry(update.unpacked);
    remove_entry(in(update.unpacked.parent_path(), kStagedList));
    remove_entry(update.zip);
}

void start_installer(const InstallContext& context, const UpdateHost& host, const StagedUpdate& update) {
    const fs::path& target = context.install;
    const std::string install_text = path_utf8(target);
    const std::string zip_text = path_utf8(update.zip);
    // the journal first: without it the other files mean nothing
    const std::vector<fs::path> written{in(target, kJournal), in(target, kInstalledList), in(target, kNotice),
                                        in(target, kInstallerRunner), in(target, kInstallerScript)};
    try {
        const std::string journal = journal_text({
            host.own,
            update.release,
            zip_text,
            path_utf8(context.result),
            context.executable,
            context.executable,
            path_utf8(update.root.lexically_relative(target)),
            plan_update(context, update),
        });
        std::vector<StagedFile> installed;
        for (const PlanEntry& entry : parse_journal(journal).entries) {
            if (!entry.old_release) continue;
            for (StagedFile& file : list_entry(target, entry.name)) installed.push_back(std::move(file));
        }
        write_durably(in(target, kInstalledList), staged_list_text({host.own, installed}));
        write_text_file(in(target, kInstallerScript), kWindowsInstaller);
        // (goto) ends the reading of this file, which the installer removes, first
        write_text_file(in(target, kInstallerRunner),
                        "@(goto) 2>nul & powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%~dp0"
                            + std::string(kInstallerScript) + "\"\r\n");
        write_text_file(in(target, kNotice), "An update of chaiNNer-C to " + update.release + " did not finish. "
                                                 + finish_steps(install_text, zip_text) + "\n");
        // last: a journal always has its installer and its staged list beside it; the install is as
        // the update found it: checked, for the installer
        write_durably(in(target, kJournal), journal + "checked\n");
        host.spawn_installer(in(target, kInstallerScript), host.own.pid);
    } catch (const std::exception& error) {
        for (const fs::path& file : written) remove_quietly(host, file);
        write_update_result(context.result, {false, update.release, error.what(), zip_text});
        throw;
    }
}

} // namespace cn::app::update
