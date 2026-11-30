#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The update's names, plan and records, byte for byte as src/main/updater.ts writes and reads
// them: the PowerShell installer (installer_scripts.hpp) reads what these write.
namespace cn::app::update {

// The install's folder a release is unpacked into before it is installed.
inline constexpr std::string_view kUpdateNew = ".update-new";
// The install's folder the replaced entries are moved to while an update is installed.
inline constexpr std::string_view kUpdateOld = ".update-old";
// kUpdateOld once the new release is whole: only removed, never put back.
inline constexpr std::string_view kUpdateDone = ".update-done";
// In kUpdateOld: the new release is whole, and what is in it is only removed.
inline constexpr std::string_view kReplacedMark = ".replaced";
// The plan of an update in progress, in the install; it goes once the install is whole.
inline constexpr std::string_view kJournal = "update-journal.txt";
// Every staged file with its size, and the process that staged them; beside the journal.
inline constexpr std::string_view kStagedList = "update-staged.txt";
// Every file of the installed release's entries, with its size and digest, written with the journal.
inline constexpr std::string_view kInstalledList = "update-installed.txt";
// One installer at a time: the file an installer holds while it runs.
inline constexpr std::string_view kLock = "update.lock";
// What a user whose app does not start reads, beside the journal.
inline constexpr std::string_view kNotice = "update-not-finished.txt";
// The top-level entries of the install a release owns, one per line, shipped in the release.
inline constexpr std::string_view kReleaseFiles = "release-files.txt";
// What a probe of the installer's needs writes, and removes.
inline constexpr std::string_view kProbe = "update-probe";
inline constexpr std::string_view kProbeScript = "update-probe.ps1";
// The installer, in the install beside the journal, and what a user runs to finish the update.
inline constexpr std::string_view kInstallerScript = "finish-update.ps1";
inline constexpr std::string_view kInstallerRunner = "finish-update.cmd";
// Where the installer writes its result, which the next start reports.
inline constexpr std::string_view kUpdateResult = "update-result.json";

// The install's entries the app keeps its data in (src/main/install-data-names.json) and the
// update's own files: a release may never name one.
std::span<const std::string_view> install_data_names();

// A plain top-level name of letters, digits and `._+-`, not starting with a dot: no other name gets
// near a rename, and the installer checks the journal by the same rule.
bool is_plain_name(std::string_view name);

// The names of a release-files.txt list: one per line, trimmed, blank lines dropped.
std::vector<std::string> parse_release_files(std::string_view text);

// A process, told apart from a later one that reuses its id by its start time.
struct ProcessMark {
    uint64_t pid = 0;
    std::string start;

    bool operator==(const ProcessMark&) const = default;
};

// One top-level entry of an update: whether the installed release has it, and the new one.
struct PlanEntry {
    std::string name;
    bool old_release = false;
    bool new_release = false;

    bool operator==(const PlanEntry&) const = default;
};

struct SwapPlan {
    std::vector<std::string> install_entries;
    std::vector<std::string> staged_entries;
    // The entries the new release owns: its release-files.txt.
    std::vector<std::string> new_files;
    // The entries the installed release owns: its release-files.txt.
    std::vector<std::string> old_files;
    std::string executable;
};

// The entries an update swaps, in order: the others first, then `resources`, the executable last.
// Throws, saying why, when a release names the install's data or a name that is not plain, misses
// an entry it lists, or adds an entry the install has but its release does not own (the user's).
// Names are compared as Windows does, without case.
std::vector<PlanEntry> plan_swap(const SwapPlan& plan);

// Where an entry stands, from what the install holds: start (the old release's, the new one staged),
// mid (the old one moved aside), end (the new release's), broken (none of them).
enum class EntryState { Start, Mid, End, Broken };

EntryState entry_state(const PlanEntry& entry, bool in_install, bool in_old, bool in_staged);
std::string_view entry_state_name(EntryState state);

// What the app writes into the journal before it starts the installer.
struct JournalStart {
    ProcessMark app;
    std::string release;
    std::string zip;
    std::string result;
    // The install's entry the installer starts afterwards.
    std::string launch;
    std::string executable;
    // The staged release's folder, relative to the install.
    std::string staged;
    std::vector<PlanEntry> entries;
};

// The journal as an installer or a start leaves it: the closed plan, then their lines.
struct Journal : JournalStart {
    std::optional<std::string> undo;
    std::optional<std::string> failed;
    std::vector<std::string> resumes;
    bool swapped = false;
    bool failed_since_resume = false;
};

// The journal: a header, one field per line (tab-separated), the entries, an end marker.
std::string journal_text(const JournalStart& start);
// Throws "The update's journal is not complete." when it has no header, no end marker, or a cut plan.
Journal parse_journal(std::string_view text);

// A staged file: its path below the staged release's folder (with `/`), size and SHA-256.
struct StagedFile {
    std::string path;
    uint64_t size = 0;
    std::string sha256;

    bool operator==(const StagedFile&) const = default;
};

struct StagedList {
    ProcessMark owner;
    std::vector<StagedFile> files;

    bool operator==(const StagedList&) const = default;
};

std::string staged_list_text(const StagedList& list);
// Throws "The list of the staged release's files is not complete." when it is not.
StagedList parse_staged_list(std::string_view text);

// The text a user reads in the notice and the app's messages: how to finish the update by hand.
std::string finish_steps(std::string_view install, std::string_view zip);

} // namespace cn::app::update
