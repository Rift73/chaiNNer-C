#include "update/install_records.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <set>
#include <stdexcept>

namespace cn::app::update {
namespace {

// src/main/install-data-names.json, in its order; the update parity test compares the two.
constexpr std::array<std::string_view, 48> kInstallDataNames = {
    "portable", "python", "ffmpeg", "ffmpeg.staged", "settings.json", "settings", "settings_old",
    "backend-storage", "logs", "ui-cache", "cache", "update-result.json", "Cache", "Code Cache", "GPUCache",
    "DawnGraphiteCache", "DawnWebGPUCache", "Local State", "Local Storage", "Session Storage",
    "Shared Dictionary", "SharedStorage", "Network", "Preferences", "blob_storage", "Crashpad", "Dictionaries",
    "Trust Tokens", "WebStorage", "shared_proto_db", "VideoDecodeStats", "update-journal.txt",
    "update-journal.txt.tmp", "update-staged.txt", "update-staged.txt.tmp", "update-installed.txt",
    "update-installed.txt.tmp", "update-not-finished.txt", "update.lock", "update-probe", "update-probe.ps1",
    "update-probe.sh", "finish-update.ps1", "finish-update.cmd", "finish-update.sh", ".update-new",
    ".update-old", ".update-done",
};

constexpr std::string_view kJournalHeader = "chaiNNer-C update journal 2";
constexpr std::string_view kStagedHeader = "chaiNNer-C staged release";
constexpr const char* kIncompleteJournal = "The update's journal is not complete.";
constexpr const char* kIncompleteList = "The list of the staged release's files is not complete.";

bool is_control(char c) {
    return static_cast<unsigned char>(c) < 0x20u || c == '\x7f';
}

bool has_control(std::string_view value) {
    return std::any_of(value.begin(), value.end(), is_control);
}

const std::string& check_plain_name(const std::string& name, std::string_view what) {
    if (!is_plain_name(name)) {
        throw std::runtime_error(
            "The update names " + std::string(what) + " \"" + name + "\", which is not a plain file name."
        );
    }
    return name;
}

std::string fold(std::string_view name) {
    std::string folded(name);
    for (char& c : folded) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return folded;
}

std::set<std::string> folded_set(const std::vector<std::string>& names) {
    std::set<std::string> set;
    for (const std::string& name : names) set.insert(fold(name));
    return set;
}

bool contains(const std::vector<std::string>& names, std::string_view name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

// text.split(/\r?\n/)
std::vector<std::string_view> split_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    size_t start = 0;
    while (true) {
        const size_t newline = text.find('\n', start);
        std::string_view line = text.substr(start, newline == std::string_view::npos ? text.npos : newline - start);
        if (newline != std::string_view::npos && line.ends_with('\r')) line.remove_suffix(1);
        lines.push_back(line);
        if (newline == std::string_view::npos) return lines;
        start = newline + 1u;
    }
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> fields;
    size_t start = 0;
    while (true) {
        const size_t tab = line.find('\t', start);
        fields.push_back(line.substr(start, tab == std::string_view::npos ? line.npos : tab - start));
        if (tab == std::string_view::npos) return fields;
        start = tab + 1u;
    }
}

bool all_digits(std::string_view text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// Number(text) for the counts and ids of the records; text that is no number reads as 0.
uint64_t to_number(std::string_view text) {
    uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size() ? value : 0u;
}

} // namespace

std::span<const std::string_view> install_data_names() {
    return kInstallDataNames;
}

bool is_plain_name(std::string_view name) {
    const auto alnum = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    if (name.empty() || !alnum(name.front())) return false;
    return std::all_of(name.begin() + 1, name.end(), [&](char c) {
        return alnum(c) || c == '_' || c == '.' || c == '+' || c == '-';
    });
}

std::vector<std::string> parse_release_files(std::string_view text) {
    std::vector<std::string> names;
    for (std::string_view line : split_lines(text)) {
        // String.prototype.trim: the ASCII whitespace a list can hold
        const size_t first = line.find_first_not_of(" \t\v\f\r\n");
        if (first == std::string_view::npos) continue;
        const size_t last = line.find_last_not_of(" \t\v\f\r\n");
        names.emplace_back(line.substr(first, last - first + 1u));
    }
    return names;
}

std::vector<PlanEntry> plan_swap(const SwapPlan& plan) {
    std::set<std::string> data;
    for (std::string_view name : kInstallDataNames) data.insert(fold(name));
    for (const auto* list : {&plan.new_files, &plan.old_files}) {
        for (const std::string& name : *list) {
            if (data.contains(fold(name)) || !is_plain_name(name)) {
                throw std::runtime_error(
                    "The release claims the entry \"" + name + "\", which an update may not replace."
                );
            }
        }
    }
    check_plain_name(plan.executable, "the executable");
    const std::set<std::string> installed = folded_set(plan.install_entries);
    const std::set<std::string> staged = folded_set(plan.staged_entries);
    const std::set<std::string> owned_before = folded_set(plan.old_files);
    for (const std::string& required : {plan.executable, std::string("resources"), std::string(kReleaseFiles)}) {
        if (!contains(plan.new_files, required)) {
            throw std::runtime_error("The new release does not list " + required + " among its files.");
        }
    }
    for (const std::string& name : plan.new_files) {
        if (!staged.contains(fold(name))) {
            throw std::runtime_error("The staged release has no " + name + ", which it lists: it is not whole.");
        }
        if (installed.contains(fold(name)) && !owned_before.contains(fold(name))) {
            throw std::runtime_error(
                "The new release adds \"" + name
                + "\", but this install already has an entry of that name that is not part of chaiNNer-C (yours, "
                  "or left by an install by hand), so the update is not installed. Move \""
                + name
                + "\" out of the install folder and run Update now again, or unpack the new release into a new "
                  "folder by hand."
            );
        }
    }
    std::vector<std::string> order;
    for (const auto* list : {&plan.new_files, &plan.old_files}) {
        for (const std::string& name : *list) {
            if (name != "resources" && name != plan.executable && !contains(order, name)) order.push_back(name);
        }
    }
    std::sort(order.begin(), order.end());
    order.push_back("resources");
    order.push_back(plan.executable);
    std::vector<PlanEntry> entries;
    for (const std::string& name : order) {
        PlanEntry entry{name, contains(plan.old_files, name) && installed.contains(fold(name)),
                        contains(plan.new_files, name)};
        if (entry.old_release || entry.new_release) entries.push_back(std::move(entry));
    }
    return entries;
}

EntryState entry_state(const PlanEntry& entry, bool in_install, bool in_old, bool in_staged) {
    const auto at = [&](bool install, bool old, bool staged) {
        return in_install == install && in_old == old && in_staged == staged;
    };
    if (entry.old_release && entry.new_release) {
        if (at(true, false, true)) return EntryState::Start;
        if (at(false, true, true)) return EntryState::Mid;
        if (at(true, true, false)) return EntryState::End;
    } else if (entry.old_release) {
        if (in_install && !in_old) return EntryState::Start;
        if (!in_install && in_old) return EntryState::End;
    } else {
        if (!in_install && in_staged) return EntryState::Start;
        if (in_install && !in_staged) return EntryState::End;
    }
    return EntryState::Broken;
}

std::string_view entry_state_name(EntryState state) {
    switch (state) {
    case EntryState::Start: return "start";
    case EntryState::Mid: return "mid";
    case EntryState::End: return "end";
    case EntryState::Broken: return "broken";
    }
    return "broken";
}

std::string journal_text(const JournalStart& start) {
    const auto field = [](const std::string& value) -> const std::string& {
        if (has_control(value)) {
            throw std::runtime_error("An update cannot record \"" + value + "\": it holds a control character.");
        }
        return value;
    };
    std::vector<std::string_view> staging;
    {
        size_t from = 0;
        while (true) {
            const size_t sep = start.staged.find_first_of("\\/", from);
            staging.push_back(std::string_view(start.staged).substr(from, sep == std::string::npos ? std::string::npos : sep - from));
            if (sep == std::string::npos) break;
            from = sep + 1u;
        }
    }
    if (staging[0] != kUpdateNew || staging.size() > 2u || (staging.size() == 2u && !is_plain_name(staging[1]))) {
        throw std::runtime_error(
            "The release is staged in \"" + start.staged + "\", not in " + std::string(kUpdateNew) + "."
        );
    }
    std::string release = start.release;
    std::replace_if(release.begin(), release.end(), is_control, ' ');
    std::string text(kJournalHeader);
    text += "\napp\t" + std::to_string(start.app.pid) + "\t" + field(start.app.start);
    text += "\nrelease\t" + release;
    text += "\nzip\t" + field(start.zip);
    text += "\nresult\t" + field(start.result);
    text += "\nlaunch\t" + check_plain_name(start.launch, "the program to start");
    text += "\nexecutable\t" + check_plain_name(start.executable, "the executable");
    text += "\nstaged\t" + start.staged;
    for (const PlanEntry& entry : start.entries) {
        text += "\nentry\t" + check_plain_name(entry.name, "the entry") + "\t" + (entry.old_release ? "1" : "0")
            + "\t" + (entry.new_release ? "1" : "0");
    }
    text += "\nend\t" + std::to_string(start.entries.size()) + "\n";
    return text;
}

Journal parse_journal(std::string_view text) {
    const std::vector<std::string_view> lines = split_lines(text);
    if (lines[0] != kJournalHeader) throw std::runtime_error(kIncompleteJournal);
    std::vector<std::pair<std::string, std::vector<std::string>>> values;
    Journal journal;
    bool ended = false;
    for (size_t i = 1; i < lines.size(); ++i) {
        const std::vector<std::string_view> parts = split_tabs(lines[i]);
        const std::string_view key = parts[0];
        const std::vector<std::string_view> fields(parts.begin() + 1, parts.end());
        if (ended) {
            // a line with no field leaves its value unset, as the journal's reader in updater.ts does
            const std::optional<std::string> said =
                fields.empty() ? std::nullopt : std::optional<std::string>(std::string(fields[0]));
            if (key == "undo") journal.undo = said;
            if (key == "failed") {
                journal.failed = said;
                journal.failed_since_resume = true;
            }
            if (key == "resume") {
                journal.resumes.push_back(said.value_or(std::string{}));
                journal.failed_since_resume = false;
            }
            if (key == "swapped") journal.swapped = true;
        } else if (key == "entry") {
            if (fields.size() != 3u || !is_plain_name(fields[0]) || (fields[1] != "0" && fields[1] != "1")
                || (fields[2] != "0" && fields[2] != "1") || (fields[1] == "0" && fields[2] == "0")) {
                throw std::runtime_error(kIncompleteJournal);
            }
            journal.entries.push_back({std::string(fields[0]), fields[1] == "1", fields[2] == "1"});
        } else if (key == "end") {
            if (fields.empty() || fields[0] != std::to_string(journal.entries.size())) {
                throw std::runtime_error(kIncompleteJournal);
            }
            ended = true;
        } else if (!fields.empty()) {
            std::vector<std::string> copied(fields.begin(), fields.end());
            const auto found = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.first == key; });
            if (found != values.end()) {
                found->second = std::move(copied);
            } else {
                values.emplace_back(std::string(key), std::move(copied));
            }
        }
    }
    const auto value_of = [&](std::string_view key, size_t index) -> std::string {
        const auto found = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.first == key; });
        return found != values.end() && found->second.size() > index ? found->second[index] : std::string{};
    };
    if (!ended || value_of("staged", 0).empty() || value_of("executable", 0).empty()) {
        throw std::runtime_error(kIncompleteJournal);
    }
    journal.app = {to_number(value_of("app", 0)), value_of("app", 1)};
    journal.release = value_of("release", 0);
    journal.zip = value_of("zip", 0);
    journal.result = value_of("result", 0);
    journal.launch = value_of("launch", 0);
    journal.executable = value_of("executable", 0);
    journal.staged = value_of("staged", 0);
    return journal;
}

std::string staged_list_text(const StagedList& list) {
    for (const StagedFile& file : list.files) {
        bool odd = has_control(file.path) || file.path.find_first_of("\\:") != std::string::npos;
        size_t from = 0;
        while (!odd) {
            const size_t slash = file.path.find('/', from);
            const std::string_view part = std::string_view(file.path).substr(from, slash == std::string::npos ? std::string::npos : slash - from);
            odd = part.empty() || part == "." || part == "..";
            if (slash == std::string::npos) break;
            from = slash + 1u;
        }
        if (odd) {
            throw std::runtime_error("The release holds the file \"" + file.path + "\", which an update cannot record.");
        }
    }
    std::string text(kStagedHeader);
    text += "\nowner\t" + std::to_string(list.owner.pid) + "\t" + list.owner.start;
    for (const StagedFile& file : list.files) {
        text += "\nfile\t" + file.path + "\t" + std::to_string(file.size) + "\t" + file.sha256;
    }
    text += "\nend\t" + std::to_string(list.files.size()) + "\n";
    return text;
}

StagedList parse_staged_list(std::string_view text) {
    std::vector<std::string_view> lines;
    for (std::string_view line : split_lines(text)) {
        if (!line.empty()) lines.push_back(line);
    }
    if (lines.size() < 3u) throw std::runtime_error(kIncompleteList);
    const std::vector<std::string_view> owner = split_tabs(lines[1]);
    StagedList list;
    for (size_t i = 2; i + 1u < lines.size(); ++i) {
        const std::vector<std::string_view> fields = split_tabs(lines[i]);
        const auto is_hex64 = [](std::string_view hex) {
            return hex.size() == 64u && std::all_of(hex.begin(), hex.end(), [](char c) {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
        };
        if (fields.size() < 4u || fields[0] != "file" || !all_digits(fields[2]) || !is_hex64(fields[3])) {
            throw std::runtime_error(kIncompleteList);
        }
        list.files.push_back({std::string(fields[1]), to_number(fields[2]), std::string(fields[3])});
    }
    if (lines[0] != kStagedHeader || owner[0] != "owner"
        || lines.back() != "end\t" + std::to_string(list.files.size())) {
        throw std::runtime_error(kIncompleteList);
    }
    list.owner = {to_number(owner.size() > 1u ? owner[1] : std::string_view{}),
                  std::string(owner.size() > 2u ? owner[2] : std::string_view{})};
    return list;
}

std::string finish_steps(std::string_view install, std::string_view zip) {
    return "To finish it: close every program that uses " + std::string(install)
        + ", then start chaiNNer-C again. If it does not start, unpack "
        + (zip.empty() ? std::string("the new release") : std::string(zip))
        + " over that folder, completely, and start chaiNNer-C: it clears up the rest.";
}

} // namespace cn::app::update
