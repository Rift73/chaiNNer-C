#pragma once

#include "core/json.hpp"
#include "core/settings.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace cn::app {

// The filter library's replies (backend/src/server_host.py, /vapoursynth/filters/*; recorded in
// backend/tests/data/filters_api) and the view state of its dialog, with no window.

enum class FilterErrorCode : uint8_t {
    DownloadFailed,
    HashMismatch,
    ExtractFailed,
    LoadFailed,
    Unsupported,
    AlreadyProvided,
    NameTaken,
    StaleLayout,
    BadLayout,
    Busy,
    InUse,
    BadRecord,
    Forbidden,  // the host refused a request that came from a web page (403)
    Cancelled,  // a cancelled stage or update (HTTP 200, status "cancelled")
    Unknown,    // a code this interface does not know; `code_text` holds it
    BadReply,   // the reply is not JSON or lacks a field; `key` names it
    Transport,  // the request did not complete
};

struct FilterError {
    FilterErrorCode code = FilterErrorCode::Unknown;
    std::string code_text;
    std::string message;
    JsonValue detail;
    std::string key;     // BadReply: the offending key, as a path ("packages[2].status")
    int http_status = 0;
};

std::string_view filter_error_code_name(FilterErrorCode code) noexcept;

enum class FilterStatus : uint8_t { Available, Installed, Update, Provided, Unsupported, Modified };

struct FilterCatalogEntry {
    std::string identifier;
    std::string name;
    std::string type;
    std::string category;      // empty when the catalog has none
    std::string description;
    std::string website;
    std::vector<std::string> device;
    FilterStatus status = FilterStatus::Available;
    std::string source;
    std::string reason;        // why it cannot run or is skipped ("api3", "no_plugin", ...); empty when none
    bool unchecked = false;    // a release the API table does not know
    std::string pypiname;
    std::string installed_version;
    std::string latest_version;
    std::vector<std::string> dependencies;
    std::string suggested_node;   // the node its functions would go to; empty when the backend names none
};

struct FilterCatalog {
    std::string fetched_at;
    std::string target;
    std::vector<FilterCatalogEntry> packages;
    std::vector<std::string> refused;   // the catalog's entries the backend left out, each with its reason
};

struct FilterParam {
    std::string name;
    std::string annotation;
    std::string default_value;
    std::string kind;
};

struct FilterFunction {
    std::string id;
    std::vector<FilterParam> signature;
    std::string returns;
    std::string doc;
    std::string suggested_node;
    std::string suggested_label;
};

struct FilterRequirement {
    std::string requirement;
    std::string name;
    std::string status;        // "satisfied" or "missing"
    std::string identifier;    // the catalog package, empty when none
};

struct FilterStagedPackage {
    std::string identifier;
    std::string name;
    std::string version;
    std::string source;
    std::vector<FilterFunction> functions;
    std::vector<std::string> left_out;
    std::vector<std::string> errors;
    std::vector<FilterRequirement> requirements;  // the reply's "requires"
};

struct FilterSkipped {
    std::string identifier;
    std::string reason;
};

// The reply of stage and of update.
struct FilterStage {
    std::string stage_id;
    std::vector<FilterStagedPackage> packages;
    std::vector<FilterSkipped> skipped;
};

struct FilterNode {
    std::string key;
    std::string name;
    bool builtin = false;
};

struct FilterMethodPlace {
    std::optional<std::string> family;
    std::optional<std::string> label;
    std::optional<bool> hide;
};

struct FilterInstalledFile {
    std::string path;
    std::string sha256;
};

struct FilterInstalledPackage {
    std::string identifier;
    std::string name;
    std::string type;
    std::string source;
    std::string version;
    std::string category;
    std::string description;
    std::string website;
    std::string namespace_name;
    bool requested = false;
    std::vector<std::string> dependencies;
    std::vector<std::string> required_by;
    std::vector<std::string> functions;
    std::vector<FilterInstalledFile> files;
};

struct FilterProblem {
    std::string code;
    std::string message;
    std::string package;       // empty for a problem of layout.toml itself
};

// Where a function the scan knows is now (the layout reply's `placements`): the shipped place or the layout's.
struct FilterPlacementEntry {
    std::string id;
    std::string node_key;        // empty for a family the layout has no key for
    std::string node_name;
    std::string label;
    bool hidden = false;
    bool from_layout = false;    // source "layout"; else "builtin"
    std::string package;         // the installed package that owns it; empty for the app's own
};

struct FilterLayout {
    int64_t revision = 0;
    std::vector<FilterNode> nodes;
    std::vector<std::string> reserved;   // every name a new node may not take
    std::vector<FilterPlacementEntry> placements;
    std::map<std::string, FilterMethodPlace> methods;
    std::vector<std::string> unplaced;
    std::vector<FilterInstalledPackage> installed;
    std::vector<FilterProblem> problems;
};

struct FilterCommitResult {
    int64_t revision = 0;
    std::vector<std::string> installed;
    std::vector<std::string> warnings;
};

struct FilterRemoveResult {
    int64_t revision = 0;
    std::vector<std::string> removed;
    std::vector<std::string> warnings;
};

struct FilterLayoutWritten {
    int64_t revision = 0;
    std::vector<std::string> warnings;
};

struct FilterCancelResult {
    std::string cancelled;     // "stage" or "update"; empty when nothing was running
};

enum class FilterJobKind : uint8_t {
    Catalog,
    Layout,
    Stage,
    Commit,
    Discard,
    Remove,
    Update,
    SetLayout,
    Cancel,
};

// A request: the method and path follow from the kind (filter_job_endpoint); `body` is its JSON.
struct FilterJob {
    FilterJobKind kind = FilterJobKind::Catalog;
    bool refresh_catalog = false;   // Catalog: fetch vsrepo's catalog again first
    std::string body;
};

struct FilterEndpoint {
    std::string_view method;
    std::string path;
};

FilterEndpoint filter_job_endpoint(const FilterJob& job);
// Commit, Remove and SetLayout restart the worker: /nodes, the layout and (Commit, Remove) the
// catalog are fetched again afterwards.
bool filter_job_restarts_worker(FilterJobKind kind) noexcept;
bool filter_job_reports_progress(FilterJobKind kind) noexcept;

using FilterReplyValue = std::variant<std::monostate, FilterCatalog, FilterLayout, FilterStage, FilterCommitResult,
                                      FilterRemoveResult, FilterLayoutWritten, FilterCancelResult>;

struct FilterJobReply {
    FilterJobKind kind = FilterJobKind::Catalog;
    bool ok = false;
    FilterReplyValue value;    // by kind; monostate for Discard
    FilterError error;
};

// The reply of a completed request: success by kind, or the error value (an error reply, a
// cancelled stage, or a reply that does not parse or lacks a field).
FilterJobReply parse_filter_job_reply(FilterJobKind kind, int status_code, std::string_view body);
FilterJobReply filter_transport_failure(FilterJobKind kind, std::string_view error, bool cancelled);

// Request bodies.
FilterJob make_filter_catalog_job(bool refresh);
FilterJob make_filter_layout_job();
FilterJob make_filter_stage_job(const std::vector<std::string>& identifiers, const std::vector<std::string>& files);
FilterJob make_filter_update_job(const std::vector<std::string>& identifiers);
FilterJob make_filter_discard_job(std::string_view stage_id);
FilterJob make_filter_remove_job(const std::vector<std::string>& identifiers, int64_t base_revision,
                                 bool remove_unused_dependencies);
FilterJob make_filter_cancel_job();

// The progress and outcome of the filter library's jobs, for the dialog (BackendManager).
struct FilterJobSnapshot {
    uint64_t revision = 0;
    bool in_progress = false;
    FilterJobKind kind = FilterJobKind::Catalog;
    double progress = 0.0;               // 0..1 from /setup-sse package-install-status
    std::string status_message;
    uint64_t seq = 0;                    // counts finished jobs
    std::shared_ptr<const FilterJobReply> last;
    uint64_t cancel_seq = 0;
    std::shared_ptr<const FilterJobReply> last_cancel;
    // The newest layout and catalog, from their own job or the refresh after a commit, removal or
    // layout change; the refresh's failures are in refresh_errors.
    std::shared_ptr<const FilterLayout> layout;
    std::shared_ptr<const FilterCatalog> catalog;
    std::vector<FilterError> refresh_errors;
};

// ---- Library view ----

enum class FilterSection : uint8_t { Installed, Update, Available, CannotRun };

FilterSection filter_section(const FilterCatalogEntry& entry) noexcept;

struct FilterCategoryCount {
    std::string category;
    size_t count = 0;
};

// Every term of `query` (split on spaces, case-insensitive) occurs in the name, category or
// description; an empty `category` takes every category.
std::vector<const FilterCatalogEntry*> search_filter_catalog(const FilterCatalog& catalog, std::string_view query,
                                                             std::string_view category = {});
// The categories, sorted case-insensitively, with their package counts (an entry without one counts under "").
std::vector<FilterCategoryCount> filter_categories(const FilterCatalog& catalog);

struct FilterLibrarySplit {
    std::vector<const FilterCatalogEntry*> installed;
    std::vector<const FilterCatalogEntry*> updates;
    std::vector<const FilterCatalogEntry*> available;   // usable ones by name, then the ones that cannot run
};

// Decision 11: entries that cannot run go after the usable ones and keep their reason.
FilterLibrarySplit split_filter_library(const std::vector<const FilterCatalogEntry*>& entries);

// ---- Library dialog (platform/filter_library_dialog.cpp draws this state) ----

// A visible string: its translation key and its English text.
struct FilterText {
    std::string_view key;
    std::string_view english;
};

// One key per error code (filterLibrary.errors.<code>); the backend's message is shown beside it as detail.
FilterText filter_error_text(FilterErrorCode code) noexcept;
// The text for an error reply: busy names its job (detail.job "run": a chain is running; "recovery": an
// unfinished install is being recovered), else filter_error_text of its code.
FilterText filter_error_text(const FilterError& error);
// Whether the band offers to send the refused request again: a busy reply because a chain runs.
bool filter_error_offers_retry(const FilterError& error);
// Why a package cannot run or was skipped (filterLibrary.reasons.<reason>); an unknown reason gets
// filterLibrary.reasons.other, whose text takes {{reason}}.
FilterText filter_reason_text(std::string_view reason) noexcept;

// The left column: All, Installed, Favourites, Recent, then the catalog's categories.
enum class FilterShelf : uint8_t { All, Installed, Favourites, Recent, Category };

struct FilterShelfRow {
    FilterShelf shelf = FilterShelf::All;
    std::string category;      // Category: its name ("" for the packages without one)
    size_t count = 0;
};

// Favourites and Recent hold identifiers; only those in the catalog count.
std::vector<FilterShelfRow> filter_shelf_rows(const FilterCatalog& catalog, const std::vector<std::string>& favourites,
                                              const std::vector<std::string>& recent);

// The middle column: the shelf's entries that match the search. Recent keeps its order (most recent
// first); every other shelf lists updates, installed, available, then the ones that cannot run, each by name.
std::vector<const FilterCatalogEntry*> filter_library_cards(const FilterCatalog& catalog, std::string_view query,
                                                            const FilterShelfRow& shelf,
                                                            const std::vector<std::string>& favourites,
                                                            const std::vector<std::string>& recent);

// The node search's "Available to install" group: catalog entries that can be installed (decision 11: not
// installed, not the ones that cannot run) matching a non-empty query, by name, at most `limit`.
std::vector<const FilterCatalogEntry*> filter_install_hits(const FilterCatalog& catalog, std::string_view query,
                                                           size_t limit);

// After the search or the shelf changed: the selected card stays when it is still listed, else the
// first card is selected (empty when there is none).
std::string filter_selection_after(const std::vector<const FilterCatalogEntry*>& cards, std::string_view selected);

enum class FilterCardAction : uint8_t { Install, Installed, Update, CannotRun };

struct FilterCard {
    FilterCardAction action = FilterCardAction::Install;
    FilterText state;          // the button's or the mark's text
    FilterText reason;         // CannotRun: why; else empty
    bool greyed = false;
    // Update: the description line reads "x installed, y available" (filterLibrary.card.versions).
    bool shows_versions = false;
};

FilterCard filter_card(const FilterCatalogEntry& entry) noexcept;

struct FilterDetails {
    std::string name;
    std::string version;       // installed, latest, or "installed → latest" for an update
    std::string category;
    std::vector<std::string> needs;   // dependencies by name (the identifier when the catalog lacks it)
    std::vector<std::string> nodes;   // where its functions are placed (installed packages; layout order)
    std::string suggested_node;       // not installed: the catalog's suggestion; empty when none
    std::string website;
    bool favourite = false;
    FilterCard card;
};

// `layout` may be null (not loaded yet): then nodes is empty.
FilterDetails filter_details(const FilterCatalogEntry& entry, const FilterCatalog& catalog, const FilterLayout* layout,
                             const std::vector<std::string>& favourites);

// Per-user lists kept in settings.storage (as the recent files are): identifiers.
inline constexpr std::string_view kFilterFavouritesStorageKey = "filterLibrary.favourites";
inline constexpr std::string_view kFilterRecentStorageKey = "filterLibrary.recent";
inline constexpr size_t kFilterRecentLimit = 10;

std::vector<std::string> filter_ids_from_json(const JsonValue* value);
JsonValue filter_ids_to_json(const std::vector<std::string>& ids);
// Adds or removes `identifier`; a new favourite goes last.
void toggle_filter_favourite(std::vector<std::string>& favourites, std::string_view identifier);
// An install or a view: `identifier` goes first, once, and the list keeps the last kFilterRecentLimit.
void push_filter_recent(std::vector<std::string>& recent, std::string_view identifier);

// Add file: the file types the stage takes, in one place (the picker's filter and a drop's check).
struct FilterFileType {
    FilterText label;
    std::vector<std::wstring> extensions;   // without the dot, as OpenDialogFilter takes them
};
const std::vector<FilterFileType>& filter_add_file_types();
// A plugin, a script or an archive by its extension; a folder (`is_folder`) is one package too.
bool filter_file_accepted(std::wstring_view path, bool is_folder = false);

// Remove (an installed package's details): offered for what the library installed; refused while another
// installed package requires it (the backend's in_use answer), with the unused dependencies that may go too.
struct FilterRemoveOffer {
    bool offered = false;
    std::vector<std::string> required_by;    // installed packages that need it, by name: Remove is refused
    std::vector<std::string> unused_dependencies;   // by name: installed only for it, required by nothing else
};

FilterRemoveOffer filter_remove_offer(const FilterCatalogEntry& entry, const FilterLayout* layout);
// The confirmation's text: Remove asks once, naming what goes.
std::string filter_remove_confirmation_names(const FilterCatalogEntry& entry, const FilterRemoveOffer& offer,
                                             bool remove_unused_dependencies);

// What the dialog loads next: nothing until the backend is ready, then the catalog, then the layout. A failed
// catalog waits for Retry (catalog_failed) instead of trying again by itself.
enum class FilterLoadStep : uint8_t { None, WaitForBackend, Catalog, Layout };

FilterLoadStep filter_next_load_step(bool backend_ready, bool job_running, bool has_catalog, bool has_layout,
                                     bool catalog_failed) noexcept;

// The dialog's drawn controls (DependencyDialog's accent and red buttons, SettingsDialog's grey button and
// select field): their colours by theme and state.
enum class FilterControlKind : uint8_t { Primary, Secondary, Danger, Field, Toggle };

struct FilterControlState {
    bool hover = false;
    bool pressed = false;
    bool disabled = false;
    bool focused = false;
    bool checked = false;     // Toggle: the chosen view or a ticked box
};

struct FilterControlPaint {
    RgbaColor surface;        // what the control sits on
    RgbaColor fill;
    RgbaColor ink;
    RgbaColor border;         // Field and Toggle; equal to fill elsewhere
    bool focus_ring = false;
};

FilterControlPaint filter_control_paint(const ThemePalette& theme, FilterControlKind kind,
                                        const FilterControlState& state) noexcept;

// ---- Placement after a stage ----

struct FilterPlacementRow {
    std::string function_id;
    std::string package;
    std::string node;          // an existing node's name, or the new node's name when new_node
    bool new_node = false;
    std::string label;
    bool hide = false;
    bool already_placed = false;  // the layout places it already (an update): the commit keeps that place
};

struct FilterPlacement {
    std::string stage_id;
    int64_t base_revision = 0;
    std::vector<FilterPlacementRow> rows;
};

enum class FilterNameProblem : uint8_t { None, NeedsName, Reserved, Taken };

struct FilterPlacementProblem {
    size_t row = 0;
    FilterNameProblem problem = FilterNameProblem::None;
};

// The node names a method may go into: the layout's nodes and Any Function.
std::vector<std::string> filter_placement_targets(const FilterLayout& layout);
// Layout.py's slug: lower case, every run of other characters than a-z and 0-9 one "_", trimmed.
std::string filter_node_slug(std::string_view name);
// Whether `name` can be a new user node beside the layout's nodes (`except_key`: a node being renamed).
FilterNameProblem check_filter_node_name(std::string_view name, const FilterLayout& layout,
                                         std::string_view except_key = {});
FilterText filter_name_problem_text(FilterNameProblem problem) noexcept;

// One row per staged function: the suggested node when it exists, else a new node of that name.
FilterPlacement make_filter_placement(const FilterStage& stage, const FilterLayout& layout);
std::vector<FilterPlacementProblem> validate_filter_placement(const FilterPlacement& placement,
                                                              const FilterLayout& layout);
// The commit's request; refuses (nullopt) a placement validate_filter_placement finds problems in.
std::optional<FilterJob> make_filter_commit_job(const FilterPlacement& placement, const FilterLayout& layout);

// The placement step's header (the staged packages' names and their function count) and, above the
// rows, the packages that were skipped or need attention, each with its reason.
struct FilterStageNotice {
    std::string package;       // the package's name; a skipped one's identifier
    FilterText text;
    std::string detail;        // the requirement, the backend's error text, or the functions left out
};

struct FilterStageSummary {
    std::vector<std::string> packages;
    size_t functions = 0;
    std::vector<FilterStageNotice> notices;
};

FilterStageSummary filter_stage_summary(const FilterStage& stage);

// A row's dropdown lists filter_placement_targets(layout), then "New node…" at index targets.size().
size_t filter_placement_choice(const FilterPlacementRow& row, const std::vector<std::string>& targets);
// Choosing "New node…" starts an empty name (the name field then shows NeedsName); an index past the
// list changes nothing.
void choose_filter_placement(FilterPlacementRow& row, const std::vector<std::string>& targets, size_t choice);

// ---- Manage view ----

// The user's edits of a layout, sent as the layout POST. The view saves each action at once, as the
// settings dialog does: one edit per action, built from the layout the backend last replied.
class FilterLayoutEdit {
public:
    explicit FilterLayoutEdit(const FilterLayout& layout);

    const std::vector<FilterNode>& nodes() const noexcept { return nodes_; }
    const std::map<std::string, FilterMethodPlace>& methods() const noexcept { return methods_; }

    // Each returns false and changes nothing for an empty method id, a node that does not exist, or a
    // built-in node renamed or deleted; a method need not be in the layout yet (it has a default place).
    bool move(const std::string& method_id, const std::string& node_name);
    bool rename_entry(const std::string& method_id, std::string label);
    bool hide(const std::string& method_id, bool hidden);
    // The node keeps its key and takes the name; the backend moves its methods along.
    FilterNameProblem rename_node(const std::string& key, const std::string& name);
    // A new user node (sent without a key; the backend gives it one); methods can then move into it.
    FilterNameProblem add_node(const std::string& name);
    // The node's methods leave it: back to where the app ships them (their family is cleared; the backend
    // refuses a method that names a node that is gone), or, with `installed_to_any_function`, the methods
    // of installed packages go to Any Function (`owners`: method id -> package, from the placements).
    bool delete_node(const std::string& key, bool installed_to_any_function = false,
                     const std::map<std::string, std::string>& owners = {});

    bool changed() const noexcept { return !changed_.empty() || nodes_changed_; }
    FilterJob make_job() const;

private:
    FilterMethodPlace& edit(const std::string& method_id);
    bool node_exists(std::string_view name) const;

    int64_t base_revision_ = 0;
    std::vector<std::string> reserved_;
    std::vector<FilterNode> nodes_;
    std::map<std::string, FilterMethodPlace> methods_;
    std::vector<std::string> changed_;
    bool nodes_changed_ = false;
};

// The Manage view's left list: every node of the layout (built-in, then the user's), Any Function, with
// the number of entries the placements put in each.
struct FilterManageNode {
    std::string key;
    std::string name;
    bool user = false;         // the user's own node: it can be renamed and deleted
    size_t entries = 0;
};

std::vector<FilterManageNode> filter_manage_nodes(const FilterLayout& layout);

struct FilterManageEntry {
    std::string id;
    std::string label;         // the name in the node's Method list
    std::string node_name;
    std::string package_id;    // the installed package it comes from; empty for the app's own functions
    std::string package_name;
    bool hidden = false;
};

// The selected node's entries by name; with a query (case-insensitive, every term in the name or the
// function id) the matching entries of every node, by node then name.
std::vector<FilterManageEntry> filter_manage_entries(const FilterLayout& layout, std::string_view node_name,
                                                     std::string_view query);

// Remove filter on an entry: the package's other entries that go with it, by name.
std::vector<std::string> filter_package_other_entries(const FilterLayout& layout, std::string_view package_id,
                                                      std::string_view entry_id);

// Which of the open chain's functions (`used`: the method ids its VapourSynth nodes choose) an action
// changes: a move, a hide or a removal of `ids`. The view says so before it saves.
std::vector<std::string> filter_functions_in_chain(const std::vector<std::string>& ids,
                                                   const std::vector<std::string>& used);
// The function ids of a node's entries (Delete node) and of a package (Remove filter).
std::vector<std::string> filter_node_functions(const FilterLayout& layout, std::string_view node_name);
std::vector<std::string> filter_package_functions(const FilterLayout& layout, std::string_view package_id);

// The actions an entry offers (enabled while no job runs): Remove filter only for an installed package's entry.
struct FilterEntryActions {
    bool move = false;
    bool rename = false;
    bool hide = false;
    FilterText hide_text;      // Hide, or Show for a hidden entry
    bool remove = false;
};

FilterEntryActions filter_entry_actions(const FilterManageEntry& entry, bool job_running) noexcept;

enum class FilterManageAction : uint8_t { Move, Hide, RemoveFilter, DeleteNode };

// What the view asks before it saves an action: nothing for a move or a hide that the open chain does not
// use; a question for Remove filter and Delete node, naming what goes with it; for a node with entries a
// second choice (installed filters to Any Function); and the open chain's functions the action changes.
struct FilterManageConfirm {
    bool needed = false;
    FilterText question;       // takes {{name}} (the entry, package or node) and {{others}}
    std::string name;
    std::vector<std::string> others;       // Remove filter: the package's other entries; Delete node: its entries
    bool offers_any_function = false;      // Delete node with installed filters' entries
    std::vector<std::string> in_chain;     // the open chain's functions it changes
};

// `target`: the entry's function id (Move, Hide, Remove filter) or the node's name (Delete node).
FilterManageConfirm filter_manage_confirm(const FilterLayout& layout, FilterManageAction action, std::string_view target,
                                          const std::vector<std::string>& used);

} // namespace cn::app
