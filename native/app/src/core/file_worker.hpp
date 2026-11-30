#pragma once

#include "core/i18n.hpp"
#include "core/json.hpp"
#include "core/offline_catalog.hpp"
#include "core/save_file.hpp"
#include "core/settings.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cn::app {

// Strictly isolated opt-in settings.json path for the portable native app:
//   - When explicit_storage_dir is provided (--storage-dir): <explicit_storage_dir>/settings.json ONLY
//   - Otherwise: <exe_dir>/settings.json ONLY
// Zero discovery or access to %APPDATA%, %LOCALAPPDATA%, %USERPROFILE%, HOME, or donor user profiles.
std::filesystem::path isolated_settings_path(
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir
);

struct IsolatedSettingsLoadResult {
    bool ok = false;      // true when absent (defaults to {}) or valid settings.json loaded
    bool missing = false; // true when opt-in settings.json does not exist
    bool migrated = false;
    bool favorite_nodes_present = false;
    bool restored_legacy_favorites = false;
    std::filesystem::path path;
    ChainnerSettings settings;
    JsonValue package_settings = JsonValue::make_object();
    std::string error;    // non-empty when settings.json exists but is unreadable or invalid
    bool content_invalid = false; // the file was read, but its content is not settings (or is too large)
    // Set by load_isolated_settings_setting_aside_damaged when it moved an invalid file aside.
    std::filesystem::path set_aside_path;
    std::string set_aside_reason;
};

// Reads and validates an opt-in isolated ChainnerSettings settings.json (honoring stock UTF-8 BOM,
// ChainnerSettings object shape, stock migrations, and optional "packageSettings" defaulting to "{}").
// If `favoriteNodes` is absent (or settings.json does not exist), reads any earlier isolated
// editor-favorites.json sidecar read-only. Never creates, renames, or modifies files on disk.
IsolatedSettingsLoadResult load_isolated_settings_file(const std::filesystem::path& path);

// The editor's load, as stock readSettings (src/main/setting-storage.ts): a settings.json whose
// content is invalid is moved aside to `settings.json.invalid-<UTC time>` (stock's name) under the
// settings writer lock, and the defaults load (ok, missing; set_aside_* tell what happened). When
// the move fails, the result stays the failed load with the move's error added; saves are then
// refused until the file loads.
IsolatedSettingsLoadResult load_isolated_settings_setting_aside_damaged(const std::filesystem::path& path);

enum class SettingsSaveScope : uint8_t {
    All,
    WindowSize,
    OtherSettings,
};

struct FileWorkResult {
    static FileWorkResult from_isolated_settings(IsolatedSettingsLoadResult loaded, uint64_t request_id = 0);

    enum class Kind : uint8_t {
        Open,
        Save,
        LoadOfflineCatalog,
        LoadIsolatedSettings,
        SaveIsolatedSettings,
        ManageCacheDir,
        LoadLocale,
        SaveViewportPng,
        EncodeViewportClipboard,
        PasteClipboardImage,
        ProbePath,
    };

    Kind kind = Kind::Open;
    uint64_t request_id = 0;
    bool ok = false;
    std::string error;
    std::filesystem::path path;
    std::filesystem::path resolved_path; // symlink/alias-resolved path for Save

    // Open metadata & payload
    uint64_t origin_doc_id = 0;
    uint64_t origin_state_token = 0;
    bool is_startup_open = false;
    ChnDocument document;

    // Save metadata
    uint64_t doc_id = 0;
    uint64_t state_token = 0;
    bool update_path = false;
    std::shared_ptr<const CanonicalChainSnapshot> saved_canonical_snapshot;

    // Offline catalog payload (embedded runSemantics lives inside offline_catalog.run_semantics())
    bool catalog_missing = false;
    bool complete_editor_catalog = false;
    SchemaCatalog offline_catalog;
    RunSemanticsStatus run_semantics_status = RunSemanticsStatus::Missing;
    std::string run_semantics_error;

    // Isolated settings load/save payload
    bool settings_missing = false;
    bool settings_migrated = false;
    bool settings_favorite_nodes_present = false;
    bool settings_restored_legacy_favorites = false;
    bool settings_wrote_bytes = false;
    bool settings_refused_damaged = false; // save refused: the file on disk holds content that is not settings
    std::filesystem::path settings_set_aside_path; // load moved an invalid settings.json here
    std::string settings_set_aside_reason;
    ChainnerSettings settings;
    JsonValue package_settings = JsonValue::make_object();

    // Isolated package cache directory maintenance payload
    bool cache_clear_contents = false;
    std::string cache_package_id;
    std::string cache_setting_key;

    // Lazy stock locale JSON payload
    std::string locale_language;
    bool locale_missing = false;
    std::shared_ptr<const LocaleBundle> locale_bundle;
    std::shared_ptr<const LocaleBundle> locale_english_bundle;

    // Async viewport PNG export / clipboard encode payload
    uint32_t export_width = 0;
    uint32_t export_height = 0;
    std::vector<uint8_t> encoded_png_bytes;
    std::vector<uint8_t> encoded_dib_bytes;
};

// Single owned background worker for all .chn disk I/O, JSON decoding/encoding, MD5 hashing,
// real-path symlink resolution, atomic writes, one-shot immutable offline catalog loading
// (including embedded runSemantics), and one-shot isolated settings.json loading.
// Preserves strict serial FIFO commit order across all paths and real-path aliases so an older
// request can never write or update identity after a newer request.
class FileWorker {
public:
    using NotifyCallback = std::function<void()>;

    FileWorker();
    ~FileWorker();
    FileWorker(const FileWorker&) = delete;
    FileWorker& operator=(const FileWorker&) = delete;

    void set_notify_callback(NotifyCallback cb);

    // Queues a one-shot asynchronous read/parse of the immutable offline node-catalog manifest
    // (including any embedded runSemantics object).
    uint64_t enqueue_load_offline_catalog(std::filesystem::path path);

    // Queues a one-shot asynchronous read/validation of the isolated opt-in settings.json.
    uint64_t enqueue_load_isolated_settings(std::filesystem::path path);

    // Queues an asynchronous atomic write of isolated settings.json in strict serial FIFO order.
    // Preserved across shutdown() so pending settings changes are flushed durably before exit.
    // A settings.json on disk whose content is not settings is never replaced: the save is refused
    // (settings_refused_damaged). Loading moves such a file aside first, so this happens only
    // when that move failed. A file that cannot be read right now does not refuse a save.
    uint64_t enqueue_save_isolated_settings(
        std::filesystem::path path,
        ChainnerSettings settings,
        SettingsSaveScope scope = SettingsSaveScope::All
    );

    // Queues an off-UI isolated package cache directory ensure (clear_contents == false)
    // or safe non-following content clear (clear_contents == true) strictly constrained to
    // `<isolated_root_dir>/cache/<cache_directory_key>`.
    uint64_t enqueue_manage_cache_dir(
        std::filesystem::path isolated_root_dir,
        std::string cache_directory_key,
        bool clear_contents,
        std::string package_id,
        std::string setting_key
    );

    // Queues an off-UI lazy read/parse of ONE selected stock locale JSON file (and optionally
    // en/translation.json fallback once if not loaded yet). Resolves the isolated locales root
    // lazily off-UI from `exe_dir` and never loads all locales into memory.
    uint64_t enqueue_load_locale(
        std::filesystem::path exe_dir,
        std::string language_code,
        bool also_load_english_fallback
    );

    // Queues off-UI WIC PNG encoding + atomic file write for File > Export viewport as PNG.
    uint64_t enqueue_save_viewport_png(
        std::filesystem::path path,
        uint32_t width,
        uint32_t height,
        std::vector<uint8_t> bgra_pixels
    );

    // Queues off-UI WIC PNG + CF_DIB payload encoding for File > Export viewport to clipboard.
    uint64_t enqueue_encode_viewport_clipboard(
        uint32_t width,
        uint32_t height,
        std::vector<uint8_t> bgra_pixels
    );

    // Reads the Windows clipboard off the UI thread and stores a complete temporary PNG.
    uint64_t enqueue_paste_clipboard_image(uint32_t clipboard_sequence, uint32_t chain_format, uint64_t doc_id);

    // Queues an asynchronous .chn read + parse + MD5 verify. Returns unique request_id.
    uint64_t enqueue_open(
        std::filesystem::path path,
        uint64_t origin_doc_id,
        uint64_t origin_state_token,
        bool is_startup_open
    );

    // Tests the existence of a companion path without opening or decoding it.
    uint64_t enqueue_probe_path(std::filesystem::path path);

    // Queues an asynchronous .chn encode + MD5 hash + real-path resolve + atomic write
    // in strict serial FIFO order. Returns unique request_id.
    uint64_t enqueue_save(
        std::filesystem::path path,
        uint64_t doc_id,
        uint64_t state_token,
        bool update_path,
        ChnSaveSnapshot snapshot,
        std::shared_ptr<const CanonicalChainSnapshot> canonical_snapshot = nullptr
    );

    // Drains all completed results (called on UI thread upon notification).
    std::vector<FileWorkResult> take_completed();

    bool has_pending_saves() const noexcept {
        return pending_saves_.load(std::memory_order_acquire) > 0;
    }
    bool has_pending_opens() const noexcept {
        return pending_opens_.load(std::memory_order_acquire) > 0;
    }
    bool has_pending_catalog_load() const noexcept {
        return pending_catalog_loads_.load(std::memory_order_acquire) > 0;
    }
    bool has_pending_settings_load() const noexcept {
        return pending_settings_loads_.load(std::memory_order_acquire) > 0;
    }
    bool has_pending_settings_saves() const noexcept {
        return pending_settings_saves_.load(std::memory_order_acquire) > 0;
    }
    bool has_pending_cache_ops() const noexcept {
        return pending_cache_ops_.load(std::memory_order_acquire) > 0;
    }
    bool has_pending_locale_loads() const noexcept {
        return pending_locale_loads_.load(std::memory_order_acquire) > 0;
    }

    // Orderly shutdown: flushes all already-queued durable saves (chains + settings) in FIFO order,
    // drops unstarted reads/catalog/settings/locale loads/cache ops, and joins the worker thread.
    void shutdown();

private:
    struct Task {
        FileWorkResult::Kind kind = FileWorkResult::Kind::Open;
        uint64_t request_id = 0;
        std::filesystem::path path;

        // Open fields
        uint64_t origin_doc_id = 0;
        uint64_t origin_state_token = 0;
        bool is_startup_open = false;

        // Save fields
        uint64_t doc_id = 0;
        uint64_t state_token = 0;
        bool update_path = false;
        ChnSaveSnapshot snapshot;
        std::shared_ptr<const CanonicalChainSnapshot> canonical_snapshot;

        // Settings save / cache maintenance / locale load fields
        ChainnerSettings settings;
        SettingsSaveScope settings_scope = SettingsSaveScope::All;
        std::string cache_directory_key;
        bool cache_clear_contents = false;
        std::string cache_package_id;
        std::string cache_setting_key;
        std::string locale_language;
        bool locale_load_english_fallback = false;

        // Viewport PNG / clipboard encode payload
        uint32_t export_width = 0;
        uint32_t export_height = 0;
        std::vector<uint8_t> export_bgra_pixels;

        uint32_t clipboard_sequence = 0;
        uint32_t chain_clipboard_format = 0;
    };

    void worker_loop();
    void push_result_and_notify(FileWorkResult res, std::atomic<uint32_t>* pending_counter);

    mutable std::mutex notify_mutex_;
    NotifyCallback notify_cb_;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<Task> queue_;
    uint64_t next_request_id_ = 1;
    bool stopping_ = false;

    std::mutex completed_mutex_;
    std::vector<FileWorkResult> completed_;

    std::atomic<uint64_t> latest_open_req_id_{0};
    std::atomic<uint64_t> latest_locale_req_id_{0};
    std::atomic<uint32_t> pending_saves_{0};
    std::atomic<uint32_t> pending_opens_{0};
    std::atomic<uint32_t> pending_catalog_loads_{0};
    std::atomic<uint32_t> pending_settings_loads_{0};
    std::atomic<uint32_t> pending_settings_saves_{0};
    std::atomic<uint32_t> pending_cache_ops_{0};
    std::atomic<uint32_t> pending_locale_loads_{0};

    std::mutex shutdown_mutex_;
    std::filesystem::path cached_locales_exe_dir_;
    std::filesystem::path cached_locales_root_;
    bool cached_locales_resolved_ = false;
    std::thread worker_thread_;
};

} // namespace cn::app
