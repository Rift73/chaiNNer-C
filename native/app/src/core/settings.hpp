#pragma once

#include "core/json.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {

// Stock window size persistence shape (src/common/common-types.ts WindowSize).
struct WindowSizeSetting {
    bool maximized = false;
    int width = 1280;
    int height = 720;

    bool operator==(const WindowSizeSetting&) const noexcept = default;
};

// Exact stock ChainnerSettings contract (src/common/settings/settings.ts).
// Defaults match `defaultSettings` verbatim.
struct ChainnerSettings {
    std::string theme = "default-dark";
    std::string language = "en";
    bool check_for_updates_on_startup = true;
    std::string startup_template;
    bool animate_chain = true;
    bool snap_to_grid = false;
    int snap_to_grid_amount = 16;
    int viewport_export_padding = 20;
    bool show_minimap = false;
    std::string image_preview_background = "theme"; // "theme" | "white" | "black"

    bool experimental_features = false;
    bool hardware_acceleration = false;
    bool allow_multiple_instances = false;

    WindowSizeSetting last_window_size{};

    std::vector<std::string> favorite_nodes;
    JsonValue package_settings = JsonValue::make_object();
    // The file's packageSettings entries that could not be read (a package that is not an object, a value that is
    // not a boolean, finite number or string), or the whole value when it is not an object: written back as they
    // were, under the readable ones, as the old app keeps them.
    JsonValue package_settings_unread = JsonValue::make_object();
    JsonValue storage = JsonValue::make_object();

    // Preserves any unrecognized forward/custom keys losslessly on save
    // (excluding explicitly migrated/dropped keys like useSystemPython/systemPythonLocation).
    JsonValue unknown_extras = JsonValue::make_object();

    bool operator==(const ChainnerSettings&) const noexcept = default;
};

// Static option entry for stock Appearance dropdowns (Color Theme, Language).
struct SettingsSelectOption {
    const char* value = "";
    const char* label = "";
};

const std::vector<SettingsSelectOption>& stock_theme_options() noexcept;
const std::vector<SettingsSelectOption>& stock_language_options() noexcept;

// Stock i18n key ("settings.appearance.colorTheme.options.*") for a theme value.
const char* stock_theme_label_i18n_key(std::string_view theme_id) noexcept;

// Stock `settings.storage` / `settings.storage.recent` single-writer helpers
// (matching src/renderer/hooks/useOpenRecent.ts MAX_ENTRIES = 20).
inline constexpr size_t kMaxRecentFiles = 20;
const JsonValue* get_settings_storage_value(const ChainnerSettings& settings, std::string_view key) noexcept;
void set_settings_storage_value(ChainnerSettings& settings, std::string key, JsonValue value);

const JsonValue* get_settings_package_value(
    const ChainnerSettings& settings, std::string_view package_id, std::string_view key
) noexcept;
void set_settings_package_value(
    ChainnerSettings& settings, const std::string& package_id, const std::string& key, JsonValue value
);
std::vector<std::string> get_settings_recent_files(const ChainnerSettings& settings);
bool push_settings_recent_file(
    ChainnerSettings& settings,
    std::string_view path,
    size_t max_entries = kMaxRecentFiles
);
bool remove_settings_recent_file(ChainnerSettings& settings, std::string_view path);
bool clear_settings_recent_files(ChainnerSettings& settings);

// Restart-only Advanced flags tracked across startup-applied vs currently configured values.
struct RestartOnlyAdvancedFlags {
    bool hardware_acceleration = false;
    bool allow_multiple_instances = false;

    bool operator==(const RestartOnlyAdvancedFlags&) const noexcept = default;
};

struct AdvancedRestartStatus {
    bool initialized = false;
    RestartOnlyAdvancedFlags startup_applied{};
    RestartOnlyAdvancedFlags configured{};
    bool hardware_acceleration_changed = false;
    bool allow_multiple_instances_changed = false;

    bool any_restart_required() const noexcept {
        return hardware_acceleration_changed || allow_multiple_instances_changed;
    }

    bool operator==(const AdvancedRestartStatus&) const noexcept = default;
};

AdvancedRestartStatus compute_advanced_restart_status(
    const RestartOnlyAdvancedFlags& startup_applied,
    const ChainnerSettings& current,
    bool initialized
) noexcept;

// Path to any earlier isolated Experimental editor-favorites.json sidecar (read-only restore
// strictly when `favoriteNodes` was absent from isolated settings.json).
std::filesystem::path isolated_legacy_favorites_path(const std::filesystem::path& isolated_root_dir);
std::optional<std::vector<std::string>> load_legacy_favorites_file(const std::filesystem::path& path);

bool is_valid_stock_theme(std::string_view theme_id) noexcept;
std::string normalize_theme_id(std::string_view theme_id);
std::string normalize_language_code(std::string_view language);
std::string normalize_preview_background(std::string_view bg);

// Stock React Flow coordinate snap for display and saves, truncating toward zero.
double snap_coordinate_to_grid(double value, int grid_amount) noexcept;
// React Flow drag rounding to the nearest grid line, with half ties toward positive infinity.
double round_coordinate_to_grid(double value, int grid_amount) noexcept;

// Normalized linear-ish sRGB RGBA color for Vulkan / Win32 GDI consumption.
struct RgbaColor {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float a = 1.0f;

    bool operator==(const RgbaColor&) const noexcept = default;

    uint8_t r8() const noexcept;
    uint8_t g8() const noexcept;
    uint8_t b8() const noexcept;
};

// Interpolate normalized RGB in the stock gamma curve and quantize the result to eight bits.
std::array<float, 3> interpolate_linear_rgb(
    const std::array<float, 3>& a, const std::array<float, 3>& b, float factor) noexcept;

// Resolved semantic color tokens derived verbatim from src/renderer/colors.scss.
// Shared cleanly across Vulkan canvas/grid/nodes/chrome, docked preview, Settings modal,
// and external shell/sidebar/card consumers via settings notifications.
struct ThemePalette {
    std::string requested_theme_id = "default-dark";
    std::string effective_theme_id = "default-dark"; // resolves default-system -> default-dark/light
    bool is_light = false;

    // Core Chakra/SCSS theme ramp (000..900)
    RgbaColor shade_000{};
    RgbaColor shade_100{};
    RgbaColor shade_200{};
    RgbaColor shade_300{};
    RgbaColor shade_400{};
    RgbaColor shade_500{};
    RgbaColor shade_600{};
    RgbaColor shade_700{};
    RgbaColor shade_750{};
    RgbaColor shade_800{};
    RgbaColor shade_900{};

    // Semantic CSS variables from src/renderer/colors.scss
    RgbaColor bg_800{};
    RgbaColor bg_700{};
    RgbaColor bg_600{};
    RgbaColor fg_000{};
    RgbaColor fg_300{};
    RgbaColor window_bg{};
    RgbaColor header_bg{};
    RgbaColor chain_editor_bg{};
    RgbaColor node_selector_bg{};
    RgbaColor selector_node_bg{};
    RgbaColor selector_icon{};
    RgbaColor pane_icon{};

    RgbaColor node_bg_color{};
    RgbaColor node_border_color{};
    RgbaColor node_disable_bg{};
    RgbaColor node_disable_fg{};
    RgbaColor node_icon_color{};
    RgbaColor node_valid_bg{};
    RgbaColor node_valid_fg{};
    RgbaColor node_invalid_bg{};
    RgbaColor node_invalid_fg{};
    RgbaColor node_timer_bg{};
    RgbaColor node_timer_fg{};

    RgbaColor connection_color{};
    RgbaColor grid_dot_color{};

    RgbaColor minimap_bg{};
    RgbaColor minimap_node{};
    RgbaColor minimap_mask_fill{};
    RgbaColor minimap_mask_stroke{};

    RgbaColor controls_bg{};
    RgbaColor controls_bg_hover{};

    // Accent / modal interactive colors (Chakra blue-300 / blue-500 / divider)
    RgbaColor accent{};
    RgbaColor accent_hover{};
    RgbaColor accent_fg{};
    RgbaColor divider{};
    RgbaColor input_bg{};
    RgbaColor input_border{};
    RgbaColor switch_track_off{};

    bool operator==(const ThemePalette&) const noexcept = default;
};

// Resolves any stock theme id ("default-dark", "default-light", "default-system",
// "charcoal-dark", ..., "comfort-dark") into its exact src/renderer/colors.scss palette.
ThemePalette resolve_theme_palette(std::string_view theme_id, bool system_prefers_light = false);

// Schema-driven runtime package setting definitions parsed strictly from backend GET /packages
// (matching backend/src/api/settings.py and src/common/common-types.ts Setting / Package).
enum class PackageSettingType : uint8_t {
    Toggle,
    Dropdown,
    Number,
    Cache,
};

struct PackageDropdownOption {
    std::string label;
    std::string value;

    bool operator==(const PackageDropdownOption&) const noexcept = default;
};

struct PackageSettingSchema {
    PackageSettingType type = PackageSettingType::Toggle;
    std::string key;
    std::string label;
    std::string description;
    bool disabled = false;

    // Default value (stored as JsonValue matching bool / string / number)
    JsonValue default_value;

    // Dropdown metadata
    std::vector<PackageDropdownOption> options;
    bool small_dropdown = false;

    // Number metadata
    double min_value = 0.0;
    double max_value = 100.0;

    // Cache metadata (directory key under <root>/cache/<directory>)
    std::string cache_directory;

    bool operator==(const PackageSettingSchema&) const noexcept = default;
};

struct PackageSettingsGroup {
    std::string id;
    std::string name;
    std::string icon;
    std::string color;
    std::string description;
    bool disabled = false;
    std::string disabled_reason;
    std::vector<PackageSettingSchema> settings;

    bool operator==(const PackageSettingsGroup&) const noexcept = default;
};

// Parses backend GET /packages JSON array into schema-driven PackageSettingsGroup entries.
// Returns only valid packages (caller filters `!pkg.settings.empty()` for the Python tab).
std::vector<PackageSettingsGroup> parse_packages_response(const JsonValue& json);

// Resolves a package cache directory strictly inside the isolated root directory:
//   <root_dir>/cache/<cache_key>
// Rejects path traversal ("..", absolute paths, drive prefixes, separators) so cache
// clear/create never touches files outside the isolated cache subtree.
std::filesystem::path isolated_package_cache_dir(
    const std::filesystem::path& isolated_root_dir,
    std::string_view cache_key
);

// Validates a packageSettings JSON object before it is saved (the load keeps what this refuses apart).
bool validate_package_settings_object(
    const JsonValue& pkg_settings,
    const std::filesystem::path& source_path,
    std::string& out_error
);

struct SettingsParseResult {
    bool ok = false;
    bool migrated = false;
    bool favorite_nodes_present = false;
    ChainnerSettings settings;
    std::string error;
};

// Parses & migrates stock settings.json text (honoring UTF-8 BOM, legacy theme map,
// dropping useSystemPython/systemPythonLocation, keeping unreadable packageSettings entries apart).
SettingsParseResult parse_settings_json(
    std::string_view text,
    const std::filesystem::path& source_path = {}
);

// Serializes ChainnerSettings to stock JSON object (preserving unknown_extras).
JsonValue settings_to_json(const ChainnerSettings& settings);

// Formats JsonValue with 4-space indentation matching Node.js JSON.stringify(settings, null, 4).
std::string stringify_json_pretty(const JsonValue& value, int indent_spaces = 4);

struct SettingsWriteResult {
    bool ok = false;
    bool wrote_bytes = false; // false when existing file already held identical bytes
    std::string error;
};

// Atomically writes ChainnerSettings to `path` using cn::files::write_atomic (creating
// parent directory if needed). Never leaves a partial settings.json on disk.
SettingsWriteResult write_isolated_settings_file(
    const std::filesystem::path& path,
    const ChainnerSettings& settings
);

// Snapshot passed to registered SettingsObserver callbacks whenever settings, theme, or language change.
struct SettingsUpdateEvent {
    uint64_t revision = 0;
    const ChainnerSettings* settings = nullptr;
    const ThemePalette* theme = nullptr;
    AdvancedRestartStatus advanced_restart{};
};

// Lightweight observable subscription bus for components (canvas/cards, shell/sidebar,
// preview dock, authoring panels, etc.) to react cleanly to live theme/settings updates.
class SettingsObserverRegistry {
public:
    using Callback = std::function<void(const SettingsUpdateEvent&)>;

    uint64_t subscribe(Callback cb);
    void unsubscribe(uint64_t token);
    void notify(
        uint64_t revision,
        const ChainnerSettings& settings,
        const ThemePalette& theme,
        const AdvancedRestartStatus& advanced_restart = {}
    ) const;
    void clear();

private:
    struct Entry {
        uint64_t token = 0;
        Callback callback;
    };
    uint64_t next_token_ = 1;
    std::vector<Entry> entries_;
};

} // namespace cn::app
