#include "core/settings.hpp"

#include "atomic_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <sstream>
#include <system_error>
#include <unordered_set>

namespace cn::app {
namespace {

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

constexpr RgbaColor rgb(uint32_t color, float alpha = 1.0f) noexcept {
    return {
        static_cast<float>((color >> 16) & 0xff) / 255.0f,
        static_cast<float>((color >> 8) & 0xff) / 255.0f,
        static_cast<float>(color & 0xff) / 255.0f,
        alpha
    };
}

#include "stock_theme_palette.inc"

RgbaColor mix_color(RgbaColor a, RgbaColor b, float weight_a) noexcept {
    const float wb = 1.0f - weight_a;
    return {
        a.r * weight_a + b.r * wb,
        a.g * weight_a + b.g * wb,
        a.b * weight_a + b.b * wb,
        a.a * weight_a + b.a * wb
    };
}

bool is_known_settings_key(std::string_view key) noexcept {
    return key == "theme"
        || key == "language"
        || key == "checkForUpdatesOnStartup"
        || key == "startupTemplate"
        || key == "animateChain"
        || key == "snapToGrid"
        || key == "snapToGridAmount"
        || key == "viewportExportPadding"
        || key == "showMinimap"
        || key == "imagePreviewBackground"
        || key == "experimentalFeatures"
        || key == "hardwareAcceleration"
        || key == "allowMultipleInstances"
        || key == "lastWindowSize"
        || key == "favoriteNodes"
        || key == "packageSettings"
        || key == "storage";
}

void append_pretty_json(const JsonValue& v, int indent_spaces, int depth, std::string& out) {
    auto append_indent = [&](int d) {
        if (indent_spaces > 0 && d > 0) {
            out.append(static_cast<size_t>(indent_spaces * d), ' ');
        }
    };

    switch (v.kind()) {
        case JsonValue::Kind::Null:
        case JsonValue::Kind::Bool:
        case JsonValue::Kind::Number:
        case JsonValue::Kind::String:
            v.append_js_to(out);
            return;
        case JsonValue::Kind::Array: {
            const auto& arr = v.as_array();
            if (arr.empty()) {
                out.append("[]");
                return;
            }
            out.append("[\n");
            for (size_t i = 0; i < arr.size(); ++i) {
                append_indent(depth + 1);
                append_pretty_json(arr[i], indent_spaces, depth + 1, out);
                if (i + 1u < arr.size()) {
                    out.push_back(',');
                }
                out.push_back('\n');
            }
            append_indent(depth);
            out.push_back(']');
            return;
        }
        case JsonValue::Kind::Object: {
            const auto& obj = v.as_object();
            if (obj.empty()) {
                out.append("{}");
                return;
            }
            out.append("{\n");
            for (size_t i = 0; i < obj.size(); ++i) {
                append_indent(depth + 1);
                JsonValue(obj[i].first).append_js_to(out);
                out.append(": ");
                append_pretty_json(obj[i].second, indent_spaces, depth + 1, out);
                if (i + 1u < obj.size()) {
                    out.push_back(',');
                }
                out.push_back('\n');
            }
            append_indent(depth);
            out.push_back('}');
            return;
        }
    }
}

bool parse_int_clamped(const JsonValue* v, int lo, int hi, int& out_val) noexcept {
    if (!v || !v->is_number() || !std::isfinite(v->as_number())) {
        return false;
    }
    const double d = std::round(v->as_number());
    if (d < static_cast<double>(lo)) {
        out_val = lo;
    } else if (d > static_cast<double>(hi)) {
        out_val = hi;
    } else {
        out_val = static_cast<int>(d);
    }
    return true;
}

bool is_package_setting_value(const JsonValue& val) noexcept {
    return val.is_bool() || val.is_string() || (val.is_number() && std::isfinite(val.as_number()));
}

// A settings file's packageSettings split into its readable part (package ID -> setting key -> boolean, finite
// number or string) and the entries that are not, kept for writing back (ChainnerSettings::package_settings_unread).
void split_package_settings(const JsonValue& pkg_settings, JsonValue& readable, JsonValue& unread) {
    readable = JsonValue::make_object();
    unread = JsonValue::make_object();
    if (!pkg_settings.is_object()) {
        unread = pkg_settings;
        return;
    }
    for (const auto& [pkg_id, pkg_val] : pkg_settings.as_object()) {
        if (pkg_id.empty() || !pkg_val.is_object()) {
            unread.set(pkg_id, pkg_val);
            continue;
        }
        JsonValue pkg = JsonValue::make_object();
        JsonValue bad = JsonValue::make_object();
        for (const auto& [key, val] : pkg_val.as_object()) {
            (!key.empty() && is_package_setting_value(val) ? pkg : bad).set(key, val);
        }
        readable.set(pkg_id, std::move(pkg));
        if (!bad.as_object().empty()) unread.set(pkg_id, std::move(bad));
    }
}

// The packageSettings a save writes: the readable settings, with the unread entries they do not replace.
JsonValue merged_package_settings(const JsonValue& readable, const JsonValue& unread) {
    JsonValue out = readable.is_object() ? readable : JsonValue::make_object();
    if (!unread.is_object()) return out.as_object().empty() ? unread : out;
    for (const auto& [pkg_id, value] : unread.as_object()) {
        JsonValue* target = out.find(pkg_id);
        if (!target) {
            out.set(pkg_id, value);
        } else if (value.is_object() && target->is_object()) {
            for (const auto& [key, val] : value.as_object()) {
                if (!target->find(key)) target->set(key, val);
            }
        }
    }
    return out;
}

} // namespace

uint8_t RgbaColor::r8() const noexcept {
    return static_cast<uint8_t>(std::clamp(std::lround(r * 255.0f), 0l, 255l));
}

uint8_t RgbaColor::g8() const noexcept {
    return static_cast<uint8_t>(std::clamp(std::lround(g * 255.0f), 0l, 255l));
}

uint8_t RgbaColor::b8() const noexcept {
    return static_cast<uint8_t>(std::clamp(std::lround(b * 255.0f), 0l, 255l));
}

std::array<float, 3> interpolate_linear_rgb(
    const std::array<float, 3>& a, const std::array<float, 3>& b, float factor) noexcept {
    // Stock Color.lerpLinear rounds each gamma-corrected channel to an eight-bit CSS color.
    std::array<float, 3> out{};
    const float t = std::clamp(factor, 0.0f, 1.0f);
    for (size_t i = 0; i < out.size(); ++i) {
        const float ca = std::clamp(a[i], 0.0f, 1.0f);
        const float cb = std::clamp(b[i], 0.0f, 1.0f);
        const float mixed = std::lerp(std::pow(ca, 2.2f), std::pow(cb, 2.2f), t);
        out[i] = std::round(255.0f * std::pow(mixed, 1.0f / 2.2f)) / 255.0f;
    }
    return out;
}

const std::vector<SettingsSelectOption>& stock_theme_options() noexcept {
    static const std::vector<SettingsSelectOption> opts = {
        {"default-dark", "Dark"},
        {"default-light", "Light"},
        {"default-system", "System"},
        {"charcoal-dark", "Charcoal"},
        {"coffee-dark", "Coffee"},
        {"blueberry-dark", "Blueberry"},
        {"dusk-dark", "Dusk"},
        {"oled-dark", "OLED"},
        {"cyberpunk-dark", "Cyberpunk"},
        {"mixer-dark", "Mixer3D"},
        {"notreal-dark", "NotRealEngine"},
        {"comfort-dark", "ComfortUI"},
    };
    return opts;
}

const std::vector<SettingsSelectOption>& stock_language_options() noexcept {
    static const std::vector<SettingsSelectOption> opts = {
        {"en", "English"},
        {"es", "Español"},
        {"de", "Deutsch"},
        {"fr", "Français"},
        {"it", "Italiano"},
        {"ja", "日本語"},
        {"zh-CN", "中文"},
        {"ru", "Русский"},
        {"ko", "한국어"},
        {"nl", "Nederlands"},
        {"pl", "Polski"},
        {"tr", "Türkçe"},
        {"uk", "Українська"},
        {"hi", "हिन्दी"},
        {"pt-BR", "Português (Brasil)"},
    };
    return opts;
}

const char* stock_theme_label_i18n_key(std::string_view theme_id) noexcept {
    if (theme_id == "default-dark") return "settings.appearance.colorTheme.options.dark";
    if (theme_id == "default-light") return "settings.appearance.colorTheme.options.light";
    if (theme_id == "default-system") return "settings.appearance.colorTheme.options.system";
    if (theme_id == "charcoal-dark") return "settings.appearance.colorTheme.options.charcoal";
    if (theme_id == "coffee-dark") return "settings.appearance.colorTheme.options.coffee";
    if (theme_id == "blueberry-dark") return "settings.appearance.colorTheme.options.blueberry";
    if (theme_id == "dusk-dark") return "settings.appearance.colorTheme.options.dusk";
    if (theme_id == "oled-dark") return "settings.appearance.colorTheme.options.oled";
    if (theme_id == "cyberpunk-dark") return "settings.appearance.colorTheme.options.cyberpunk";
    if (theme_id == "mixer-dark") return "settings.appearance.colorTheme.options.mixer";
    if (theme_id == "notreal-dark") return "settings.appearance.colorTheme.options.notreal";
    if (theme_id == "comfort-dark") return "settings.appearance.colorTheme.options.comfort";
    return "settings.appearance.colorTheme.options.dark";
}

const JsonValue* get_settings_storage_value(
    const ChainnerSettings& settings,
    std::string_view key
) noexcept {
    if (key.empty() || !settings.storage.is_object()) {
        return nullptr;
    }
    return settings.storage.find(key);
}

void set_settings_storage_value(
    ChainnerSettings& settings,
    std::string key,
    JsonValue value
) {
    if (key.empty()) {
        return;
    }
    if (!settings.storage.is_object()) {
        settings.storage = JsonValue::make_object();
    }
    settings.storage.set(std::move(key), std::move(value));
}

const JsonValue* get_settings_package_value(
    const ChainnerSettings& settings, std::string_view package_id, std::string_view key
) noexcept {
    if (!settings.package_settings.is_object()) return nullptr;
    const JsonValue* package = settings.package_settings.find(package_id);
    return package && package->is_object() ? package->find(key) : nullptr;
}

void set_settings_package_value(
    ChainnerSettings& settings, const std::string& package_id, const std::string& key, JsonValue value
) {
    if (!settings.package_settings.is_object()) {
        settings.package_settings = JsonValue::make_object();
    }
    JsonValue* package = settings.package_settings.find(package_id);
    if (!package || !package->is_object()) {
        package = &settings.package_settings.set(package_id, JsonValue::make_object());
    }
    package->set(key, std::move(value));
}

std::vector<std::string> get_settings_recent_files(const ChainnerSettings& settings) {
    std::vector<std::string> out;
    const JsonValue* recent = get_settings_storage_value(settings, "recent");
    if (!recent || !recent->is_array()) {
        return out;
    }
    out.reserve(recent->as_array().size());
    for (const JsonValue& item : recent->as_array()) {
        if (item.is_string() && !item.as_string().empty()) {
            out.push_back(item.as_string());
        }
    }
    return out;
}

bool push_settings_recent_file(
    ChainnerSettings& settings,
    std::string_view path,
    size_t max_entries
) {
    if (path.empty() || max_entries == 0u) {
        return false;
    }
    std::vector<std::string> items = get_settings_recent_files(settings);
    if (!items.empty() && items.back() == path && items.size() <= max_entries) {
        return false;
    }
    items.erase(
        std::remove_if(
            items.begin(),
            items.end(),
            [path](const std::string& p) noexcept { return p == path; }
        ),
        items.end()
    );
    items.emplace_back(path);
    if (items.size() > max_entries) {
        items.erase(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(items.size() - max_entries));
    }

    JsonValue arr = JsonValue::make_array();
    arr.as_array().reserve(items.size());
    for (auto& s : items) {
        arr.as_array().emplace_back(std::move(s));
    }
    set_settings_storage_value(settings, "recent", std::move(arr));
    return true;
}

bool remove_settings_recent_file(
    ChainnerSettings& settings,
    std::string_view path
) {
    if (path.empty()) {
        return false;
    }
    std::vector<std::string> items = get_settings_recent_files(settings);
    const size_t before = items.size();
    items.erase(
        std::remove_if(
            items.begin(),
            items.end(),
            [path](const std::string& p) noexcept { return p == path; }
        ),
        items.end()
    );
    if (items.size() == before) {
        return false;
    }
    JsonValue arr = JsonValue::make_array();
    arr.as_array().reserve(items.size());
    for (auto& s : items) {
        arr.as_array().emplace_back(std::move(s));
    }
    set_settings_storage_value(settings, "recent", std::move(arr));
    return true;
}

bool clear_settings_recent_files(ChainnerSettings& settings) {
    const auto existing = get_settings_recent_files(settings);
    if (existing.empty()) {
        return false;
    }
    set_settings_storage_value(settings, "recent", JsonValue::make_array());
    return true;
}

AdvancedRestartStatus compute_advanced_restart_status(
    const RestartOnlyAdvancedFlags& startup_applied,
    const ChainnerSettings& current,
    bool initialized
) noexcept {
    AdvancedRestartStatus st{};
    st.initialized = initialized;
    st.startup_applied = startup_applied;
    st.configured.hardware_acceleration = current.hardware_acceleration;
    st.configured.allow_multiple_instances = current.allow_multiple_instances;
    if (initialized) {
        st.hardware_acceleration_changed =
            (st.configured.hardware_acceleration != st.startup_applied.hardware_acceleration);
        st.allow_multiple_instances_changed =
            (st.configured.allow_multiple_instances != st.startup_applied.allow_multiple_instances);
    }
    return st;
}

std::filesystem::path isolated_legacy_favorites_path(const std::filesystem::path& isolated_root_dir) {
    if (isolated_root_dir.empty()) {
        return {};
    }
    return isolated_root_dir / "editor-favorites.json";
}

std::optional<std::vector<std::string>> load_legacy_favorites_file(const std::filesystem::path& path) {
    if (path.empty()) {
        return std::nullopt;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
        return std::nullopt;
    }
    constexpr std::uintmax_t kMaxLegacyFavoritesBytes = 4u * 1024u * 1024u;
    const std::uintmax_t sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0u || sz > kMaxLegacyFavoritesBytes) {
        return std::nullopt;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.bad()) {
        return std::nullopt;
    }
    std::string raw = ss.str();
    std::string_view text = raw;
    if (text.size() >= 3u
        && static_cast<unsigned char>(text[0]) == 0xEFu
        && static_cast<unsigned char>(text[1]) == 0xBBu
        && static_cast<unsigned char>(text[2]) == 0xBFu) {
        text.remove_prefix(3u);
    }
    const JsonParseResult parsed = parse_json(text);
    if (!parsed.ok) {
        return std::nullopt;
    }

    const JsonValue* arr = nullptr;
    if (parsed.value.is_array()) {
        arr = &parsed.value;
    } else if (parsed.value.is_object()) {
        if (const JsonValue* fn = parsed.value.find("favoriteNodes"); fn && fn->is_array()) {
            arr = fn;
        } else if (const JsonValue* fav = parsed.value.find("favorites"); fav && fav->is_array()) {
            arr = fav;
        }
    }
    if (!arr) {
        return std::nullopt;
    }

    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    out.reserve(arr->as_array().size());
    for (const JsonValue& item : arr->as_array()) {
        if (item.is_string() && !item.as_string().empty() && seen.insert(item.as_string()).second) {
            out.push_back(item.as_string());
        }
    }
    return out;
}

bool is_valid_stock_theme(std::string_view theme_id) noexcept {
    for (const auto& opt : stock_theme_options()) {
        if (theme_id == opt.value) return true;
    }
    return false;
}

std::string normalize_theme_id(std::string_view theme_id) {
    // Stock newThemeSystem migration (src/common/settings/migration.ts).
    if (theme_id == "dark") return "default-dark";
    if (theme_id == "light") return "default-light";
    if (theme_id == "system") return "default-system";
    if (is_valid_stock_theme(theme_id)) {
        return std::string(theme_id);
    }
    return "default-dark";
}

std::string normalize_language_code(std::string_view language) {
    // Exact stock normalizeLanguage (src/common/i18n.ts).
    for (const auto& opt : stock_language_options()) {
        if (language == opt.value) {
            return std::string(opt.value);
        }
    }
    return "en";
}

std::string normalize_preview_background(std::string_view bg) {
    if (bg == "white") return "white";
    if (bg == "black") return "black";
    return "theme";
}

double snap_coordinate_to_grid(double value, int grid_amount) noexcept {
    if (!std::isfinite(value) || grid_amount <= 0) {
        return value;
    }
    const double step = static_cast<double>(grid_amount);
    return value - std::fmod(value, step);
}

double round_coordinate_to_grid(double value, int grid_amount) noexcept {
    if (!std::isfinite(value) || grid_amount <= 0) {
        return value;
    }
    const double step = static_cast<double>(grid_amount);
    const double units = value / step;
    const double lower = std::floor(units);
    return (units - lower < 0.5 ? lower : lower + 1.0) * step;
}

ThemePalette resolve_theme_palette(std::string_view theme_id, bool system_prefers_light) {
    ThemePalette p{};
    p.requested_theme_id = normalize_theme_id(theme_id);
    if (p.requested_theme_id == "default-system") {
        p.effective_theme_id = system_prefers_light ? "default-light" : "default-dark";
    } else {
        p.effective_theme_id = p.requested_theme_id;
    }
    p.is_light = (p.effective_theme_id == "default-light");

    const StockThemeColors* colors = &kStockFallbackColors;
    for (const auto& row : kStockThemeColorSets) {
        if (row.id == p.requested_theme_id && row.is_light == p.is_light) {
            colors = row.colors;
            break;
        }
    }
    // An undefined dark ink variable falls back to the inherited Chakra body
    // color in the selector and the node footer. Match that in the concrete palette.
    for (size_t i = 0; i < kStockThemeFields.size(); ++i) {
        p.*kStockThemeFields[i] = (*colors)[i].value_or(kStockInheritedDarkInk);
    }

    // Native control colors outside the document-root stylesheet.
    if (p.is_light) {
        p.accent = rgb(0x3182ce);       // Chakra blue.500
        p.accent_hover = rgb(0x2b6cb0); // Chakra blue.600
        p.accent_fg = rgb(0xffffff);
        p.divider = p.shade_300;
        p.input_bg = p.shade_000;
        p.input_border = p.shade_300;
        p.switch_track_off = p.shade_300;
    } else {
        p.accent = rgb(0x63b3ed);       // Chakra blue.300
        p.accent_hover = rgb(0x90cdf4); // Chakra blue.200
        p.accent_fg = rgb(0x1a202c);
        p.divider = mix_color(p.shade_600, p.shade_700, 0.45f);
        p.input_bg = p.shade_750;
        p.input_border = p.shade_600;
        p.switch_track_off = p.shade_600;
    }

    if (p.effective_theme_id == "cyberpunk-dark") {
        p.input_bg = p.window_bg;
    } else if (p.effective_theme_id == "notreal-dark") {
        p.input_bg = rgb(0x1c1e1b);
        p.divider = rgb(0x3a3d38);
        p.switch_track_off = rgb(0x454843);
    } else if (p.effective_theme_id == "oled-dark") {
        p.divider = p.shade_600;
        p.input_bg = rgb(0x101010);
        p.input_border = p.shade_500;
    }

    // React Flow's Background uses the same SVG fill across themes. The grid shader applies coverage.
    p.grid_dot_color = rgb(0x91919a);

    return p;
}

std::vector<PackageSettingsGroup> parse_packages_response(const JsonValue& json) {
    std::vector<PackageSettingsGroup> out;
    if (!json.is_array()) {
        return out;
    }

    for (const JsonValue& pkg_v : json.as_array()) {
        if (!pkg_v.is_object()) continue;
        const JsonValue* id_v = pkg_v.find("id");
        const JsonValue* name_v = pkg_v.find("name");
        if (!id_v || !id_v->is_string() || id_v->as_string().empty()) continue;

        PackageSettingsGroup group;
        group.id = id_v->as_string();
        group.name = (name_v && name_v->is_string() && !name_v->as_string().empty())
            ? name_v->as_string()
            : group.id;
        if (const JsonValue* icon_v = pkg_v.find("icon"); icon_v && icon_v->is_string()) {
            group.icon = icon_v->as_string();
        }
        if (const JsonValue* col_v = pkg_v.find("color"); col_v && col_v->is_string()) {
            group.color = col_v->as_string();
        }
        if (const JsonValue* desc_v = pkg_v.find("description"); desc_v && desc_v->is_string()) {
            group.description = desc_v->as_string();
        }
        if (const JsonValue* dis_v = pkg_v.find("disabled"); dis_v && dis_v->is_bool()) {
            group.disabled = dis_v->as_bool();
        }
        if (const JsonValue* dr_v = pkg_v.find("disabledReason"); dr_v && dr_v->is_string()) {
            group.disabled_reason = dr_v->as_string();
        }

        const JsonValue* settings_v = pkg_v.find("settings");
        if (settings_v && settings_v->is_array()) {
            for (const JsonValue& sv : settings_v->as_array()) {
                if (!sv.is_object()) continue;
                const JsonValue* type_v = sv.find("type");
                const JsonValue* key_v = sv.find("key");
                const JsonValue* label_v = sv.find("label");
                if (!type_v || !type_v->is_string() || !key_v || !key_v->is_string() || key_v->as_string().empty()) {
                    continue;
                }

                PackageSettingSchema s;
                s.key = key_v->as_string();
                s.label = (label_v && label_v->is_string() && !label_v->as_string().empty())
                    ? label_v->as_string()
                    : s.key;
                if (const JsonValue* dv = sv.find("description"); dv && dv->is_string()) {
                    s.description = dv->as_string();
                }
                if (const JsonValue* dis = sv.find("disabled"); dis && dis->is_bool()) {
                    s.disabled = dis->as_bool();
                }

                const std::string& t = type_v->as_string();
                if (t == "toggle") {
                    s.type = PackageSettingType::Toggle;
                    const JsonValue* def_v = sv.find("default");
                    s.default_value = JsonValue(def_v && def_v->is_bool() ? def_v->as_bool() : false);
                } else if (t == "dropdown") {
                    s.type = PackageSettingType::Dropdown;
                    if (const JsonValue* opts_v = sv.find("options"); opts_v && opts_v->is_array()) {
                        for (const JsonValue& ov : opts_v->as_array()) {
                            if (!ov.is_object()) continue;
                            const JsonValue* ol = ov.find("label");
                            const JsonValue* val = ov.find("value");
                            if (!val || !val->is_string()) continue;
                            PackageDropdownOption opt;
                            opt.value = val->as_string();
                            opt.label = (ol && ol->is_string() && !ol->as_string().empty())
                                ? ol->as_string()
                                : opt.value;
                            s.options.push_back(std::move(opt));
                        }
                    }
                    if (const JsonValue* sm = sv.find("small"); sm && sm->is_bool()) {
                        s.small_dropdown = sm->as_bool();
                    }
                    const JsonValue* def_v = sv.find("default");
                    if (def_v && def_v->is_string()) {
                        s.default_value = JsonValue(def_v->as_string());
                    } else if (!s.options.empty()) {
                        s.default_value = JsonValue(s.options.front().value);
                    } else {
                        s.default_value = JsonValue(std::string{});
                    }
                } else if (t == "number") {
                    s.type = PackageSettingType::Number;
                    if (const JsonValue* min_v = sv.find("min"); min_v && min_v->is_number() && std::isfinite(min_v->as_number())) {
                        s.min_value = min_v->as_number();
                    }
                    if (const JsonValue* max_v = sv.find("max"); max_v && max_v->is_number() && std::isfinite(max_v->as_number())) {
                        s.max_value = max_v->as_number();
                    }
                    if (s.max_value < s.min_value) {
                        std::swap(s.min_value, s.max_value);
                    }
                    const JsonValue* def_v = sv.find("default");
                    double def_num = (def_v && def_v->is_number() && std::isfinite(def_v->as_number()))
                        ? def_v->as_number()
                        : s.min_value;
                    def_num = std::clamp(def_num, s.min_value, s.max_value);
                    s.default_value = JsonValue(def_num);
                } else if (t == "cache") {
                    s.type = PackageSettingType::Cache;
                    if (const JsonValue* dir_v = sv.find("directory"); dir_v && dir_v->is_string()) {
                        s.cache_directory = dir_v->as_string();
                    }
                    const JsonValue* def_v = sv.find("default");
                    s.default_value = JsonValue((def_v && def_v->is_string()) ? def_v->as_string() : std::string{});
                } else {
                    continue;
                }

                group.settings.push_back(std::move(s));
            }
        }

        out.push_back(std::move(group));
    }

    return out;
}

std::filesystem::path isolated_package_cache_dir(
    const std::filesystem::path& isolated_root_dir,
    std::string_view cache_key
) {
    if (isolated_root_dir.empty() || cache_key.empty()) {
        return {};
    }
    // Strictly reject traversal, drive letters, path separators, or control chars.
    for (char ch : cache_key) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc < 0x20u || ch == '/' || ch == '\\' || ch == ':' || ch == '*' || ch == '?'
            || ch == '"' || ch == '<' || ch == '>' || ch == '|') {
            return {};
        }
    }
    if (cache_key == "." || cache_key == ".." || cache_key.find("..") != std::string_view::npos) {
        return {};
    }
    std::u8string u8(reinterpret_cast<const char8_t*>(cache_key.data()), cache_key.size());
    return isolated_root_dir / "cache" / std::filesystem::path(std::move(u8));
}

bool validate_package_settings_object(
    const JsonValue& pkg_settings,
    const std::filesystem::path& source_path,
    std::string& out_error
) {
    const std::string path_str = path_to_utf8(source_path);
    if (!pkg_settings.is_object()) {
        out_error = "Isolated settings 'packageSettings' must be a JSON object"
            + (path_str.empty() ? std::string(".") : (": " + path_str));
        return false;
    }

    for (const auto& [pkg_id, pkg_val] : pkg_settings.as_object()) {
        if (pkg_id.empty()) {
            out_error = "Isolated settings 'packageSettings' contains an empty package ID"
                + (path_str.empty() ? std::string(".") : (": " + path_str));
            return false;
        }
        if (!pkg_val.is_object()) {
            out_error = "Isolated settings packageSettings['" + pkg_id + "'] must be a JSON object"
                + (path_str.empty() ? std::string(".") : (": " + path_str));
            return false;
        }
        for (const auto& [key, val] : pkg_val.as_object()) {
            if (key.empty()) {
                out_error = "Isolated settings packageSettings['" + pkg_id + "'] contains an empty setting key"
                    + (path_str.empty() ? std::string(".") : (": " + path_str));
                return false;
            }
            if (!is_package_setting_value(val)) {
                out_error = "Isolated setting '" + pkg_id + "." + key
                    + "' must be a boolean, finite number, or string"
                    + (path_str.empty() ? std::string(".") : (" (" + path_str + ")."));
                return false;
            }
        }
    }
    return true;
}

SettingsParseResult parse_settings_json(
    std::string_view text,
    const std::filesystem::path& source_path
) {
    SettingsParseResult res;
    const std::string path_str = path_to_utf8(source_path);

    if (text.size() >= 3u
        && static_cast<unsigned char>(text[0]) == 0xEFu
        && static_cast<unsigned char>(text[1]) == 0xBBu
        && static_cast<unsigned char>(text[2]) == 0xBFu) {
        text.remove_prefix(3u);
    }

    const JsonParseResult parsed = parse_json(text);
    if (!parsed.ok) {
        res.ok = false;
        res.error = "Isolated settings JSON is invalid"
            + (path_str.empty() ? std::string(": ") : (" (" + path_str + "): "))
            + parsed.error;
        return res;
    }
    if (!parsed.value.is_object()) {
        res.ok = false;
        res.error = "Isolated settings root must be a JSON object"
            + (path_str.empty() ? std::string(".") : (": " + path_str));
        return res;
    }

    const JsonValue& root = parsed.value;
    // Like a clamped value, an entry that cannot be read leaves the file as it is; a save writes it back as it was.
    if (const JsonValue* pkg_v = root.find("packageSettings"); pkg_v != nullptr) {
        split_package_settings(*pkg_v, res.settings.package_settings, res.settings.package_settings_unread);
    } else {
        res.settings.package_settings = JsonValue::make_object();
    }

    if (const JsonValue* v = root.find("theme"); v && v->is_string()) {
        const std::string migrated_theme = normalize_theme_id(v->as_string());
        if (migrated_theme != v->as_string()) {
            res.migrated = true;
        }
        res.settings.theme = migrated_theme;
    }
    if (const JsonValue* v = root.find("language"); v && v->is_string()) {
        const std::string norm_lang = normalize_language_code(v->as_string());
        if (norm_lang != v->as_string()) {
            res.migrated = true;
        }
        res.settings.language = norm_lang;
    }
    if (const JsonValue* v = root.find("checkForUpdatesOnStartup"); v && v->is_bool()) {
        res.settings.check_for_updates_on_startup = v->as_bool();
    }
    if (const JsonValue* v = root.find("startupTemplate"); v && v->is_string()) {
        res.settings.startup_template = v->as_string();
    }
    if (const JsonValue* v = root.find("animateChain"); v && v->is_bool()) {
        res.settings.animate_chain = v->as_bool();
    }
    if (const JsonValue* v = root.find("snapToGrid"); v && v->is_bool()) {
        res.settings.snap_to_grid = v->as_bool();
    }
    {
        int amt = res.settings.snap_to_grid_amount;
        if (parse_int_clamped(root.find("snapToGridAmount"), 1, 45, amt)) {
            res.settings.snap_to_grid_amount = amt;
        }
    }
    {
        int pad = res.settings.viewport_export_padding;
        if (parse_int_clamped(root.find("viewportExportPadding"), 0, 100, pad)) {
            res.settings.viewport_export_padding = pad;
        }
    }
    if (const JsonValue* v = root.find("showMinimap"); v && v->is_bool()) {
        res.settings.show_minimap = v->as_bool();
    }
    if (const JsonValue* v = root.find("imagePreviewBackground"); v && v->is_string()) {
        res.settings.image_preview_background = normalize_preview_background(v->as_string());
    }
    if (const JsonValue* v = root.find("experimentalFeatures"); v && v->is_bool()) {
        res.settings.experimental_features = v->as_bool();
    }
    if (const JsonValue* v = root.find("hardwareAcceleration"); v && v->is_bool()) {
        res.settings.hardware_acceleration = v->as_bool();
    }
    if (const JsonValue* v = root.find("allowMultipleInstances"); v && v->is_bool()) {
        res.settings.allow_multiple_instances = v->as_bool();
    }

    if (const JsonValue* ws = root.find("lastWindowSize"); ws && ws->is_object()) {
        if (const JsonValue* m = ws->find("maximized"); m && m->is_bool()) {
            res.settings.last_window_size.maximized = m->as_bool();
        }
        int w = res.settings.last_window_size.width;
        if (parse_int_clamped(ws->find("width"), 320, 16384, w)) {
            res.settings.last_window_size.width = w;
        }
        int h = res.settings.last_window_size.height;
        if (parse_int_clamped(ws->find("height"), 240, 16384, h)) {
            res.settings.last_window_size.height = h;
        }
    }

    if (const JsonValue* fav = root.find("favoriteNodes"); fav && fav->is_array()) {
        res.favorite_nodes_present = true;
        res.settings.favorite_nodes.clear();
        res.settings.favorite_nodes.reserve(fav->as_array().size());
        std::unordered_set<std::string> seen;
        for (const JsonValue& item : fav->as_array()) {
            if (item.is_string() && !item.as_string().empty() && seen.insert(item.as_string()).second) {
                res.settings.favorite_nodes.push_back(item.as_string());
            }
        }
    }

    if (const JsonValue* st = root.find("storage"); st && st->is_object()) {
        res.settings.storage = *st;
    } else {
        res.settings.storage = JsonValue::make_object();
    }

    res.settings.unknown_extras = JsonValue::make_object();
    for (const auto& [k, v] : root.as_object()) {
        if (is_known_settings_key(k)) {
            continue;
        }
        // Stock integratedPythonOnly migration (src/common/settings/migration.ts:71-76).
        if (k == "useSystemPython" || k == "systemPythonLocation") {
            res.migrated = true;
            continue;
        }
        res.settings.unknown_extras.set(k, v);
    }

    res.ok = true;
    return res;
}

JsonValue settings_to_json(const ChainnerSettings& settings) {
    JsonValue obj = JsonValue::make_object();
    obj.set("theme", normalize_theme_id(settings.theme));
    obj.set("language", normalize_language_code(settings.language));
    obj.set("checkForUpdatesOnStartup", settings.check_for_updates_on_startup);
    obj.set("startupTemplate", settings.startup_template);
    obj.set("animateChain", settings.animate_chain);
    obj.set("snapToGrid", settings.snap_to_grid);
    obj.set("snapToGridAmount", std::clamp(settings.snap_to_grid_amount, 1, 45));
    obj.set("viewportExportPadding", std::clamp(settings.viewport_export_padding, 0, 100));
    obj.set("showMinimap", settings.show_minimap);
    obj.set("imagePreviewBackground", normalize_preview_background(settings.image_preview_background));
    obj.set("experimentalFeatures", settings.experimental_features);
    obj.set("hardwareAcceleration", settings.hardware_acceleration);
    obj.set("allowMultipleInstances", settings.allow_multiple_instances);

    JsonValue win = JsonValue::make_object();
    win.set("maximized", settings.last_window_size.maximized);
    win.set("width", settings.last_window_size.width);
    win.set("height", settings.last_window_size.height);
    obj.set("lastWindowSize", std::move(win));

    JsonValue favs = JsonValue::make_array();
    favs.as_array().reserve(settings.favorite_nodes.size());
    for (const auto& id : settings.favorite_nodes) {
        favs.as_array().emplace_back(id);
    }
    obj.set("favoriteNodes", std::move(favs));

    obj.set("packageSettings", merged_package_settings(settings.package_settings, settings.package_settings_unread));
    obj.set(
        "storage",
        settings.storage.is_object() ? settings.storage : JsonValue::make_object()
    );

    if (settings.unknown_extras.is_object()) {
        for (const auto& [k, v] : settings.unknown_extras.as_object()) {
            if (!is_known_settings_key(k) && k != "useSystemPython" && k != "systemPythonLocation") {
                obj.set(k, v);
            }
        }
    }
    return obj;
}

std::string stringify_json_pretty(const JsonValue& value, int indent_spaces) {
    std::string out;
    out.reserve(512);
    append_pretty_json(value, indent_spaces, 0, out);
    return out;
}

SettingsWriteResult write_isolated_settings_file(
    const std::filesystem::path& path,
    const ChainnerSettings& settings
) {
    SettingsWriteResult res;
    if (path.empty()) {
        res.ok = false;
        res.error = "Isolated settings path is not configured.";
        return res;
    }

    std::string pkg_err;
    if (settings.package_settings.is_object()
        && !validate_package_settings_object(settings.package_settings, path, pkg_err)) {
        res.ok = false;
        res.error = std::move(pkg_err);
        return res;
    }

    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            res.ok = false;
            res.error = "Unable to create directory for settings '" + path_to_utf8(path) + "': " + ec.message();
            return res;
        }
    }

    const JsonValue root = settings_to_json(settings);
    const std::string content = stringify_json_pretty(root, 4);
    const std::span<const uint8_t> bytes(
        reinterpret_cast<const uint8_t*>(content.data()),
        content.size()
    );

    try {
        res.wrote_bytes = cn::files::write_atomic(path, bytes, /*durable=*/true);
        res.ok = true;
    } catch (const cn::files::FileError& ex) {
        res.ok = false;
        res.error = "Unable to save settings '" + path_to_utf8(path) + "': " + ex.what();
    } catch (const std::exception& ex) {
        res.ok = false;
        res.error = "Unable to save settings '" + path_to_utf8(path) + "': " + ex.what();
    }
    return res;
}

uint64_t SettingsObserverRegistry::subscribe(Callback cb) {
    if (!cb) return 0;
    const uint64_t tok = next_token_++;
    entries_.push_back(Entry{tok, std::move(cb)});
    return tok;
}

void SettingsObserverRegistry::unsubscribe(uint64_t token) {
    if (token == 0) return;
    entries_.erase(
        std::remove_if(
            entries_.begin(),
            entries_.end(),
            [token](const Entry& e) noexcept { return e.token == token; }
        ),
        entries_.end()
    );
}

void SettingsObserverRegistry::notify(
    uint64_t revision,
    const ChainnerSettings& settings,
    const ThemePalette& theme,
    const AdvancedRestartStatus& advanced_restart
) const {
    if (entries_.empty()) return;
    // Snapshot callbacks so an observer may safely subscribe/unsubscribe during notification.
    const std::vector<Entry> snapshot = entries_;
    SettingsUpdateEvent ev{};
    ev.revision = revision;
    ev.settings = &settings;
    ev.theme = &theme;
    ev.advanced_restart = advanced_restart;
    for (const auto& entry : snapshot) {
        if (entry.callback) {
            entry.callback(ev);
        }
    }
}

void SettingsObserverRegistry::clear() {
    entries_.clear();
}

} // namespace cn::app
