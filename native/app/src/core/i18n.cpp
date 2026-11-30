#include "core/i18n.hpp"

#include "core/json.hpp"
#include "core/settings.hpp"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <system_error>

namespace cn::app {
namespace {

constexpr std::uintmax_t kMaxLocaleFileBytes = 4u * 1024u * 1024u;
constexpr int kMaxFlattenDepth = 16;

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool has_english_locale_file(const std::filesystem::path& dir) {
    if (dir.empty()) {
        return false;
    }
    std::error_code ec;
    const auto en_file = dir / "en" / "translation.json";
    return std::filesystem::is_regular_file(en_file, ec) && !ec;
}

void flatten_locale_json(
    const JsonValue& node,
    const std::string& prefix,
    int depth,
    std::unordered_map<std::string, std::string>& out
) {
    if (depth > kMaxFlattenDepth) {
        return;
    }
    if (node.is_string()) {
        if (!prefix.empty() && !node.as_string().empty()) {
            out[prefix] = node.as_string();
        }
        return;
    }
    if (!node.is_object()) {
        return;
    }
    for (const auto& [k, v] : node.as_object()) {
        if (k.empty()) {
            continue;
        }
        std::string next_key;
        next_key.reserve(prefix.size() + 1u + k.size());
        if (!prefix.empty()) {
            next_key.append(prefix);
            next_key.push_back('.');
        }
        next_key.append(k);
        flatten_locale_json(v, next_key, depth + 1, out);
    }
}

} // namespace

std::filesystem::path resolve_locales_root_dir(const std::filesystem::path& exe_dir) {
    if (exe_dir.empty()) {
        return {};
    }

    // 1. Packaged release bundle layout beside the executable.
    const auto staged_res = exe_dir / "resources" / "locales";
    if (has_english_locale_file(staged_res)) {
        return staged_res;
    }

    const auto flat_locales = exe_dir / "locales";
    if (has_english_locale_file(flat_locales)) {
        return flat_locales;
    }

    // 2. Bounded checkout walk-up (e.g. native/build-app -> repo/src/common/locales).
    std::filesystem::path cur = exe_dir;
    for (int depth = 0; depth < 6; ++depth) {
        const auto candidate = cur / "src" / "common" / "locales";
        if (has_english_locale_file(candidate)) {
            return candidate;
        }
        const auto parent = cur.parent_path();
        if (parent.empty() || parent == cur) {
            break;
        }
        cur = parent;
    }

    return {};
}

std::filesystem::path locale_json_path(
    const std::filesystem::path& locales_root,
    std::string_view language_code
) {
    if (locales_root.empty()) {
        return {};
    }
    const std::string norm = normalize_language_code(language_code);
    if (norm == "en") {
        return locales_root / "en" / "translation.json";
    }
    return locales_root / (norm + ".json");
}

LocaleLoadResult load_locale_bundle_file(
    const std::filesystem::path& locales_root,
    std::string_view language_code
) {
    LocaleLoadResult res;
    res.language = normalize_language_code(language_code);
    res.path = locale_json_path(locales_root, res.language);

    if (res.path.empty()) {
        res.missing = true;
        res.error = "Locales directory is not available.";
        return res;
    }

    std::error_code ec;
    const bool exists = std::filesystem::exists(res.path, ec);
    if (ec) {
        res.error = "Unable to inspect locale file '" + path_to_utf8(res.path) + "': " + ec.message();
        return res;
    }
    if (!exists) {
        res.missing = true;
        res.error = "Locale file not found: " + path_to_utf8(res.path);
        return res;
    }
    if (!std::filesystem::is_regular_file(res.path, ec) || ec) {
        res.error = "Locale path is not a regular file: " + path_to_utf8(res.path);
        return res;
    }
    const std::uintmax_t file_size = std::filesystem::file_size(res.path, ec);
    if (!ec && file_size > kMaxLocaleFileBytes) {
        res.error = "Locale file exceeds size limit: " + path_to_utf8(res.path);
        return res;
    }

    std::ifstream file(res.path, std::ios::binary);
    if (!file) {
        res.error = "Unable to open locale file: " + path_to_utf8(res.path);
        return res;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.bad()) {
        res.error = "Failed reading locale file: " + path_to_utf8(res.path);
        return res;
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
        res.error = "Invalid locale JSON (" + path_to_utf8(res.path) + "): " + parsed.error;
        return res;
    }
    if (!parsed.value.is_object()) {
        res.error = "Locale JSON root must be an object: " + path_to_utf8(res.path);
        return res;
    }

    auto bundle = std::make_shared<LocaleBundle>();
    bundle->language = res.language;
    bundle->source_path = res.path;
    flatten_locale_json(parsed.value, {}, 0, bundle->entries);

    res.ok = true;
    res.bundle = std::move(bundle);
    return res;
}

void I18nTranslator::set_active_language(
    std::string language_code,
    std::shared_ptr<const LocaleBundle> active_bundle
) {
    language_ = normalize_language_code(language_code);
    if (language_ == "en") {
        if (active_bundle) {
            english_fallback_ = std::move(active_bundle);
        }
        active_bundle_.reset();
    } else {
        active_bundle_ = std::move(active_bundle);
    }
}

std::string I18nTranslator::translate(
    std::string_view key,
    std::string_view fallback
) const {
    if (language_ != "en" && active_bundle_) {
        if (const std::string* hit = active_bundle_->find(key)) {
            return *hit;
        }
    }
    if (english_fallback_) {
        if (const std::string* hit = english_fallback_->find(key)) {
            return *hit;
        }
    }
    if (!fallback.empty()) {
        return std::string(fallback);
    }
    return std::string(key);
}

std::string I18nTranslator::translate_format(
    std::string_view key,
    std::string_view fallback,
    std::initializer_list<std::pair<std::string_view, std::string_view>> vars
) const {
    std::string result = translate(key, fallback);
    for (const auto& [name, value] : vars) {
        if (name.empty()) {
            continue;
        }
        std::string needle;
        needle.reserve(name.size() + 4u);
        needle.append("{{");
        needle.append(name);
        needle.append("}}");
        size_t pos = 0;
        while ((pos = result.find(needle, pos)) != std::string::npos) {
            result.replace(pos, needle.size(), value.data(), value.size());
            pos += value.size();
        }
    }
    return result;
}

std::string menu_label(std::string_view text, std::string_view english, std::string& taken) {
    const auto upper = [](char ch) noexcept {
        return ch >= 'a' && ch <= 'z' ? static_cast<char>(ch - 'a' + 'A') : ch;
    };
    const auto is_key = [](char ch) noexcept {
        return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9');
    };
    std::string plain;
    char english_key = 0;
    for (size_t i = 0; i < english.size(); ++i) {
        char ch = english[i];
        if (ch == '&' && i + 1u < english.size()) {
            ch = english[++i];
            if (ch != '&' && english_key == 0 && is_key(ch)) english_key = upper(ch);
        }
        plain.push_back(ch);
    }
    if (text == plain) {
        if (english_key != 0) taken.push_back(english_key);
        return std::string(english);
    }

    // Only ASCII letters and digits are access keys: the menu bar matches them by virtual key, which every
    // keyboard layout gives for the same physical keys. UTF-8 never uses ASCII bytes inside a multi-byte
    // character, so marking one never splits a character.
    const auto free = [&](char ch) { return taken.find(upper(ch)) == std::string::npos; };
    size_t mark = std::string::npos;
    if (english_key != 0) {
        for (size_t i = 0; i < text.size() && mark == std::string::npos; ++i) {
            if (upper(text[i]) == english_key && free(text[i])) mark = i;
        }
        for (size_t i = 0; i < text.size() && mark == std::string::npos; ++i) {
            if (is_key(text[i]) && free(text[i])) mark = i;
        }
    }
    std::string out;
    out.reserve(text.size() + 8u);
    for (size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (i == mark) out.push_back('&');
        if (ch == '&') out.append("&&");
        else if (ch == '\t' || ch == '\r' || ch == '\n') out.push_back(' ');
        else out.push_back(ch);
    }
    if (mark != std::string::npos) {
        taken.push_back(upper(text[mark]));
        return out;
    }
    if (english_key == 0) return out;
    // A label without a usable letter (Chinese, Japanese, Korean, Cyrillic, ...) gets the Windows form
    // "Label(&F)" with the English key, or the first free letter when another item already has it.
    char key = english_key;
    for (char ch = 'A'; !free(key) && ch <= 'Z'; ++ch) key = ch;
    if (!free(key)) return out;
    taken.push_back(key);
    out.append("(&");
    out.push_back(key);
    out.push_back(')');
    return out;
}

std::string translate_menu_label(
    const I18nTranslator& translator,
    std::string_view key,
    std::string_view english,
    std::string& taken
) {
    std::string plain;
    for (size_t i = 0; i < english.size(); ++i) {
        if (english[i] == '&' && i + 1u < english.size()) ++i;
        plain.push_back(english[i]);
    }
    return menu_label(translator.translate(key, plain), english, taken);
}

} // namespace cn::app
