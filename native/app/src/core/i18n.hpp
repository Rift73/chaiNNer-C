#pragma once

#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace cn::app {

// Immutable flattened translation dictionary loaded lazily from ONE stock locale JSON file
// (en/translation.json or <lang>.json matching src/common/i18n.ts).
struct LocaleBundle {
    std::string language = "en";
    std::filesystem::path source_path;
    std::unordered_map<std::string, std::string> entries;

    const std::string* find(std::string_view key) const noexcept {
        if (entries.empty() || key.empty()) {
            return nullptr;
        }
        const auto it = entries.find(std::string(key));
        if (it == entries.end() || it->second.empty()) {
            return nullptr;
        }
        return &it->second;
    }
};

struct LocaleLoadResult {
    bool ok = false;
    bool missing = false;
    std::string language = "en";
    std::filesystem::path path;
    std::shared_ptr<const LocaleBundle> bundle;
    std::string error;
};

// Resolves the isolated locales root directory strictly relative to `exe_dir`
// (packaged <exe_dir>/resources/locales, <exe_dir>/locales, or Experimental checkout
// <ancestor>/src/common/locales containing en/translation.json). Never probes external repos.
std::filesystem::path resolve_locales_root_dir(const std::filesystem::path& exe_dir);

// Maps normalized stock language code to its JSON file inside `locales_root`:
//   - "en" -> <locales_root>/en/translation.json
//   - "<lang>" -> <locales_root>/<lang>.json
std::filesystem::path locale_json_path(
    const std::filesystem::path& locales_root,
    std::string_view language_code
);

// Lazily reads & parses ONLY the single requested stock locale JSON file (bounded size,
// UTF-8 BOM tolerant). Intended to run off the UI thread via FileWorker.
LocaleLoadResult load_locale_bundle_file(
    const std::filesystem::path& locales_root,
    std::string_view language_code
);

// Lightweight translator holding only the English fallback bundle (loaded lazily once) and
// at most one active non-English language bundle (never loading all 15 languages into memory).
// Thread-safe to share via std::shared_ptr<const I18nTranslator> or value snapshot.
class I18nTranslator {
public:
    I18nTranslator() = default;

    const std::string& language() const noexcept { return language_; }
    bool has_english_fallback() const noexcept { return english_fallback_ != nullptr; }
    bool has_active_bundle() const noexcept { return active_bundle_ != nullptr; }

    void set_english_fallback(std::shared_ptr<const LocaleBundle> english_bundle) noexcept {
        english_fallback_ = std::move(english_bundle);
    }

    void set_active_language(
        std::string language_code,
        std::shared_ptr<const LocaleBundle> active_bundle
    );

    // Recovers cleanly to stock English fallback while preserving requested language state
    // or resetting active non-English bundle when a locale file is unavailable/invalid.
    void reset_to_english_fallback() noexcept {
        active_bundle_.reset();
    }

    // Lookup order matching stock i18next:
    //   1) active language bundle (when language != "en")
    //   2) stock English translation.json bundle
    //   3) caller-supplied English fallback string (when non-empty)
    //   4) raw dotted key
    std::string translate(
        std::string_view key,
        std::string_view fallback = {}
    ) const;

    // Translates key and substitutes i18next-style `{{name}}` placeholders.
    std::string translate_format(
        std::string_view key,
        std::string_view fallback,
        std::initializer_list<std::pair<std::string_view, std::string_view>> vars
    ) const;

private:
    std::string language_ = "en";
    std::shared_ptr<const LocaleBundle> english_fallback_;
    std::shared_ptr<const LocaleBundle> active_bundle_;
};

// Win32 menu label for `text`, the translation of `english` (an English label whose access key is marked
// with '&', as "Save &As..."). Text equal to the English one keeps the English label. Otherwise '&' in the
// text is doubled and the access key is, in order: the English key's letter where the text has it, the
// first ASCII letter or digit of the text, or an appended "(&F)" with the English key (the Windows form for
// labels without such a letter). `taken` holds the upper-case keys already used in the same menu; the
// chosen key is added to it. An English label without an access key gives a text without one.
std::string menu_label(std::string_view text, std::string_view english, std::string& taken);

// `menu_label` of the translation of `key`, with `english` without its '&' markers as the fallback text.
std::string translate_menu_label(
    const I18nTranslator& translator,
    std::string_view key,
    std::string_view english,
    std::string& taken
);

} // namespace cn::app
