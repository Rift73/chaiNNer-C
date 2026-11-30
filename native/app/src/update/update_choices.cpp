#include "update/update_choices.hpp"

#include <string>

namespace cn::app::update {

bool checks_at_start(bool check_for_updates_on_startup, const BuildStamp& build) {
    return check_for_updates_on_startup && !is_development_build(build);
}

bool is_update_ignored(const ChainnerSettings& settings, const GitHubRelease& release) {
    const JsonValue* ignored = get_settings_storage_value(settings, kIgnoredUpdateKey);
    return ignored != nullptr && ignored->is_string() && ignored->as_string() == update_key(release);
}

void ignore_update(ChainnerSettings& settings, const GitHubRelease& release) {
    set_settings_storage_value(settings, std::string(kIgnoredUpdateKey), JsonValue(update_key(release)));
}

} // namespace cn::app::update
