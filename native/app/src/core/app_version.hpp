#pragma once

#include <string_view>

// chaiNNer-C's product version: the header, About, system information and the update check read
// it. One definition: the macro joins both spellings at compile time.
#define CHAINNER_APP_VERSION "0.3.14"

namespace cn::app {

inline constexpr const char* kAppVersion = CHAINNER_APP_VERSION;
inline constexpr std::wstring_view kAppVersionLabel = L"v" CHAINNER_APP_VERSION;

} // namespace cn::app
