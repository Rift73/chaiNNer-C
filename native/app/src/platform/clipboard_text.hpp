#pragma once

#include <windows.h>

#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

bool write_clipboard_text(HWND owner, std::wstring_view text) noexcept;
bool write_clipboard_utf8_text(HWND owner, std::string_view text);
std::optional<std::wstring> read_clipboard_text(HWND owner);
std::optional<std::string> read_clipboard_utf8_text(HWND owner);

} // namespace cn::app
