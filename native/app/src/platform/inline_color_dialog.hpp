#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "authoring/input_values.hpp"
#include "platform/inline_popup.hpp"

#include <cstdint>
#include <functional>
#include <string_view>

namespace cn::app {

class EditorShell;
class I18nTranslator;
struct ThemePalette;

bool is_inline_color_fade_window(HWND owner, HWND window) noexcept;

std::optional<MSG> edit_inline_color(
    HWND owner, HINSTANCE instance, uint64_t document, std::string_view node,
    const InputSchema& input, ColorValue initial,
    const QueryInlinePopupPlacement& placement, const std::function<bool(const ColorValue&)>& apply,
    EditorShell& shell, const I18nTranslator& translator, const ThemePalette& theme
);

} // namespace cn::app
