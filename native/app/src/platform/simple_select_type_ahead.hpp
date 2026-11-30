#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

// The closed Select and its open listbox each own a separate Blink-style session.
class SimpleSelectTypeAhead {
public:
    static bool accepts_character(wchar_t character) noexcept {
        if (character >= L' ' && character <= 0x7E) return true;
        if (character < 0xA0 || (character >= 0xD800 && character <= 0xDFFF)) return false;
        WORD traits = 0;
        return ::GetStringTypeW(CT_CTYPE1, &character, 1, &traits) && traits != 0 && !(traits & C1_CNTRL);
    }

    bool active(ULONGLONG now) const noexcept {
        return last_type_ && now >= *last_type_ && now - *last_type_ <= 1000u;
    }

    void reset() noexcept {
        last_type_.reset();
        buffer_.clear();
        repeating_character_ = L'\0';
    }

    // The callback returns the displayed label, or an empty string for disabled and group rows.
    template <typename LabelAt>
    std::optional<size_t> match(wchar_t character, ULONGLONG now, std::optional<size_t> selected_row,
                                size_t row_count, LabelAt label_at) {
        if (last_type_ && now < *last_type_) return {};
        if (!active(now)) reset();
        last_type_ = now;
        buffer_.push_back(character);

        const bool cycle = character == repeating_character_ || buffer_.size() == 1u;
        repeating_character_ = cycle ? character : L'\0';
        const auto prefix = cycle ? std::wstring_view(&character, 1u) : std::wstring_view(buffer_);
        if (row_count == 0u) return {};
        size_t row = (selected_row.value_or(0u) + (cycle ? 1u : 0u)) % row_count;
        for (size_t visited = 0; visited < row_count; ++visited) {
            const auto label = label_at(row);
            if (matches_prefix(label, prefix)) return row;
            row = (row + 1u) % row_count;
        }
        return {};
    }

private:
    static bool leading_space(wchar_t character) noexcept {
        if (character <= 0x7F) return character == L' ' || (character >= L'\t' && character <= L'\r');
        if (character == 0xA0) return true;
        WORD direction = 0;
        return ::GetStringTypeW(CT_CTYPE2, &character, 1, &direction) && direction == C2_WHITESPACE;
    }

    static bool matches_prefix(std::wstring_view label, std::wstring_view prefix) noexcept {
        while (!label.empty() && leading_space(label.front())) label.remove_prefix(1u);
        constexpr auto max_length = static_cast<size_t>(std::numeric_limits<int>::max());
        if (label.empty() || label.size() > max_length || prefix.size() > max_length) return false;
        return ::FindNLSStringEx(LOCALE_NAME_USER_DEFAULT,
            FIND_STARTSWITH | NORM_IGNORECASE | NORM_IGNORENONSPACE | NORM_LINGUISTIC_CASING,
            label.data(), static_cast<int>(label.size()), prefix.data(), static_cast<int>(prefix.size()),
            nullptr, nullptr, nullptr, 0) == 0;
    }

    std::optional<ULONGLONG> last_type_;
    std::wstring buffer_;
    wchar_t repeating_character_ = L'\0';
};

} // namespace cn::app
