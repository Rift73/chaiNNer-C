#pragma once

#include <limits>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

struct InputSchema;

struct NumberDraftRules {
    double min = -std::numeric_limits<double>::infinity();
    double max = std::numeric_limits<double>::infinity();
    double default_value = 0.0;
    double controls_step = 1.0;
    int precision = 0;
    bool hide_trailing_zeros = true;
    bool allow_clear = false;
};

struct NumberDraftValue {
    enum class Kind { Invalid, Clear, Number };
    Kind kind = Kind::Invalid;
    double value = 0.0;
};

NumberDraftRules number_draft_rules(const InputSchema& input) noexcept;
NumberDraftValue read_number_draft(const NumberDraftRules& rules, std::string_view draft) noexcept;
std::optional<double> normalize_number_draft(const NumberDraftRules& rules, double value) noexcept;
std::string format_number_draft(const NumberDraftRules& rules, double value);
std::string step_number_draft(const NumberDraftRules& rules, std::string_view draft, double steps);
std::optional<std::string> cast_invalid_number_on_blur(const NumberDraftRules& rules, std::string_view draft);

bool is_number_draft_character(char32_t character) noexcept;
bool is_blank_number_draft(std::string_view draft) noexcept;
std::optional<double> parse_number_prefix(std::string_view draft) noexcept;

// Supports decimal literals and common calculator expressions entered in a number field.
// If an expression has no numeric result, try the same leading decimal as JavaScript parseFloat.
std::optional<double> parse_number_draft(const InputSchema& input, std::string_view draft) noexcept;
std::optional<double> parse_pasted_number(const InputSchema& input, std::string_view text) noexcept;

} // namespace cn::app
