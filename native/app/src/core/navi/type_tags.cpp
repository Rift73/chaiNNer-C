#include "type_tags.hpp"

#include "core/json.hpp"
#include "evaluate.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <span>
#include <utility>

namespace cn::app::navi {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr std::size_t max_number_literals = 4;

struct NumberRange {
    Range bounds;
    bool integer;
};

std::optional<NumberRange> simplified_range(const Type& type) {
    const auto& r = type->range;
    switch (type.kind()) {
    case Kind::IntInterval: return NumberRange{r, true};
    case Kind::Interval: return NumberRange{r, false};
    case Kind::NonIntInterval: {
        const bool open = !std::isfinite(r.min) || !std::isfinite(r.max);
        return NumberRange{{r.min, r.max, open, open}, false};
    }
    case Kind::Union: {
        double min = inf;
        double max = -inf;
        for (const auto& item : type->items) {
            if (!is_numeric(item) || item.kind() == Kind::Number || std::isnan(item->range.min)) {
                return std::nullopt;
            }
            min = std::min(min, item->range.min);
            max = std::max(max, item->range.max);
        }
        if (min < max) return NumberRange{{min, max}, is_subset(type, int_interval(-inf, inf))};
        return std::nullopt;
    }
    default: return std::nullopt;
    }
}

std::optional<std::vector<double>> numeric_literals(const Type& type) {
    const std::span<const Type> items = type.kind() == Kind::Union ? std::span(type->items)
                                                                  : std::span(&type, 1);
    std::vector<double> numbers;
    for (const auto& item : items) {
        const auto& r = item->range;
        if (item.kind() == Kind::NumberLiteral) {
            if (std::ranges::none_of(numbers, [&](double n) {
                    return r.min == n || (std::isnan(r.min) && std::isnan(n));
                })) {
                numbers.push_back(r.min);
                if (numbers.size() > max_number_literals) return std::nullopt;
            }
        } else if (item.kind() == Kind::IntInterval) {
            if (r.max - r.min + 1 > static_cast<double>(max_number_literals - numbers.size())) {
                return std::nullopt;
            }
            for (double n = r.min; n <= r.max;) {
                numbers.push_back(n);
                if (n == r.max) break;
                n = n + 1 == n ? std::nextafter(n, inf) : n + 1;
            }
        } else {
            return std::nullopt;
        }
    }
    std::ranges::sort(numbers, [](double a, double b) {
        if (std::isnan(b)) return !std::isnan(a);
        return a < b;
    });
    return numbers;
}

std::string exact_number(double value) {
    if (std::isnan(value)) return "nan";
    if (value == inf) return "inf";
    if (value == -inf) return "-inf";
    return format_js_number(value);
}

std::string compact_number(double value) {
    if (!std::isfinite(value) || std::trunc(value) == value) return exact_number(value);
    const int digits = std::max(static_cast<int>(std::ceil(std::log10(std::abs(value)))) + 2, 5);
    if (digits < 18) {
        const std::string text = format_js_exponential(value, digits);
        std::from_chars(text.data(), text.data() + text.size(), value);
    }
    return exact_number(value);
}

std::string range_tooltip(const NumberRange& range) {
    const auto& r = range.bounds;
    const std::string kind = range.integer ? "an integer" : "a number";
    if (r.min == -inf) return kind + " that is at most " + exact_number(r.max);
    if (r.max == inf) return kind + " that is at least " + exact_number(r.min);
    return kind + " between " + exact_number(r.min) + " and " + exact_number(r.max);
}

std::optional<TypeTag> number_range_tag(const NumberRange& range) {
    const auto& r = range.bounds;
    std::string label = range.integer ? "int " : "";
    if (std::isfinite(r.min) && std::isfinite(r.max)) {
        label += compact_number(r.min) + ".." + compact_number(r.max);
    } else if (std::isfinite(r.min) && r.max == inf) {
        label += (r.open_min && !range.integer ? "> " : "\u2265 ") + compact_number(r.min);
    } else if (r.min == -inf && std::isfinite(r.max)) {
        label += (r.open_max && !range.integer ? "< " : "\u2264 ") + compact_number(r.max);
    } else {
        return std::nullopt;
    }
    return TypeTag{TypeTag::Kind::Literal, std::move(label), range_tooltip(range)};
}

std::string_view struct_name(const Type& type) {
    return type.kind() == Kind::Instance ? std::string_view(type->descriptor->name) : std::string_view{};
}

std::optional<double> number_field(const Type& type, std::string_view name) {
    const auto value = field(type, name);
    if (value && value->kind() == Kind::NumberLiteral) return (*value)->range.min;
    return std::nullopt;
}

std::optional<std::string> string_field(const Type& type, std::string_view name) {
    const auto value = field(type, name);
    if (value && value->kind() == Kind::StringLiteral) return (*value)->text;
    return std::nullopt;
}

std::string_view color_mode(double channels) {
    if (channels == 1) return "Gray";
    if (channels == 3) return "RGB";
    if (channels == 4) return "RGBA";
    return {};
}

void add_color_mode(std::vector<TypeTag>& tags, std::optional<double> channels) {
    if (!channels) return;
    const auto mode = color_mode(*channels);
    if (!mode.empty()) tags.push_back({TypeTag::Kind::Literal, std::string(mode), {}});
}

std::vector<TypeTag> value_tags(const Type& type) {
    using TagKind = TypeTag::Kind;
    if (type.kind() == Kind::NumberLiteral) return {{TagKind::Literal, type_id(type), {}}};
    if (type.kind() == Kind::StringLiteral) return {{TagKind::String, type->text, type->text}};
    if (const auto values = numeric_literals(type)) {
        std::string text;
        for (const double value : *values) {
            if (!text.empty()) text += " | ";
            text += compact_number(value);
        }
        return {{TagKind::Literal, std::move(text), {}}};
    }
    if (const auto range = simplified_range(type)) {
        if (auto tag = number_range_tag(*range)) return {std::move(*tag)};
    }

    std::vector<TypeTag> tags;
    const auto name = struct_name(type);
    if (name == "Image" || name == "VideoClip") {
        const auto width = number_field(type, "width");
        const auto height = number_field(type, "height");
        if (width && height && (name == "Image" || (*width > 0 && *height > 0))) {
            tags.push_back({TagKind::Literal, exact_number(*width) + "x" + exact_number(*height), {}});
        }
    }
    if (name == "Image" || name == "Color") add_color_mode(tags, number_field(type, "channels"));
    if (name == "Directory") {
        if (const auto path = string_field(type, "path")) tags.push_back({TagKind::Path, *path, *path});
    }
    if (name == "true") tags.push_back({TagKind::Literal, "True", {}});
    if (name == "false") tags.push_back({TagKind::Literal, "False", {}});

    if (name == "PyTorchModel" || name == "NcnnNetwork" || name == "OnnxModel") {
        if (const auto scale = number_field(type, "scale")) {
            tags.push_back({TagKind::Literal, exact_number(*scale) + "x", {}});
        }
        const auto width = number_field(type, "scaleWidth");
        const auto height = number_field(type, "scaleHeight");
        if (width && height && *width == *height) {
            tags.push_back({TagKind::Literal, exact_number(*width) + "x", {}});
        }
        if (auto sub_type = string_field(type, "subType")) {
            tags.push_back({TagKind::Literal, std::move(*sub_type), {}});
        }
    }
    if (name == "VideoClip") {
        if (const auto fps = number_field(type, "fps"); fps && *fps > 0) {
            tags.push_back({TagKind::Literal, compact_number(*fps) + " fps", {}});
        }
        if (auto order = string_field(type, "fieldOrder")) tags.push_back({TagKind::Literal, std::move(*order), {}});
    }
    if (type.kind() == Kind::Union && type->items.size() == 2) {
        const auto& color = type->items[0];
        const auto& image = type->items[1];
        if (struct_name(color) == "Color" && struct_name(image) == "Image") {
            const auto channels = number_field(color, "channels");
            if (channels == number_field(image, "channels")) add_color_mode(tags, channels);
        }
    }
    return tags;
}

std::string sequence_bound(double value) {
    if (value == -inf) return "-Infinity";
    return format_js_number(value);
}

std::optional<TypeTag> sequence_tag(const Type& sequence) {
    using TagKind = TypeTag::Kind;
    const auto length = field(sequence, "length");
    if (!length || !is_numeric(*length)) return std::nullopt;
    if (length->kind() == Kind::NumberLiteral) {
        const auto count = type_id(*length);
        return TypeTag{TagKind::Literal, "[" + count + "]", "A sequence with exactly " + count + " elements."};
    }
    const auto range = simplified_range(*length);
    if (!range) return std::nullopt;
    const auto& r = range->bounds;
    if (r.min == 0 && r.max == inf) {
        return TypeTag{TagKind::Literal, "[?]", "A sequence with an unknown number of elements."};
    }
    const auto min = sequence_bound(r.min);
    if (r.max == inf) {
        return TypeTag{TagKind::Literal, "[\u2265" + min + "]", "A sequence with at least " + min + " elements."};
    }
    const auto max = sequence_bound(r.max);
    if (r.min == 0) {
        return TypeTag{TagKind::Literal, "[\u2264" + max + "]", "A sequence with at most " + max + " elements."};
    }
    return TypeTag{TagKind::Literal, "[" + min + ".." + max + "]",
                   "A sequence with between " + min + " and " + max + " elements."};
}

} // namespace

std::vector<TypeTag> type_tags(const Type& type, const std::optional<Type>& sequence, const Scope& scope) {
    auto tags = value_tags(scope.contains("null") ? without(type, resolve_type("null", scope)) : type);
    if (sequence) {
        if (auto tag = sequence_tag(*sequence)) tags.push_back(std::move(*tag));
    }
    return tags;
}

} // namespace cn::app::navi
