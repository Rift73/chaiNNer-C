#include "explain.hpp"

#include "core/json.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace cn::app::navi {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

std::string number_text(double value) {
    if (std::isnan(value)) return "NaN";
    if (value == inf) return "Infinity";
    if (value == -inf) return "-Infinity";
    return format_js_number(value);
}

std::string explain_number(const Type& value) {
    const auto& r = value->range;
    if (value.kind() == Kind::Number) return "a number";
    if (value.kind() == Kind::NumberLiteral) return "the number " + number_text(r.min);

    const std::string kind = value.kind() == Kind::IntInterval ? "an integer" : "a number";
    if (r.min == -inf && r.max == inf) return kind;
    if (r.min == -inf) return kind + " that is at most " + number_text(r.max);
    if (r.max == inf) return kind + " that is at least " + number_text(r.min);
    return kind + " between " + number_text(r.min) + " and " + number_text(r.max);
}

bool unbounded_positive_int(const Type& value) {
    return value.kind() == Kind::IntInterval && value->range.min == 1 && value->range.max == inf;
}

std::optional<std::string> explain_instance(const Type& value, ExplainOptions options) {
    const auto& name = value->descriptor->name;
    if (name == "Image") {
        const auto width = field(value, "width");
        const auto height = field(value, "height");
        const auto channels = field(value, "channels");
        if (width && height && channels && unbounded_positive_int(*width) && unbounded_positive_int(*height)) {
            if (unbounded_positive_int(*channels)) {
                return options.detailed ? "an image of any size and any colorspace" : "an image";
            }
            auto text = format_channel_number(*channels, "image");
            if (text && options.detailed) *text += " of any size";
            return text;
        }
    } else if (name == "Color") {
        if (const auto channels = field(value, "channels")) {
            if (unbounded_positive_int(*channels)) {
                return options.detailed ? "a color of any colorspace" : "a color";
            }
            return format_channel_number(*channels, "color");
        }
    } else if (name == "Directory") {
        if (const auto path = field(value, "path"); path && path->kind() == Kind::String) {
            return "a directory path";
        }
    } else if (name == "Seed") {
        return "a seed (for randomness)";
    }
    return std::nullopt;
}

unsigned channel_mask(const Type& value) {
    if (value.kind() == Kind::NumberLiteral) {
        const double n = value->range.min;
        if (n == 1) return 1;
        if (n == 3) return 2;
        if (n == 4) return 4;
    }
    // The only consecutive pair of known channel counts.
    if (value.kind() == Kind::IntInterval && value->range.min == 3 && value->range.max == 4) return 2 | 4;
    return 0;
}

void append_alternative(std::string& list, std::string_view value) {
    if (!list.empty()) list += " | ";
    list += value;
}

bool two_integers(const Type& value) {
    return value.kind() == Kind::IntInterval && value->range.min + 1 == value->range.max;
}

std::string pretty_union(const Type& value, bool omit_default_fields) {
    std::string literals;
    std::string other;
    for (const auto& item : value->items) {
        if (item.kind() == Kind::NumberLiteral && std::isfinite(item->range.min)) {
            append_alternative(literals, number_text(item->range.min));
        } else if (two_integers(item)) {
            append_alternative(literals, number_text(item->range.min));
            append_alternative(literals, number_text(item->range.max));
        } else {
            append_alternative(other, pretty_print_type(item, omit_default_fields));
        }
    }
    if (!other.empty()) append_alternative(literals, other);
    if (literals == "false | true") return "bool";
    return literals;
}

std::string pretty_instance(const Type& value, bool omit_default_fields) {
    const auto& descriptor = *value->descriptor;
    std::string fields;
    for (size_t i = 0; i < value->items.size(); ++i) {
        const auto& field = descriptor.fields[i];
        const auto& field_type = value->items[i];
        if (omit_default_fields && equal(field_type, field.type)) continue;
        if (!fields.empty()) fields += ", ";
        fields += field.name + ": " + pretty_print_type(field_type, omit_default_fields);
    }
    if (fields.empty()) return descriptor.name;
    return descriptor.name + " { " + fields + " }";
}

} // namespace

std::optional<std::string> format_channel_number(const Type& channels, std::string_view subject) {
    unsigned modes = 0;
    if (channels.kind() == Kind::Union) {
        for (const auto& item : channels->items) {
            const unsigned mode = channel_mask(item);
            if (!mode) return std::nullopt;
            modes |= mode;
        }
    } else {
        modes = channel_mask(channels);
    }
    if (!modes) return std::nullopt;

    constexpr std::array names{std::string_view("grayscale"), std::string_view("RGB"), std::string_view("RGBA")};
    std::vector<std::string_view> accepted;
    for (size_t i = 0; i < names.size(); ++i) {
        if (modes & (1u << i)) accepted.push_back(names[i]);
    }

    std::string result = accepted.front() == "grayscale" ? "a " : "an ";
    result += accepted.front();
    if (accepted.size() == 3) {
        result += ", ";
        result += accepted[1];
    }
    if (accepted.size() >= 2) {
        result += " or ";
        result += accepted.back();
    }
    result += ' ';
    result += subject;
    return result;
}

std::optional<std::string> explain_type(const Type& value, ExplainOptions options) {
    if (is_numeric(value)) return explain_number(value);
    switch (value.kind()) {
    case Kind::Any: return "any value";
    case Kind::Never: return "no value";
    case Kind::String: return "a string";
    case Kind::StringLiteral: return "the string " + type_id(value);
    case Kind::ExceptStrings:
        if (value->strings.size() == 1 && value->strings.front().empty()) return "a non-empty string";
        return std::nullopt;
    case Kind::Instance: return explain_instance(value, options);
    case Kind::Union: {
        std::vector<std::string> known;
        bool has_unknown = false;
        for (const auto& item : value->items) {
            if (auto text = explain_type(item, options)) {
                known.push_back(std::move(*text));
            } else {
                if (options.strict_union) return std::nullopt;
                has_unknown = true;
            }
        }
        if (known.empty()) return std::nullopt;
        if (has_unknown) known.push_back("some other value");
        std::string sentence = known.front();
        for (size_t i = 1; i < known.size(); ++i) {
            if (i + 1 < known.size()) sentence += ", ";
            else sentence += known.size() == 2 ? " or " : ", or ";
            sentence += known[i];
        }
        return sentence;
    }
    default: return std::nullopt;
    }
}

std::string pretty_print_type(const Type& value, bool omit_default_fields) {
    const auto& r = value->range;
    switch (value.kind()) {
    case Kind::IntInterval:
        if (r.max == inf && r.min == -inf) return "int";
        if (r.max == inf && r.min == 0) return "uint";
        if (two_integers(value)) return number_text(r.min) + " | " + number_text(r.max);
        return type_id(value);
    case Kind::Instance: return pretty_instance(value, omit_default_fields);
    case Kind::Union: return pretty_union(value, omit_default_fields);
    case Kind::ExceptStrings: {
        std::string exclusions;
        for (const auto& text : value->strings) append_alternative(exclusions, JsonValue(text).stringify_js());
        return "not(" + exclusions + ")";
    }
    case Kind::ExceptStructs: {
        std::string exclusions;
        for (const auto& instance : value->items) append_alternative(exclusions, instance->descriptor->name);
        return "not(" + exclusions + ")";
    }
    default: return type_id(value);
    }
}

} // namespace cn::app::navi
