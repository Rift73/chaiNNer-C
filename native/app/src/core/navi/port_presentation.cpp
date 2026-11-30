#include "port_presentation.hpp"

#include "core/connection_types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cn::app::navi {
namespace {

std::string_view struct_name(const Type& value) {
    return value.kind() == Kind::Instance ? std::string_view(value->descriptor->name) : std::string_view{};
}

uint32_t domains(const Type& value) {
    if (value.kind() == Kind::Never) return kTypeUnknown;
    if (is_numeric(value)) return kTypeNumber;
    if (is_string(value)) return kTypeString;
    if (value.kind() == Kind::Instance) return detail::port_type_mask_for_name(struct_name(value));
    if (value.kind() == Kind::Union) {
        uint32_t mask = kTypeUnknown;
        for (const auto& item : value->items) mask |= domains(item);
        return mask;
    }
    return kTypeAny;
}

bool contains(const Type& type, double value) {
    if (type.kind() != Kind::Union) return contains_number(type, value);
    return std::ranges::any_of(type->items, [value](const Type& item) { return contains_number(item, value); });
}

uint8_t channels(const Type& type) {
    const auto value = field(type, "channels");
    if (!value) return kChannelsAny;
    if (value->kind() == Kind::IntInterval && (*value)->range.min <= 1 &&
        (*value)->range.max == std::numeric_limits<double>::infinity()) {
        return kChannelsAny;
    }

    uint8_t mask = kChannelsNone;
    for (int n = 1; n <= 4; ++n) {
        if (contains(*value, n)) mask |= channel_count_to_mask(n);
    }
    static const Type other = int_interval(5, std::numeric_limits<double>::infinity());
    if (intersect(*value, other).kind() != Kind::Never) mask |= kChannelOther;
    return mask;
}

const Type* struct_member(const Type& value, std::string_view name) {
    if (struct_name(value) == name) return &value;
    if (value.kind() != Kind::Union) return nullptr;
    const auto found = std::ranges::find_if(value->items, [name](const Type& item) { return struct_name(item) == name; });
    return found != value->items.end() ? &*found : nullptr;
}

bool is_null_instance(const Type& value, const Type& null_type) {
    return value.kind() == Kind::Instance && value->descriptor == null_type->descriptor;
}

} // namespace

void project_port_presentation(ConnectionType& output, const Type& value, const Type& null_type) {
    output.unavailable = is_null_instance(value, null_type);
    // The legacy port flag denotes an explicit unavailable alternative. Any
    // remains an unclassified value for callers that still use those flags.
    output.nullable = output.unavailable || (value.kind() == Kind::Union &&
        std::ranges::any_of(value->items, [&](const Type& item) { return is_null_instance(item, null_type); }));
    output.image_channels = kChannelsAny;
    output.color_channels = kChannelsAny;
    output.literal = std::monostate{};

    if (value.kind() == Kind::Any) {
        output.domains = kTypeAny;
        return;
    }
    const Type present = output.nullable ? without(value, null_type) : value;
    output.domains = domains(present);

    if (const auto* image = struct_member(present, "Image")) output.image_channels = channels(*image);
    if (const auto* color = struct_member(present, "Color")) output.color_channels = channels(*color);
    if (present.kind() == Kind::NumberLiteral) output.literal = present->range.min;
    else if (present.kind() == Kind::StringLiteral) output.literal = std::make_shared<const std::string>(present->text);
    else if (struct_name(present) == "true") output.literal = true;
    else if (struct_name(present) == "false") output.literal = false;
    else if (struct_name(present) == "Directory") {
        if (const auto path = field(present, "path"); path && path->kind() == Kind::StringLiteral) {
            output.literal = std::make_shared<const std::string>((*path)->text);
        }
    }
}

std::optional<double> finite_number(const Type& value) noexcept {
    if (value.kind() == Kind::NumberLiteral && std::isfinite(value->range.min)) return value->range.min;
    return std::nullopt;
}

} // namespace cn::app::navi
