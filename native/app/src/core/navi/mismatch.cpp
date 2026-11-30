#include "mismatch.hpp"

#include "explain.hpp"
#include "node_function.hpp"

#include <algorithm>
#include <utility>

namespace cn::app::navi {
namespace {

struct AssignmentTrace {
    Type assigned;
    Type expected;
    std::string_view field;
    std::unique_ptr<AssignmentTrace> inner;
};

std::optional<AssignmentTrace> trace_assignment(const Type& source, const Type& expected) {
    auto result = assign_port_type(source, expected);
    if (result.ok) return std::nullopt;

    AssignmentTrace trace{std::move(result.error_type), expected, {}, {}};
    const auto& assigned = trace.assigned;
    if (assigned.kind() == Kind::Instance && expected.kind() == Kind::Instance &&
        assigned->descriptor == expected->descriptor) {
        for (size_t i = 0; i < assigned->items.size(); ++i) {
            if (auto inner = trace_assignment(assigned->items[i], expected->items[i])) {
                trace.field = assigned->descriptor->fields[i].name;
                trace.inner = std::make_unique<AssignmentTrace>(std::move(*inner));
                break;
            }
        }
    }
    return trace;
}

void collect_short_type_names(const Type& value, std::vector<std::string>& names) {
    if (value.kind() == Kind::Never) return;
    if (value.kind() == Kind::Union) {
        for (const auto& item : value->items) collect_short_type_names(item, names);
        return;
    }

    std::string name;
    if (is_numeric(value)) name = "number";
    else if (is_string(value)) name = "string";
    else if (value.kind() == Kind::Instance) name = value->descriptor->name;
    else name = pretty_print_type(value);
    if (std::ranges::find(names, name) == names.end()) names.push_back(std::move(name));
}

std::string join_names(const std::vector<std::string>& names) {
    std::string text;
    for (const auto& name : names) {
        if (!text.empty()) text += " | ";
        text += name;
    }
    return text;
}

std::pair<std::string, std::string> type_comparison(const Type& source, const Type& expected) {
    std::vector<std::string> assigned_names;
    std::vector<std::string> expected_names;
    collect_short_type_names(source, assigned_names);
    collect_short_type_names(expected, expected_names);
    if (!assigned_names.empty() && !expected_names.empty() &&
        std::ranges::none_of(assigned_names, [&](const std::string& name) {
            return std::ranges::find(expected_names, name) != expected_names.end();
        })) {
        return {join_names(assigned_names), join_names(expected_names)};
    }
    return {pretty_print_type(source), pretty_print_type(expected)};
}

std::string print_trace(const AssignmentTrace& trace) {
    if (!trace.inner) {
        const auto [assigned, expected] = type_comparison(trace.assigned, trace.expected);
        return "The type **" + assigned + "** is not connectable with type **" + expected + "**.";
    }
    const std::string field(trace.field);
    if (!trace.inner->inner) {
        const auto [assigned, expected] = type_comparison(trace.inner->assigned, trace.inner->expected);
        return "The **" + trace.assigned->descriptor->name + "** types are incompatible because **" + field +
               ": " + assigned + "** is not connectable with **" + field + ": " + expected + "**.";
    }
    return "The type **" + pretty_print_type(trace.assigned) + "** is not connectable with **" +
           pretty_print_type(trace.expected) + "** because the **" + field + "** fields are incompatible. " +
           print_trace(*trace.inner);
}

std::string_view struct_name(const Type& value) {
    return value.kind() == Kind::Instance ? std::string_view(value->descriptor->name) : std::string_view{};
}

std::optional<std::pair<std::string, std::string>> simple_error(const Type& assigned, const Type& expected,
                                                               const Scope& scope) {
    const auto name = struct_name(assigned);
    if ((name == "Image" || name == "Color") && scope.contains(name)) {
        const Type matching = intersect(expected, resolve_type(name, scope));
        const auto a_channels = field(assigned, "channels");
        const auto d_channels = field(matching, "channels");
        if (a_channels && d_channels && intersect(*a_channels, *d_channels).kind() == Kind::Never) {
            const auto subject = name == "Image" ? "image" : "color";
            auto a_text = format_channel_number(*a_channels, subject);
            auto d_text = format_channel_number(*d_channels, subject);
            if (a_text && d_text) return std::pair{std::move(*a_text), std::move(*d_text)};
        }
    }

    constexpr ExplainOptions options{.strict_union = true};
    auto a_text = explain_type(assigned, options);
    auto d_text = explain_type(expected, options);
    if (a_text && d_text) return std::pair{std::move(*a_text), std::move(*d_text)};
    return std::nullopt;
}

std::optional<std::string> clip_image_error(const Type& assigned, const Type& expected,
                                            const Scope& scope, std::string_view subject) {
    if (expected.kind() == Kind::Never || !scope.contains("VideoClip")) return std::nullopt;

    const Type clip = resolve_type("VideoClip", scope);
    if (struct_name(assigned) == "Image" && scope.contains("VSFilter") &&
        is_subset(expected, unite(clip, resolve_type("VSFilter", scope)))) {
        return std::string(subject) +
            " takes a clip, not single images: the node works on the clip as a whole or looks at other frames. "
            "Open the video with Load Clip, or turn images into a clip with Frames to Clip.";
    }
    if (is_subset(assigned, clip) && scope.contains("Image") &&
        intersect(expected, resolve_type("Image", scope)).kind() != Kind::Never) {
        return std::string(subject) + " takes an image. Add Clip Frames to turn the clip into images.";
    }
    return std::nullopt;
}

Type null_type(const Scope& scope) {
    return scope.contains("null") ? resolve_type("null", scope) : Type{};
}

std::optional<std::string> friendly_without_null(const Type& source, const Type& expected,
                                                std::string_view label, const Scope& scope,
                                                RefusalContext context) {
    const bool existing = context == RefusalContext::Existing;
    if (auto error = clip_image_error(source, expected, scope, existing ? label : "This input")) return error;
    if (const auto error = simple_error(source, expected, scope)) {
        return "Input " + std::string(label) + " requires " + error->second +
               (existing ? " but was connected with " : " but would be connected with ") + error->first + '.';
    }
    return std::nullopt;
}

std::string detailed_without_null(const Type& source, const Type& converted_source,
                                  const Type& expected, const Type& non_null,
                                  std::string_view label, RefusalContext context) {
    auto trace = trace_assignment(source, non_null);
    // A conversion can be responsible for the mismatch even when the source was compatible.
    if (!trace) trace = trace_assignment(converted_source, non_null);
    if (!trace) trace = trace_assignment(converted_source, expected);
    const auto detail = trace ? print_trace(*trace) : print_trace({converted_source, expected, {}, {}});
    return "Input " + std::string(label) +
           (context == RefusalContext::Existing ? " was connected with an incompatible value. " :
                                                  " cannot be connected with an incompatible value. ") + detail;
}

} // namespace

std::optional<std::string> friendly_type_mismatch(const Type& source, const Type& expected,
                                                 std::string_view input_label, const Scope& scope,
                                                 RefusalContext context) {
    return friendly_without_null(source, without(expected, null_type(scope)), input_label, scope, context);
}

std::string detailed_type_mismatch(const Type& source, const Type& converted_source,
                                   const Type& expected, std::string_view input_label,
                                   const Scope& scope, RefusalContext context) {
    return detailed_without_null(source, converted_source, expected, without(expected, null_type(scope)),
                                 input_label, context);
}

} // namespace cn::app::navi
