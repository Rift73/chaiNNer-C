#include "core/runtime_output_types.hpp"

#include <algorithm>
#include <charconv>
#include <string_view>
#include <utility>

namespace cn::app {
namespace {

std::optional<int> port_id(std::string_view text) noexcept {
    int id = -1;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
    if (error != std::errc{} || end != text.data() + text.size() || id < 0) return std::nullopt;
    return id;
}

RuntimePortFact read_port(int port, const JsonValue* type, const JsonValue* data) {
    RuntimePortFact result;
    result.port = port;
    if (type) result.type_expression = *type;
    if (const auto* tags = data ? data->find("tags") : nullptr; tags && tags->is_array()) {
        auto& values = result.tags.emplace();
        values.reserve(tags->as_array().size());
        for (const auto& tag : tags->as_array()) {
            if (tag.is_string()) values.push_back(tag.as_string());
        }
    }
    return result;
}

} // namespace

const RuntimePortFact* RuntimeOutputTypes::find_port(int port) const noexcept {
    const auto found = std::ranges::find(ports, port, &RuntimePortFact::port);
    return found == ports.end() ? nullptr : &*found;
}

std::optional<RuntimeOutputTypes> read_runtime_output_types(const JsonValue& broadcast) {
    const auto* types = broadcast.find("types");
    const auto* sequences = broadcast.find("sequenceTypes");
    const auto* data = broadcast.find("data");
    RuntimeOutputTypes result;
    const bool has_types = types && types->is_object();
    const bool has_sequences = sequences && sequences->is_object();
    if (has_types) {
        for (const auto& [key, type] : types->as_object()) {
            const auto id = port_id(key);
            if (!id) continue;
            auto fact = read_port(*id, &type, data ? data->find(key) : nullptr);
            if (!fact.type_expression.is_null() || fact.tags) result.ports.push_back(std::move(fact));
        }
    }
    if (data && data->is_object()) {
        for (const auto& [key, value] : data->as_object()) {
            if (has_types && types->contains(key)) continue;
            const auto* tags = value.find("tags");
            if (!tags || !tags->is_array()) continue;
            if (const auto id = port_id(key)) result.ports.push_back(read_port(*id, nullptr, &value));
        }
    }
    if (has_sequences) {
        for (const auto& [key, sequence] : sequences->as_object()) {
            const auto group = port_id(key);
            if (!group || sequence.is_null()) continue;
            result.sequences.push_back({*group, sequence});
        }
    }
    if (!has_types && !has_sequences && result.empty()) return std::nullopt;
    return result;
}

} // namespace cn::app
