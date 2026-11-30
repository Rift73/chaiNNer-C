#pragma once

#include "core/json.hpp"

#include <optional>
#include <string>
#include <vector>

namespace cn::app {

// The backend's type expression and the preview tags displayed for an output.
struct RuntimePortFact {
    int port = 0;
    std::optional<std::vector<std::string>> tags;
    JsonValue type_expression = {};

    bool operator==(const RuntimePortFact&) const = default;
};

struct RuntimeOutputTypes {
    struct Sequence {
        int group = 0;
        JsonValue type_expression = {};
        bool operator==(const Sequence&) const = default;
    };

    std::vector<RuntimePortFact> ports;
    std::vector<Sequence> sequences;

    bool empty() const noexcept { return ports.empty() && sequences.empty(); }
    const RuntimePortFact* find_port(int port) const noexcept;
    bool operator==(const RuntimeOutputTypes&) const = default;
};

// A present, empty result clears earlier narrowing from this node. Type and tag payloads share
// the node's correlated revision. Image preview payloads are never copied.
std::optional<RuntimeOutputTypes> read_runtime_output_types(const JsonValue& broadcast);

} // namespace cn::app
