#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stop_token>
#include <utility>
#include <vector>

namespace cn::app {

// Flat-layered placement for the node-only ELK input that chaiNNer builds.
// Layers are in model traversal order and links must already point forward.
// The returned positions are the top coordinates of the original nodes.
std::optional<std::vector<double>> place_format_chain_rows(
    const std::vector<std::vector<size_t>>& layers,
    const std::vector<double>& heights,
    const std::vector<std::pair<size_t, size_t>>& links,
    double node_spacing,
    uint64_t& random_state,
    std::stop_token stop = {}
);

} // namespace cn::app
