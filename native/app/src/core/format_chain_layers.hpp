#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stop_token>
#include <utility>
#include <vector>

namespace cn::app {

// Assign ranks to one connected component in ELK model traversal order.
// Backward links are reversed in this private layout copy before assigning ranks.
std::optional<std::vector<size_t>> assign_format_chain_layers(
    size_t node_count, std::vector<std::pair<size_t, size_t>>& links, uint64_t& random_seed, std::stop_token stop
);

} // namespace cn::app
