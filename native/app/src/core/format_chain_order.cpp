#include "core/format_chain_order.hpp"
#include "core/format_chain_random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>

namespace cn::app {
namespace {

using format_chain_detail::LayoutRandom;

struct Link {
    size_t from;
    size_t to;
    size_t target_slot;
};

struct LayerOrder {
    std::vector<std::vector<size_t>> layers;
    // Each side is stored in physical top-to-bottom order.
    std::vector<std::vector<size_t>> incoming;
    std::vector<std::vector<size_t>> outgoing;
};

bool split_long_links(
    LayerOrder& order, std::vector<double>& heights, std::vector<Link>& edges, std::stop_token stop
) {
    const size_t original_nodes = heights.size();
    std::vector<size_t> layer_of(original_nodes);
    for (size_t layer = 0; layer < order.layers.size(); ++layer) {
        for (const auto node : order.layers[layer]) layer_of[node] = layer;
    }

    // Long edges expand to one dummy node per traversed layer. The old
    // bounded-size fallback handles graphs with excessive edge expansion.
    constexpr size_t kMaxExpandedNodes = 100000;
    size_t expanded = original_nodes;
    for (const auto& edge : edges) {
        if (layer_of[edge.to] <= layer_of[edge.from]) return false;
        const size_t needed = layer_of[edge.to] - layer_of[edge.from] - 1;
        if (expanded > kMaxExpandedNodes || needed > kMaxExpandedNodes - expanded) return false;
        expanded += needed;
    }
    heights.reserve(expanded);
    layer_of.reserve(expanded);
    order.incoming.reserve(expanded);
    order.outgoing.reserve(expanded);
    edges.reserve(edges.size() + expanded - original_nodes);
    for (size_t layer = 0; layer + 1 < order.layers.size(); ++layer) {
        if (stop.stop_requested()) return false;
        for (const auto node : order.layers[layer]) {
            for (const auto index : order.outgoing[node]) {
                auto& edge = edges[index];
                if (layer_of[edge.to] == layer + 1) continue;
                const size_t node_id = heights.size();
                const size_t segment_id = edges.size();
                const size_t original_target = edge.to;
                const size_t target_slot = edge.target_slot;
                heights.push_back(1.0); // ELK's default edge thickness
                layer_of.push_back(layer + 1);
                order.layers[layer + 1].push_back(node_id);
                order.incoming.push_back({index});
                order.outgoing.push_back({segment_id});
                order.incoming[original_target][target_slot] = segment_id;
                edge.to = node_id;
                edge.target_slot = 0;
                edges.push_back({node_id, original_target, target_slot});
            }
        }
    }
    // West ports are inserted in clockwise order by the importer.
    for (auto& ports : order.incoming) std::reverse(ports.begin(), ports.end());
    return true;
}

void calculate_ranks(
    const std::vector<size_t>& layer, const std::vector<std::vector<size_t>>& ports,
    bool node_relative, std::vector<float>& ranks
) {
    float start = 0.0f;
    for (const size_t node : layer) {
        const auto& side = ports[node];
        const double step = node_relative ? 1.0 / static_cast<double>(side.size() + 1) : 1.0;
        double rank = static_cast<double>(start) + step;
        for (const auto edge : side) {
            ranks[edge] = static_cast<float>(rank);
            rank += step;
        }
        start += node_relative ? 1.0f : static_cast<float>(side.size());
    }
}

void order_by_values(std::vector<size_t>& nodes, const std::vector<double>& values) {
    std::stable_sort(nodes.begin(), nodes.end(), [&](size_t a, size_t b) { return values[a] < values[b]; });
}

void sweep_layers(
    LayerOrder& order, bool forward, bool first, bool node_relative, LayoutRandom& random,
    std::vector<float>& fixed_ranks, std::vector<float>& free_ranks, std::vector<double>& values
) {
    auto& ports_facing_fixed = forward ? order.incoming : order.outgoing;
    auto& ports_facing_free = forward ? order.outgoing : order.incoming;
    const size_t count = order.layers.size();
    const auto index = [=](size_t offset) { return forward ? offset : count - offset - 1; };
    if (first) {
        auto& start_layer = order.layers[index(0)];
        for (const auto node : start_layer) values[node] = random.precise_fraction();
        order_by_values(start_layer, values);
    }

    constexpr double unknown = std::numeric_limits<double>::infinity();
    for (size_t offset = 1; offset < count; ++offset) {
        const auto& fixed = order.layers[index(offset - 1)];
        auto& free = order.layers[index(offset)];
        calculate_ranks(fixed, ports_facing_free, node_relative, fixed_ranks);

        double largest = 0.0;
        for (const auto node : free) {
            const auto& ports = ports_facing_fixed[node];
            values[node] = unknown;
            if (ports.empty()) continue;
            double sum = 0.0;
            for (const auto port : ports) sum += fixed_ranks[port];
            const double perturbation = (random.fraction() - 0.5) * static_cast<double>(0.07f);
            values[node] = (sum + perturbation) / static_cast<double>(ports.size());
            largest = std::max(largest, values[node]);
        }
        double previous = -1.0;
        size_t next_known = 0;
        for (size_t i = 0; i < free.size(); ++i) {
            auto& value = values[free[i]];
            if (value == unknown) {
                if (first) {
                    value = random.fraction() * (largest + 2.0) - 1.0;
                } else {
                    next_known = std::max(next_known, i + 1);
                    while (next_known < free.size() && values[free[next_known]] == unknown) ++next_known;
                    const double next = next_known < free.size() ? values[free[next_known]] : previous + 1.0;
                    value = (previous + next) * 0.5;
                }
            }
            previous = value;
        }
        order_by_values(free, values);
        for (const auto node : free) {
            auto& ports = ports_facing_fixed[node];
            std::stable_sort(ports.begin(), ports.end(), [&](size_t a, size_t b) {
                return fixed_ranks[a] < fixed_ranks[b];
            });
        }
        calculate_ranks(free, ports_facing_fixed, node_relative, free_ranks);
        for (const auto node : fixed) {
            auto& ports = ports_facing_free[node];
            std::stable_sort(ports.begin(), ports.end(), [&](size_t a, size_t b) {
                return free_ranks[a] < free_ranks[b];
            });
        }
    }
}

uint64_t count_crossings(
    const LayerOrder& order, std::vector<size_t>& target_rank, std::vector<size_t>& tree
) {
    uint64_t crossings = 0;
    for (size_t layer = 1; layer < order.layers.size(); ++layer) {
        size_t port_count = 0;
        for (const auto node : order.layers[layer]) {
            for (const auto connection : order.incoming[node]) target_rank[connection] = ++port_count;
        }
        tree.assign(port_count + 1, 0);
        size_t seen = 0;
        for (const auto node : order.layers[layer - 1]) {
            for (const auto connection : order.outgoing[node]) {
                const size_t rank = target_rank[connection];
                size_t before = 0;
                for (size_t i = rank; i > 0; i &= i - 1) before += tree[i];
                crossings += seen++ - before;
                for (size_t i = rank; i <= port_count; i += i & (0u - i)) ++tree[i];
            }
        }
    }
    return crossings;
}

bool minimize_crossings(
    LayerOrder& order, size_t edge_count, LayoutRandom& random, std::stop_token stop
) {
    const uint64_t sweep_seed = random.next_long();
    const bool node_relative = random.bits(1) != 0;
    random.reset(sweep_seed);

    LayerOrder best;
    uint64_t best_count = std::numeric_limits<uint64_t>::max();
    std::vector<float> fixed_ranks(edge_count), free_ranks(edge_count);
    std::vector<double> values(order.incoming.size());
    std::vector<size_t> target_rank(edge_count), tree;
    constexpr int kThoroughness = 30;
    for (int attempt = 0; attempt < kThoroughness && best_count != 0; ++attempt) {
        bool forward = random.bits(1) != 0;
        uint64_t previous = std::numeric_limits<uint64_t>::max();
        for (bool first = true;; first = false) {
            if (stop.stop_requested()) return false;
            sweep_layers(order, forward, first, node_relative, random, fixed_ranks, free_ranks, values);
            const auto current = count_crossings(order, target_rank, tree);
            if (current < best_count) {
                best = order;
                best_count = current;
            }
            if (current == 0 || current >= previous) break;
            previous = current;
            forward = !forward;
        }
    }
    order = std::move(best);
    return true;
}

void calculate_port_positions(
    const std::vector<std::vector<size_t>>& ports, const std::vector<double>& heights,
    size_t original_nodes, std::vector<double>& positions
) {
    for (size_t node = 0; node < ports.size(); ++node) {
        const auto& side = ports[node];
        const double step = heights[node] / static_cast<double>(side.size() + 1);
        for (size_t i = 0; i < side.size(); ++i) {
            // Long-edge dummies keep fixed ports at floor(edgeThickness / 2).
            positions[side[i]] = node < original_nodes ? step * static_cast<double>(i + 1) : 0.0;
        }
    }
}

std::vector<bool> mark_inner_conflicts(
    const LayerOrder& order, const std::vector<Link>& edges, const std::vector<size_t>& order_index,
    size_t original_nodes
) {
    std::vector<bool> marked(edges.size(), false);
    const auto inner = [&](const Link& edge) {
        return edge.from >= original_nodes && edge.to >= original_nodes;
    };
    for (size_t layer = 1; layer + 1 < order.layers.size(); ++layer) {
        const auto& sources = order.layers[layer];
        std::vector<size_t> minimum_after(sources.size(), std::numeric_limits<size_t>::max());
        auto smallest = std::numeric_limits<size_t>::max();
        for (size_t i = sources.size(); i-- > 0;) {
            minimum_after[i] = smallest;
            for (const auto link : order.outgoing[sources[i]]) {
                const auto& edge = edges[link];
                if (inner(edge)) smallest = std::min(smallest, order_index[edge.to]);
            }
        }
        size_t largest_before = 0;
        for (size_t i = 0; i < sources.size(); ++i) {
            size_t next_largest = largest_before;
            for (const auto link : order.outgoing[sources[i]]) {
                const auto& edge = edges[link];
                const size_t rank = order_index[edge.to];
                if (inner(edge)) next_largest = std::max(next_largest, rank + 1);
                else marked[link] = rank + 1 < largest_before || rank > minimum_after[i];
            }
            largest_before = next_largest;
        }
    }
    return marked;
}

struct Placement {
    std::vector<double> top;
    double min_y = 0.0;
    double max_y = 0.0;
};

double between(size_t upper, size_t lower, size_t original_nodes, double normal_spacing) {
    if (upper < original_nodes && lower < original_nodes) return normal_spacing;
    // ELK clamps within-layer edge/edge spacing to two, even when requested as zero.
    return upper >= original_nodes && lower >= original_nodes ? 2.0 : 0.0;
}

std::optional<Placement> place_aligned_blocks(
    const LayerOrder& order, const std::vector<Link>& edges, const std::vector<double>& heights,
    const std::vector<size_t>& order_index, const std::vector<bool>& marked,
    const std::vector<double>& from_port, const std::vector<double>& to_port,
    size_t original_nodes, double node_spacing, bool forward, bool is_down, std::stop_token stop
) {
    const size_t count = heights.size();
    std::vector<size_t> root(count);
    std::iota(root.begin(), root.end(), 0u);
    std::vector<double> local_y(count, 0.0);
    std::vector<size_t> neighbors;
    for (size_t i = 0; i < order.layers.size(); ++i) {
        if (stop.stop_requested()) return std::nullopt;
        const auto& layer = order.layers[forward ? i : order.layers.size() - 1 - i];
        std::optional<size_t> last;
        for (size_t row = 0; row < layer.size(); ++row) {
            const auto node = layer[is_down ? row : layer.size() - 1 - row];
            const auto& ports = forward ? order.incoming[node] : order.outgoing[node];
            if (ports.empty()) continue;
            const auto opposite = [&](size_t link) { return forward ? edges[link].from : edges[link].to; };
            neighbors.assign(ports.begin(), ports.end());
            std::stable_sort(neighbors.begin(), neighbors.end(), [&](size_t a, size_t b) {
                return order_index[opposite(a)] < order_index[opposite(b)];
            });
            const size_t lower_median = (neighbors.size() - 1) / 2;
            const size_t upper_median = neighbors.size() / 2;
            for (size_t n = 0; n <= upper_median - lower_median; ++n) {
                const auto link = neighbors[is_down ? lower_median + n : upper_median - n];
                const auto partner = opposite(link);
                const auto rank = order_index[partner];
                if (marked[link] || (last && (is_down ? rank <= *last : rank >= *last))) continue;
                root[node] = root[partner];

                // An aligned block follows the first connection between successive
                // nodes in its traversal. WEST ports have clockwise order.
                const auto& opposite_side = forward ? order.outgoing[partner] : order.incoming[partner];
                size_t aligned_link = link;
                for (size_t pos = 0; pos < opposite_side.size(); ++pos) {
                    const auto other_link = opposite_side[forward ? pos : opposite_side.size() - 1 - pos];
                    if ((forward ? edges[other_link].to : edges[other_link].from) == node) {
                        aligned_link = other_link;
                        break;
                    }
                }
                const double displacement = from_port[aligned_link] - to_port[aligned_link];
                local_y[node] = local_y[partner] + (forward ? displacement : -displacement);
                last = rank;
                break;
            }
        }
    }

    struct Constraint {
        size_t next;
        double distance;
    };
    std::vector<std::vector<Constraint>> constraints(count);
    std::vector<size_t> indegree(count);
    for (const auto& layer : order.layers) {
        for (size_t i = 1; i < layer.size(); ++i) {
            const size_t upper = layer[i - 1], lower = layer[i];
            const double distance = heights[upper] + between(upper, lower, original_nodes, node_spacing)
                + local_y[upper] - local_y[lower];
            const auto a = root[is_down ? upper : lower];
            const auto b = root[is_down ? lower : upper];
            if (a == b) return std::nullopt;
            constraints[a].push_back({b, distance});
            ++indegree[b];
        }
    }

    std::queue<size_t> ready;
    size_t roots = 0;
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double> y(count, neg_inf);
    for (size_t node = 0; node < count; ++node) {
        if (root[node] != node) continue;
        ++roots;
        if (indegree[node] == 0) {
            ready.push(node);
            y[node] = 0.0;
        }
    }
    while (!ready.empty()) {
        const auto id = ready.front();
        ready.pop();
        --roots;
        for (const auto& bound : constraints[id]) {
            y[bound.next] = std::max(y[bound.next], y[id] + bound.distance);
            if (--indegree[bound.next] == 0) ready.push(bound.next);
        }
    }
    if (roots != 0) return std::nullopt;

    Placement result{};
    result.top.resize(count);
    result.min_y = std::numeric_limits<double>::infinity();
    result.max_y = neg_inf;
    for (size_t node = 0; node < count; ++node) {
        auto& top = result.top[node];
        top = (is_down ? y[root[node]] : -y[root[node]]) + local_y[node];
        result.min_y = std::min(result.min_y, top);
        result.max_y = std::max(result.max_y, top + heights[node]);
    }
    return result;
}

void straighten_shortcuts(
    const LayerOrder& order, const std::vector<Link>& edges, const std::vector<double>& heights,
    const std::vector<double>& from_port, const std::vector<double>& to_port,
    size_t original_nodes, std::vector<double>& y
) {
    // A one-step shortcut shares a sink with a genuine intermediate node.
    // Straighten that node onto its sink port within the free side of the dummy.
    for (const auto& layer : order.layers) {
        if (layer.size() != 2) continue;
        const size_t node = layer[0] < original_nodes ? layer[0] : layer[1];
        const size_t dummy = layer[0] == node ? layer[1] : layer[0];
        if (node >= original_nodes || dummy < original_nodes
            || order.incoming[node].size() != 1 || order.outgoing[node].size() != 1) continue;
        const size_t link = order.outgoing[node].front();
        if (edges[order.incoming[node].front()].from != edges[order.incoming[dummy].front()].from
            || edges[link].to != edges[order.outgoing[dummy].front()].to
            || edges[link].to >= original_nodes) continue;
        const double aligned = y[edges[link].to] + to_port[link] - from_port[link];
        y[node] = layer[0] == dummy ? std::max(aligned, y[dummy] + heights[dummy])
                                   : std::min(aligned, y[dummy] - heights[node]);
    }
}

} // namespace

std::optional<std::vector<double>> place_format_chain_rows(
    const std::vector<std::vector<size_t>>& layers,
    const std::vector<double>& heights,
    const std::vector<std::pair<size_t, size_t>>& links,
    double node_spacing,
    uint64_t& random_state,
    std::stop_token stop
) {
    if (layers.size() < 2) return std::vector<double>(heights.size(), 0.0);
    LayerOrder order{layers, std::vector<std::vector<size_t>>(heights.size()),
        std::vector<std::vector<size_t>>(heights.size())};
    std::vector<Link> edges;
    edges.reserve(links.size());
    for (const auto& [from, to] : links) {
        order.outgoing[from].push_back(edges.size());
        edges.push_back({from, to, order.incoming[to].size()});
        order.incoming[to].push_back(edges.size() - 1);
    }
    auto expanded_heights = heights;
    if (!split_long_links(order, expanded_heights, edges, stop)) return std::nullopt;

    LayoutRandom random{random_state};
    if (!minimize_crossings(order, edges.size(), random, stop)) return std::nullopt;
    random_state = random.seed();

    std::vector<size_t> order_index(expanded_heights.size());
    for (const auto& layer : order.layers) {
        for (size_t i = 0; i < layer.size(); ++i) order_index[layer[i]] = i;
    }
    const auto marked = mark_inner_conflicts(order, edges, order_index, heights.size());
    std::vector<double> from_port(edges.size()), to_port(edges.size());
    calculate_port_positions(order.outgoing, expanded_heights, heights.size(), from_port);
    calculate_port_positions(order.incoming, expanded_heights, heights.size(), to_port);

    // Brandes-Köpf alignment considers left/right and upper/lower medians.
    // Pack each direction and align its extent to the most compact result.
    std::array<Placement, 4> placements;
    size_t smallest = 0;
    for (size_t i = 0; i < placements.size(); ++i) {
        auto placement = place_aligned_blocks(order, edges, expanded_heights, order_index, marked,
            from_port, to_port, heights.size(), node_spacing, i < 2, i % 2 == 0, stop);
        if (!placement) return std::nullopt;
        placements[i] = std::move(*placement);
        const auto span = [&](size_t k) { return placements[k].max_y - placements[k].min_y; };
        if (span(i) < span(smallest)) smallest = i;
    }

    std::array<double, 4> shifts{};
    for (size_t i = 0; i < shifts.size(); ++i) {
        shifts[i] = i % 2 == 0 ? placements[smallest].min_y - placements[i].min_y
                               : placements[smallest].max_y - placements[i].max_y;
    }
    std::vector<double> result(expanded_heights.size());
    for (size_t node = 0; node < result.size(); ++node) {
        std::array<double, 4> top{};
        for (size_t i = 0; i < top.size(); ++i) top[i] = placements[i].top[node] + shifts[i];
        std::sort(top.begin(), top.end());
        result[node] = (top[1] + top[2]) * 0.5;
    }
    straighten_shortcuts(order, edges, expanded_heights, from_port, to_port, heights.size(), result);
    result.resize(heights.size());
    return result;
}

} // namespace cn::app
