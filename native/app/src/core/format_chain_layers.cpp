#include "core/format_chain_layers.hpp"
#include "core/format_chain_random.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace cn::app {
namespace {

using Link = std::pair<size_t, size_t>;
using Rank = int64_t;
constexpr size_t kNone = std::numeric_limits<size_t>::max();
constexpr Rank kUnbounded = std::numeric_limits<Rank>::max();

bool orient_links(size_t count, std::vector<Link>& links, uint64_t& seed, std::stop_token stop) {
    std::vector<std::vector<size_t>> incident(count);
    std::vector<Rank> incoming(count), outgoing(count), mark(count);
    for (size_t i = 0; i < links.size(); ++i) {
        const auto [from, to] = links[i];
        incident[from].push_back(i);
        incident[to].push_back(i);
        ++outgoing[from];
        ++incoming[to];
    }
    std::queue<size_t> sinks, sources;
    for (size_t node = 0; node < count; ++node) {
        if (outgoing[node] == 0) sinks.push(node);
        else if (incoming[node] == 0) sources.push(node);
    }

    // With stock's default edge priorities, greedy cycle removal uses unit degrees.
    // Peel sinks, then sources, then choose a maximal outflow node from a cycle.
    Rank left = 1;
    auto right = static_cast<Rank>(count);
    size_t remaining = count;
    const auto remove = [&](size_t node, Rank side) {
        mark[node] = side;
        --remaining;
        for (const auto index : incident[node]) {
            const auto [from, to] = links[index];
            if (from == node) {
                if (mark[to] == 0 && --incoming[to] == 0 && outgoing[to] > 0) sources.push(to);
            } else {
                if (mark[from] == 0 && --outgoing[from] == 0 && incoming[from] > 0) sinks.push(from);
            }
        }
    };

    format_chain_detail::LayoutRandom random(seed);
    std::vector<size_t> ties;
    while (remaining != 0) {
        if (stop.stop_requested()) return false;
        while (!sinks.empty()) {
            if (stop.stop_requested()) return false;
            remove(sinks.front(), right--);
            sinks.pop();
        }
        while (!sources.empty()) {
            if (stop.stop_requested()) return false;
            remove(sources.front(), left++);
            sources.pop();
        }
        if (remaining == 0) break;
        Rank best = std::numeric_limits<Rank>::lowest();
        ties.clear();
        for (size_t node = 0; node < count; ++node) {
            if (mark[node] != 0) continue;
            const Rank outflow = outgoing[node] - incoming[node];
            if (outflow > best) {
                best = outflow;
                ties.clear();
            }
            if (outflow == best) ties.push_back(node);
        }
        remove(ties[random.index(ties.size())], left++);
    }
    seed = random.seed();
    for (auto& [from, to] : links) {
        if (mark[from] > mark[to]) std::swap(from, to);
    }
    return true;
}

struct RankEdge {
    size_t from;
    size_t to;
    bool active;
    bool basis;
};

struct RankNode {
    // NetworkSimplex visits incoming edges before outgoing ones.
    std::vector<size_t> incident;
    size_t incoming = 0;
    Rank rank = 0;
    bool active = true;
};

struct RankGraph {
    RankGraph(size_t count, const std::vector<Link>& links) : nodes(count) {
        std::vector<std::vector<size_t>> destinations(count);
        for (const auto& [from, to] : links) destinations[from].push_back(to);
        edges.reserve(links.size());
        std::vector<size_t> first_out(count + 1);
        for (size_t from = 0; from < count; ++from) {
            first_out[from] = edges.size();
            for (const size_t to : destinations[from]) {
                nodes[to].incident.push_back(edges.size());
                edges.push_back({from, to, true, false});
            }
        }
        first_out[count] = edges.size();
        for (size_t node = 0; node < count; ++node) {
            auto& data = nodes[node];
            data.incoming = data.incident.size();
            for (size_t edge = first_out[node]; edge < first_out[node + 1]; ++edge) data.incident.push_back(edge);
        }
    }

    Rank span(const RankEdge& edge) const { return nodes[edge.to].rank - nodes[edge.from].rank; }

    std::vector<RankNode> nodes;
    std::vector<RankEdge> edges;
};

size_t other_node(const RankEdge& edge, size_t node) {
    return edge.from == node ? edge.to : edge.from;
}

// A leaf can always be placed adjacent to its one neighbor. Keep the original
// ELK threshold so small components retain their original traversal order.
std::vector<Link> peel_leaves(RankGraph& graph) {
    std::vector<Link> removed;
    if (graph.nodes.size() < 40) return removed;

    std::queue<size_t> leaves;
    std::vector<size_t> degree(graph.nodes.size());
    for (size_t node = 0; node < degree.size(); ++node) {
        degree[node] = graph.nodes[node].incident.size();
        if (degree[node] == 1) leaves.push(node);
    }
    while (!leaves.empty()) {
        const size_t node = leaves.front();
        leaves.pop();
        if (degree[node] != 1) continue;
        const auto& incident = graph.nodes[node].incident;
        const size_t index = *std::find_if(incident.begin(), incident.end(), [&](size_t edge) {
            return graph.edges[edge].active;
        });
        auto& edge = graph.edges[index];
        edge.active = false;
        graph.nodes[node].active = false;
        degree[node] = 0;
        if (const size_t neighbor = other_node(edge, node); --degree[neighbor] == 1) leaves.push(neighbor);
        removed.emplace_back(node, index);
    }
    return removed;
}

bool longest_paths(RankGraph& graph, size_t active_count, std::stop_token stop) {
    std::vector<size_t> indegree(graph.nodes.size());
    for (const auto& edge : graph.edges) if (edge.active) ++indegree[edge.to];
    std::queue<size_t> ready;
    for (size_t node = 0; node < graph.nodes.size(); ++node) {
        if (graph.nodes[node].active && indegree[node] == 0) ready.push(node);
    }
    size_t visited = 0;
    while (!ready.empty()) {
        if (stop.stop_requested()) return false;
        const size_t node = ready.front();
        ready.pop();
        ++visited;
        const auto& data = graph.nodes[node];
        for (size_t i = data.incoming; i < data.incident.size(); ++i) {
            const auto& edge = graph.edges[data.incident[i]];
            if (!edge.active) continue;
            auto& target = graph.nodes[edge.to].rank;
            target = std::max(target, data.rank + 1);
            if (--indegree[edge.to] == 0) ready.push(edge.to);
        }
    }
    return visited == active_count;
}

struct TreeFrame {
    size_t node;
    size_t parent_edge;
    size_t next_edge = 0;
};

bool build_tight_tree(
    RankGraph& graph, size_t root, size_t active_count, std::vector<size_t>& basis, std::stop_token stop
) {
    std::vector<bool> member(graph.nodes.size()), visited(graph.edges.size());
    std::vector<TreeFrame> stack;
    member[root] = true;
    while (basis.size() + 1 < active_count) {
        if (stop.stop_requested()) return false;
        std::fill(visited.begin(), visited.end(), false);
        stack.push_back({root, kNone, 0});
        while (!stack.empty()) {
            auto& frame = stack.back();
            const auto& incident = graph.nodes[frame.node].incident;
            if (frame.next_edge == incident.size()) {
                stack.pop_back();
                continue;
            }
            const size_t index = incident[frame.next_edge++];
            auto& edge = graph.edges[index];
            if (!edge.active || visited[index]) continue;
            visited[index] = true;
            const size_t next = other_node(edge, frame.node);
            if (edge.basis) {
                stack.push_back({next, index, 0});
            } else if (!member[next] && graph.span(edge) == 1) {
                edge.basis = true;
                member[next] = true;
                basis.push_back(index);
                stack.push_back({next, index, 0});
            }
        }
        if (basis.size() + 1 == active_count) break;

        // Shift the current tight subtree just enough to attach the lowest
        // slack edge. Other edge lengths stay feasible.
        Rank minimum = kUnbounded;
        Rank shift = 0;
        for (const auto& edge : graph.edges) {
            if (!edge.active || member[edge.from] == member[edge.to]) continue;
            const Rank slack = graph.span(edge) - 1;
            if (slack < minimum) {
                minimum = slack;
                shift = member[edge.from] ? slack : -slack;
            }
        }
        if (minimum == kUnbounded) return false;
        for (size_t node = 0; node < graph.nodes.size(); ++node) {
            if (member[node]) graph.nodes[node].rank += shift;
        }
    }
    return true;
}

bool minimize_spans(RankGraph& graph, size_t active_count, std::stop_token stop) {
    const auto first = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const RankNode& node) {
        return node.active;
    });
    const size_t root = static_cast<size_t>(first - graph.nodes.begin());
    std::vector<size_t> basis;
    basis.reserve(active_count - 1);
    if (!build_tight_tree(graph, root, active_count, basis, stop)) return false;

    std::vector<Rank> coefficients(graph.nodes.size());
    for (const auto& edge : graph.edges) {
        if (!edge.active) continue;
        --coefficients[edge.from];
        ++coefficients[edge.to];
    }
    std::vector<Rank> subtree_cut(graph.nodes.size());
    std::vector<size_t> start(graph.nodes.size()), end(graph.nodes.size()), child(graph.edges.size());
    std::vector<size_t> visitation;
    visitation.reserve(active_count);
    std::vector<TreeFrame> stack;
    // Pinned thoroughness 30 x 4, scaled by the truncated root of the original component size.
    const size_t iterations = 120 * static_cast<size_t>(std::sqrt(static_cast<double>(graph.nodes.size())));
    for (size_t iteration = 0; iteration < iterations && !basis.empty(); ++iteration) {
        if (stop.stop_requested()) return false;
        subtree_cut = coefficients;
        visitation.clear();
        start[root] = 0;
        visitation.push_back(root);
        stack.push_back({root, kNone, 0});
        while (!stack.empty()) {
            auto& frame = stack.back();
            const auto& incident = graph.nodes[frame.node].incident;
            if (frame.next_edge == incident.size()) {
                const size_t node = frame.node;
                end[node] = visitation.size();
                stack.pop_back();
                if (!stack.empty()) subtree_cut[stack.back().node] += subtree_cut[node];
                continue;
            }
            const size_t index = incident[frame.next_edge++];
            const auto& edge = graph.edges[index];
            if (!edge.basis || index == frame.parent_edge) continue;
            const size_t next = other_node(edge, frame.node);
            child[index] = next;
            start[next] = visitation.size();
            visitation.push_back(next);
            stack.push_back({next, index, 0});
        }

        // The sum of (indegree - outdegree) on one side is the change
        // in total edge length for shifting that side by one rank.
        const auto leaving = std::find_if(basis.begin(), basis.end(), [&](size_t index) {
            const size_t node = child[index];
            return graph.edges[index].to == node ? subtree_cut[node] < 0 : subtree_cut[node] > 0;
        });
        if (leaving == basis.end()) break;
        const size_t node = child[*leaving];
        const bool head_is_subtree = graph.edges[*leaving].to == node;
        const auto in_head = [&](size_t index) {
            const bool in_subtree = start[node] <= start[index] && start[index] < end[node];
            return head_is_subtree == in_subtree;
        };

        size_t entering = kNone;
        Rank minimum = kUnbounded;
        for (size_t i = 0; i < graph.edges.size(); ++i) {
            const auto& edge = graph.edges[i];
            if (!edge.active || edge.basis || !in_head(edge.from) || in_head(edge.to)) continue;
            const Rank slack = graph.span(edge) - 1;
            if (slack < minimum) {
                minimum = slack;
                entering = i;
            }
        }
        if (entering == kNone) return false;
        const Rank shift = head_is_subtree ? minimum : -minimum;
        for (size_t i = start[node]; i < end[node]; ++i) graph.nodes[visitation[i]].rank += shift;
        graph.edges[*leaving].basis = false;
        graph.edges[entering].basis = true;
        basis.erase(leaving);
        basis.push_back(entering);
    }
    return true;
}

std::optional<std::vector<size_t>> normalize_and_balance(
    RankGraph& graph, const std::vector<Link>& leaves, std::stop_token stop
) {
    for (auto leaf = leaves.rbegin(); leaf != leaves.rend(); ++leaf) {
        const auto [node, index] = *leaf;
        const auto& edge = graph.edges[index];
        graph.nodes[node].rank = graph.nodes[other_node(edge, node)].rank + (edge.to == node ? 1 : -1);
    }
    const auto by_rank = [](const RankNode& a, const RankNode& b) { return a.rank < b.rank; };
    const auto [lowest, highest] = std::minmax_element(graph.nodes.begin(), graph.nodes.end(), by_rank);
    const Rank base = lowest->rank;
    std::vector<size_t> filling(static_cast<size_t>(highest->rank - base + 1));
    for (auto& node : graph.nodes) {
        node.rank -= base;
        ++filling[static_cast<size_t>(node.rank)];
    }

    // A balanced-degree node can move within the span of its neighbors at
    // zero cost. Prefer a strictly less populated rank, in model order.
    const auto balance = [&](size_t index) {
        auto& node = graph.nodes[index];
        if (node.incoming == 0 || node.incoming != node.incident.size() - node.incoming) return;
        Rank min_incoming = kUnbounded;
        Rank min_outgoing = kUnbounded;
        for (const auto id : node.incident) {
            const auto& edge = graph.edges[id];
            const Rank span = graph.span(edge);
            if (edge.to == index && span < min_incoming) min_incoming = span;
            else min_outgoing = std::min(min_outgoing, span);
        }
        const auto old = static_cast<size_t>(node.rank);
        auto best = old;
        const auto start = static_cast<size_t>(node.rank - min_incoming + 1);
        const auto end = static_cast<size_t>(node.rank + min_outgoing);
        for (size_t rank = start; rank < end; ++rank) {
            if (filling[rank] < filling[best]) best = rank;
        }
        --filling[old];
        ++filling[best];
        node.rank = static_cast<Rank>(best);
    };
    for (size_t node = 0; node < graph.nodes.size(); ++node) {
        if (stop.stop_requested()) return std::nullopt;
        if (graph.nodes[node].active) balance(node);
    }
    for (auto leaf = leaves.rbegin(); leaf != leaves.rend(); ++leaf) {
        if (stop.stop_requested()) return std::nullopt;
        balance(leaf->first);
    }

    std::vector<size_t> result;
    result.reserve(graph.nodes.size());
    for (const auto& node : graph.nodes) result.push_back(static_cast<size_t>(node.rank));
    return result;
}

} // namespace

std::optional<std::vector<size_t>> assign_format_chain_layers(
    size_t node_count, std::vector<Link>& links, uint64_t& random_seed, std::stop_token stop
) {
    if (node_count <= 1) return std::vector<size_t>(node_count, 0);
    if (!orient_links(node_count, links, random_seed, stop)) return std::nullopt;
    RankGraph graph(node_count, links);
    const auto leaves = peel_leaves(graph);
    const size_t active_count = node_count - leaves.size();
    if (!longest_paths(graph, active_count, stop) || !minimize_spans(graph, active_count, stop)) {
        return std::nullopt;
    }
    return normalize_and_balance(graph, leaves, stop);
}

} // namespace cn::app
