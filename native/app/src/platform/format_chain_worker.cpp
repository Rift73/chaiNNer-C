#include "platform/format_chain_worker.hpp"

#include "core/format_chain_layers.hpp"
#include "core/format_chain_order.hpp"
#include "render/frame_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <system_error>

namespace cn::app {
namespace {

FormatChainSize node_size(const NodeRecord& node, const GraphSceneGeometry& geometry, size_t index) noexcept {
    // The visible breakpoint dot is absolutely positioned inside a 1px wrapper in stock.
    if (is_breakpoint_node(node)) return {1.0, 1.0};
    const auto* measured = index < geometry.nodes().size() ? &geometry.nodes()[index].box : nullptr;
    const auto dimension = [](double measured_value, bool has_saved_value, double saved, double fallback) {
        if (measured_value > 0.0) return measured_value;
        return has_saved_value && saved > 0.0 ? saved : fallback;
    };
    return {dimension(measured ? measured->width : 0.0, node.has_width, node.width, 240.0),
            dimension(measured ? measured->height : 0.0, node.has_height, node.height, 50.0)};
}

double align_to_grid_value(double v, double grid_size) noexcept {
    if (!(grid_size > 0.0) || !std::isfinite(grid_size)) return v;
    const double cells = v / grid_size;
    const double lower = std::floor(cells);
    // JavaScript Math.round resolves half-grid ties toward positive infinity.
    return (cells - lower < 0.5 ? lower : lower + 1.0) * grid_size;
}

} // namespace

FormatChainWorker::~FormatChainWorker() {
    {
        std::lock_guard lock(mutex_);
        closing_ = true;
        cancellation_.request_stop();
        pending_.reset();
    }
    wake_.notify_one();
    if (thread_.joinable()) thread_.join();
}

bool FormatChainWorker::request(
    HWND owner, const GraphStore& store, const GraphSceneGeometry& geometry, FormatChainIdentity identity
) {
    try {
        Job job{};
        job.owner = owner;
        job.identity = identity;
        const auto& nodes = store.nodes();
        job.nodes.reserve(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            job.nodes.push_back({node.id, node.x, node.y, node_size(node, geometry, i)});
        }

        const auto& topology = store.topology_index();
        job.links.reserve(store.edges().size());
        for (size_t i = 0; i < store.edges().size(); ++i) {
            const size_t source = topology.edge_source_node[i];
            const size_t target = topology.edge_target_node[i];
            if (source < nodes.size() && target < nodes.size() && source != target) {
                // Stock ELK receives node IDs without chaiNNer's own handle IDs.
                job.links.emplace_back(source, target);
            }
        }

        std::stop_source next;
        job.stop = next.get_token();
        {
            std::lock_guard lock(mutex_);
            if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
            cancellation_.request_stop();
            cancellation_ = std::move(next);
            pending_ = std::move(job);
            completed_.reset();
        }
        wake_.notify_one();
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::system_error&) {
        return false;
    }
}

std::optional<FormatChainCompletion> FormatChainWorker::take_completed() {
    std::lock_guard lock(mutex_);
    return std::exchange(completed_, std::nullopt);
}

void FormatChainWorker::cancel() {
    std::lock_guard lock(mutex_);
    cancellation_.request_stop();
    pending_.reset();
    completed_.reset();
}

bool FormatChainWorker::same_node_sizes(
    const GraphStore& store, const GraphSceneGeometry& geometry, const std::vector<FormatChainSize>& sizes
) noexcept {
    if (sizes.size() != store.nodes().size()) return false;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] != node_size(store.nodes()[i], geometry, i)) return false;
    }
    return true;
}

void FormatChainWorker::run() {
    for (;;) {
        Job job{};
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] { return closing_ || pending_.has_value(); });
            if (closing_) return;
            job = std::move(*pending_);
            pending_.reset();
        }

        FormatChainCompletion result{};
        result.identity = job.identity;
        try {
            auto moves = compute(job);
            if (job.stop.stop_requested()) continue;
            if (moves) {
                result.moves = std::move(*moves);
                result.sizes.reserve(job.nodes.size());
                for (const auto& node : job.nodes) result.sizes.push_back(node.size);
            } else {
                result.failed = true;
            }
        } catch (const std::bad_alloc&) {
            result.failed = true;
        } catch (const std::length_error&) {
            result.failed = true;
        }

        std::lock_guard lock(mutex_);
        if (closing_ || job.stop.stop_requested()) continue;
        completed_ = std::move(result);
        (void)::PostMessageW(job.owner, kWmAppFormatChainReady, 0, 0);
    }
}

std::optional<std::vector<NodeMoveEntry>> FormatChainWorker::compute(const Job& job) {
    const auto& nodes = job.nodes;
    const size_t n = nodes.size();
    if (n == 0 || job.stop.stop_requested()) return std::nullopt;

    const double grid_size = job.identity.grid;
    const double comp_spacing = align_to_grid_value(80.0, grid_size);
    const double layer_spacing = align_to_grid_value(64.0, grid_size);
    const double node_spacing = align_to_grid_value(32.0, grid_size);

    std::vector<double> width(n);
    std::vector<double> height(n);
    double min_orig_x = std::numeric_limits<double>::infinity();
    double min_orig_y = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        width[i] = align_to_grid_value(nodes[i].size.width, grid_size);
        height[i] = align_to_grid_value(nodes[i].size.height, grid_size);
        min_orig_x = std::min(min_orig_x, nodes[i].x);
        min_orig_y = std::min(min_orig_y, nodes[i].y);
    }

    std::vector<std::vector<size_t>> undir(n);
    for (const auto& [u, v] : job.links) {
        undir[u].push_back(v);
        undir[v].push_back(u);
    }

    // ELK traverses model nodes depth-first through their ports in insertion order.
    std::vector<int> comp_id(n, -1);
    std::vector<size_t> local_index(n);
    std::vector<std::vector<size_t>> components;
    std::vector<size_t> pending;
    for (size_t start = 0; start < n; ++start) {
        if (job.stop.stop_requested()) return std::nullopt;
        if (comp_id[start] != -1) continue;
        const int cid = static_cast<int>(components.size());
        std::vector<size_t> comp;
        pending.push_back(start);
        while (!pending.empty()) {
            const size_t u = pending.back();
            pending.pop_back();
            if (comp_id[u] != -1) continue;
            comp_id[u] = cid;
            local_index[u] = comp.size();
            comp.push_back(u);
            for (auto edge = undir[u].rbegin(); edge != undir[u].rend(); ++edge) {
                if (comp_id[*edge] == -1) pending.push_back(*edge);
            }
        }
        components.push_back(std::move(comp));
    }

    // Bucket edges per component.
    std::vector<std::vector<std::pair<size_t, size_t>>> comp_edges(components.size());
    for (const auto& [u, v] : job.links) {
        comp_edges[static_cast<size_t>(comp_id[u])].emplace_back(local_index[u], local_index[v]);
    }

    std::vector<double> layout_x(n, 0.0);
    std::vector<double> layout_y(n, 0.0);
    std::vector<std::pair<double, double>> component_sizes(components.size());
    uint64_t random_state = 1;

    for (size_t ci = 0; ci < components.size(); ++ci) {
        if (job.stop.stop_requested()) return std::nullopt;
        const auto& cnodes = components[ci];
        const size_t m = cnodes.size();
        if (m == 0u) continue;

        auto& local_edges = comp_edges[ci];
        const auto ranks = assign_format_chain_layers(m, local_edges, random_state, job.stop);
        if (!ranks) return std::nullopt;
        const auto& layer = *ranks;
        const size_t num_layers = *std::max_element(layer.begin(), layer.end()) + 1;
        std::vector<std::vector<size_t>> layers(num_layers);
        std::vector<double> local_heights;
        local_heights.reserve(m);
        for (size_t node = 0; node < m; ++node) {
            layers[layer[node]].push_back(node);
            local_heights.push_back(height[cnodes[node]]);
        }
        std::vector<size_t> incoming(m), outgoing(m);
        for (const auto& [from, to] : local_edges) {
            ++outgoing[from];
            ++incoming[to];
        }

        std::vector<double> local_y(m, 0.0);
        if (auto rows = place_format_chain_rows(layers, local_heights, local_edges, node_spacing, random_state, job.stop)) {
            local_y = std::move(*rows);
        } else {
            if (job.stop.stop_requested()) return std::nullopt;
            // Keep a bounded fallback for inputs whose long-edge expansion does
            // not fit. It packs the same layers without expanding their edges.
            std::vector<std::vector<size_t>> predecessors(m), successors(m);
            for (const auto& [from, to] : local_edges) {
                successors[from].push_back(to);
                predecessors[to].push_back(from);
            }
            const auto pack_layer = [&](size_t column, const std::vector<std::vector<size_t>>& adjacency) {
                double floor = -std::numeric_limits<double>::infinity();
                for (const auto u : layers[column]) {
                    const auto& neighbors = adjacency[u];
                    double y = 0.0;
                    if (!neighbors.empty()) {
                        double center = 0.0;
                        for (const auto v : neighbors) center += local_y[v] + local_heights[v] * 0.5;
                        y = center / static_cast<double>(neighbors.size()) - local_heights[u] * 0.5;
                    }
                    local_y[u] = std::max(y, floor);
                    floor = local_y[u] + local_heights[u] + node_spacing;
                }
            };
            for (size_t column = 0; column < num_layers; ++column) pack_layer(column, predecessors);
            for (size_t column = num_layers; column-- > 0;) pack_layer(column, successors);
        }

        std::vector<double> column_widths(num_layers, 0.0);
        for (size_t node = 0; node < m; ++node) {
            auto& column_width = column_widths[layer[node]];
            column_width = std::max(column_width, width[cnodes[node]]);
        }

        double comp_min_y = std::numeric_limits<double>::infinity();
        double comp_max_y = -std::numeric_limits<double>::infinity();
        for (size_t lu = 0; lu < m; ++lu) {
            comp_min_y = std::min(comp_min_y, local_y[lu]);
            comp_max_y = std::max(comp_max_y, local_y[lu] + height[cnodes[lu]]);
        }
        double column_x = 0.0;
        for (size_t L = 0u; L < num_layers; ++L) {
            for (size_t lu : layers[L]) {
                const size_t g = cnodes[lu];
                // Spline routing positions nodes across the layer by the ratio
                // of outgoing to total synthetic ports, before edge routing.
                const auto degree = incoming[lu] + outgoing[lu];
                const double bias = degree == 0 ? 0.5
                    : static_cast<double>(outgoing[lu]) / static_cast<double>(degree);
                layout_x[g] = column_x + (column_widths[L] - width[g]) * bias;
                layout_y[g] = local_y[lu] - comp_min_y;
            }
            column_x += column_widths[L] + (L + 1 < num_layers ? layer_spacing : 0.0);
        }
        component_sizes[ci] = {column_x, comp_max_y - comp_min_y};
    }

    if (job.stop.stop_requested()) return std::nullopt;

    // ELK's SimpleRowGraphPlacer orders equal-priority components by area.
    std::vector<size_t> order(components.size());
    std::iota(order.begin(), order.end(), 0u);
    const auto area = [&](size_t index) {
        const auto [w, h] = component_sizes[index];
        return w * h;
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return area(a) < area(b); });
    double widest = 0.0;
    double total_area = 0.0;
    for (const auto i : order) {
        widest = std::max(widest, component_sizes[i].first);
        total_area += area(i);
    }
    const double max_row_width = std::max(widest, std::sqrt(total_area) * static_cast<double>(1.6f));
    double cursor_x = 0.0, cursor_y = 0.0, row_height = 0.0;
    for (const auto i : order) {
        const auto [w, h] = component_sizes[i];
        if (cursor_x + w > max_row_width) {
            cursor_x = 0.0;
            cursor_y += row_height + comp_spacing;
            row_height = 0.0;
        }
        for (const auto node : components[i]) {
            layout_x[node] += cursor_x;
            layout_y[node] += cursor_y;
        }
        cursor_x += w + comp_spacing;
        row_height = std::max(row_height, h);
    }

    // Preserve original top-left anchor (exact match to src/renderer/helpers/graphUtils.ts:206-219).
    double min_layout_x = std::numeric_limits<double>::infinity();
    double min_layout_y = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        min_layout_x = std::min(min_layout_x, layout_x[i]);
        min_layout_y = std::min(min_layout_y, layout_y[i]);
    }
    const double offset_x = min_orig_x - min_layout_x;
    const double offset_y = min_orig_y - min_layout_y;

    std::vector<NodeMoveEntry> moves;
    moves.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const double nx = align_to_grid_value(layout_x[i] + offset_x, grid_size);
        const double ny = align_to_grid_value(layout_y[i] + offset_y, grid_size);
        if (std::abs(nx - nodes[i].x) > 1e-6 || std::abs(ny - nodes[i].y) > 1e-6) {
            moves.push_back(NodeMoveEntry{nodes[i].id, nodes[i].x, nodes[i].y, nx, ny});
        }
    }
    return moves;
}

} // namespace cn::app
