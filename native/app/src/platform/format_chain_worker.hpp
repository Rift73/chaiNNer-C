#pragma once

#include "core/graph_store.hpp"
#include "platform/editor_window_messages.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cn::app {

class GraphSceneGeometry;

struct FormatChainIdentity {
    uint64_t document_id;
    uint64_t graph_state;
    uint64_t geometry_revision;
    uint64_t catalog_revision;
    double grid;

    bool operator==(const FormatChainIdentity&) const = default;
};

struct FormatChainSize {
    double width;
    double height;

    bool operator==(const FormatChainSize&) const = default;
};

struct FormatChainCompletion {
    FormatChainIdentity identity;
    std::vector<FormatChainSize> sizes;
    std::vector<NodeMoveEntry> moves;
    bool failed = false;
};

class FormatChainWorker {
public:
    ~FormatChainWorker();

    bool request(HWND owner, const GraphStore& store, const GraphSceneGeometry& geometry, FormatChainIdentity identity);
    std::optional<FormatChainCompletion> take_completed();
    void cancel();

    static bool same_node_sizes(
        const GraphStore& store, const GraphSceneGeometry& geometry, const std::vector<FormatChainSize>& sizes
    ) noexcept;

private:
    // Only plain graph data can cross the worker boundary.
    struct Node {
        std::string id;
        double x;
        double y;
        FormatChainSize size;
    };

    struct Job {
        HWND owner;
        FormatChainIdentity identity;
        std::vector<Node> nodes;
        std::vector<std::pair<size_t, size_t>> links;
        std::stop_token stop;
    };

    static std::optional<std::vector<NodeMoveEntry>> compute(const Job& job);
    void run();

    std::condition_variable wake_;
    std::mutex mutex_;
    std::optional<Job> pending_;
    std::optional<FormatChainCompletion> completed_;
    std::stop_source cancellation_{std::nostopstate};
    std::thread thread_;
    bool closing_ = false;
};

} // namespace cn::app
