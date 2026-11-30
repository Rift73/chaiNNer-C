#pragma once

#include "node_function.hpp"

#include <map>

namespace cn::app {
class SchemaCatalog;

namespace navi {

class GraphTypeCache;

// Compiled once for the set of schemas in a catalog, including the shared input declarations.
class CatalogFunctions {
public:
    explicit CatalogFunctions(const SchemaCatalog& catalog);
    const Scope& scope() const noexcept { return *scope_; }
    const NodeFunction* find(std::string_view schema_id) const;
private:
    friend class GraphTypes;

    ScopePtr scope_;
    std::map<std::string, NodeFunction, std::less<>> functions_;
    std::shared_ptr<GraphTypeCache> graph_cache_;
};

} // namespace navi
} // namespace cn::app
