#pragma once

#include "authoring/graph_authoring.hpp"
#include "core/dependencies.hpp"

#include <array>
#include <span>

namespace cn::app {

struct PanePaletteCandidate {
    const NodeSchema* schema;
    bool suggested;
    bool operator==(const PanePaletteCandidate&) const = default;
};

struct PanePaletteRow {
    std::string name;
    std::string icon;
    std::string schema_id; // Empty for section headings.
    std::array<float, 3> accent{};
    bool favorite = false;
    std::vector<std::pair<int, JsonValue>> initial_inputs;
    bool favorites_heading = false;
};

struct PanePaletteRows {
    std::vector<PanePaletteRow> rows;
    std::optional<size_t> selected;
};

// The caller retains the immutable catalog while its popup uses the returned schema pointers.
std::vector<PanePaletteCandidate> pane_palette_candidates(const GraphStore& store, const SchemaCatalog& catalog,
                                                           const std::optional<PortRef>& anchor);
PanePaletteRows search_pane_palette(const SchemaCatalog& catalog, std::span<const PanePaletteCandidate> candidates,
                                    std::span<const std::string> favorites, std::string_view query,
                                    const FeatureStateMap* feature_states = nullptr);

// On selection revalidate against the current graph and commit the new node plus wire in one edit.
std::optional<AuthoringEdit> pane_palette_edit(const GraphStore& store, const SchemaCatalog& catalog,
                                              const std::optional<PortRef>& anchor, const PanePaletteRow& row,
                                              double x, double y, std::string& error);

} // namespace cn::app
