#include "authoring/pane_palette.hpp"

#include "authoring/catalog_query.hpp"
#include "authoring/uuid.hpp"
#include "core/connection_types.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace cn::app {
namespace {

struct PortMatch {
    int id;
    bool suggested;
};

class PalettePorts {
public:
    PalettePorts(const GraphStore& store, const SchemaCatalog& catalog, const PortRef& anchor)
        : types_(store, catalog), from_output_(anchor.direction == PortDirection::Output) {
        const auto index = store.find_node_index(anchor.node_id);
        if (!index) return;
        const auto& node = store.nodes()[*index];
        const auto* schema = catalog.find(node.schema_id);
        if (!schema || node.is_locked) return;
        if (from_output_) {
            const auto* port = schema->find_output(anchor.port_id);
            if (!port || !port->has_handle) return;
            anchor_type_ = types_.connectable_output(*index, port->id);
            anchor_iterated_ = types_.output_is_iterated(*index, port->id);
            valid_ = !anchor_type_.unavailable;
            return;
        }
        input_ = schema->find_input(anchor.port_id);
        if (!input_ || !input_->has_handle) return;
        anchor_type_ = types_.expected_input(*index, *input_);
        anchor_iterated_ = is_iterated_input(*schema, input_->id);
        anchor_auto_ = is_auto_iterable(*schema);
        valid_ = true;
    }

    std::optional<PortMatch> first(const NodeSchema& candidate) const {
        if (!valid_) return std::nullopt;
        if (from_output_) {
            for (const auto& input : candidate.inputs) {
                if (!input.has_handle || (!is_auto_iterable(candidate)
                    && is_iterated_input(candidate, input.id) != anchor_iterated_)) continue;
                if (types_.assignable(anchor_type_, types_.default_input(candidate, input), input)) {
                    return PortMatch{input.id, input.suggest};
                }
            }
        } else {
            const bool auto_producer = is_auto_iterable(candidate);
            for (const auto& output : candidate.outputs) {
                if (!output.has_handle) continue;
                const bool iterated = is_iterated_output(candidate, output.id);
                if (!anchor_auto_ && ((iterated && !anchor_iterated_)
                    || (!iterated && anchor_iterated_ && !auto_producer))) continue;
                if (types_.assignable(types_.default_output(candidate, output), anchor_type_, *input_, true)) {
                    return PortMatch{output.id, output.suggest};
                }
            }
        }
        return std::nullopt;
    }

private:
    ConnectionTypes types_;
    bool from_output_;
    bool valid_ = false;
    ConnectionType anchor_type_;
    const InputSchema* input_ = nullptr;
    bool anchor_iterated_ = false;
    bool anchor_auto_ = false;
};

std::optional<std::vector<std::pair<int, JsonValue>>> suggestion_inputs(
    const NodeSchema& schema, const NodeSpecialSuggestion& suggestion, std::string_view query) {
    if (std::ranges::equal(query, suggestion.query, [](unsigned char a, unsigned char b) {
            return std::tolower(a) == std::tolower(b);
        })) return suggestion.inputs;
    if (!suggestion.parse_input || !query.starts_with(suggestion.query)) return std::nullopt;
    const auto* input = schema.find_input(*suggestion.parse_input);
    if (!input || input->kind != "number") return std::nullopt;
    auto remainder = query.substr(suggestion.query.size());
    const auto first = remainder.find_first_not_of(" \r\n\t");
    if (first == std::string_view::npos) return std::nullopt;
    remainder.remove_prefix(first);
    if (remainder.starts_with('+')) remainder.remove_prefix(1);
    double value = 0.0;
    const auto parsed = std::from_chars(remainder.data(), remainder.data() + remainder.size(), value);
    if (parsed.ec != std::errc{} || !std::isfinite(value)) return std::nullopt;
    auto result = suggestion.inputs;
    const auto overridden = std::ranges::find(result, input->id, &std::pair<int, JsonValue>::first);
    if (overridden != result.end()) overridden->second = JsonValue(value);
    else result.emplace_back(input->id, JsonValue(value));
    return result;
}

PanePaletteRow make_row(const SchemaCatalog& catalog, const NodeSchema& schema, bool favorite) {
    std::array<float, 3> accent{};
    catalog.resolve_accent_color(schema.schema_id, accent[0], accent[1], accent[2]);
    return {schema.name.empty() ? SchemaCatalog::fallback_display_name(schema.schema_id) : schema.name,
            schema.icon, schema.schema_id, accent, favorite, {}};
}

void append_group(std::vector<PanePaletteRow>& result, PanePaletteRow heading, std::vector<PanePaletteRow>& items) {
    if (items.empty()) return;
    result.push_back(std::move(heading));
    result.insert(result.end(), std::make_move_iterator(items.begin()), std::make_move_iterator(items.end()));
}

} // namespace

std::vector<PanePaletteCandidate> pane_palette_candidates(const GraphStore& store, const SchemaCatalog& catalog,
                                                           const std::optional<PortRef>& anchor) {
    std::optional<PalettePorts> ports;
    if (anchor) ports.emplace(store, catalog, *anchor);
    const auto schemas = list_catalog_nodes(catalog);
    std::vector<PanePaletteCandidate> result;
    result.reserve(schemas.size());
    for (const auto* schema : schemas) {
        if (!ports) result.push_back({schema, false});
        else if (const auto port = ports->first(*schema)) result.push_back({schema, port->suggested});
    }
    return result;
}

PanePaletteRows search_pane_palette(const SchemaCatalog& catalog, std::span<const PanePaletteCandidate> candidates,
                                    std::span<const std::string> favorites, std::string_view query,
                                    const FeatureStateMap* feature_states) {
    const std::unordered_set<std::string_view> favorite_ids(favorites.begin(), favorites.end());
    std::vector<PanePaletteRow> special;
    std::vector<PanePaletteRow> suggested;
    std::vector<PanePaletteRow> starred;
    struct CategoryRows {
        std::string_view id;
        std::vector<PanePaletteRow> items;
    };
    std::vector<CategoryRows> category_rows;
    std::unordered_map<std::string_view, size_t> category_indices;
    std::string_view best_schema;
    double best_score = -std::numeric_limits<double>::infinity();
    const StockNodeSearchQuery search_query(query);
    const StockPaneSearchRanking ranking(query);
    const auto feature_enabled = [feature_states](const std::string& id) {
        if (!feature_states) return false;
        const auto state = feature_states->find(id);
        return state != feature_states->end() && state->second.enabled;
    };

    for (const auto& candidate : candidates) {
        const auto& schema = *candidate.schema;
        const bool favorite = favorite_ids.contains(schema.schema_id);
        for (const auto& preset : schema.suggestions) {
            if (auto values = suggestion_inputs(schema, preset, query)) {
                auto row = make_row(catalog, schema, favorite);
                if (!preset.name.empty()) row.name = preset.name;
                row.initial_inputs = std::move(*values);
                special.push_back(std::move(row));
            }
        }
        if (!search_query.matches(catalog, schema)) continue;
        if (ranking.rankable()) {
            const bool available = std::ranges::all_of(schema.features, feature_enabled);
            const double weighted = available ? ranking.score(schema) * (favorite ? 2.0 : 1.0) : 0.0;
            if (weighted > best_score) {
                best_score = weighted;
                best_schema = schema.schema_id;
            }
        }
        auto row = make_row(catalog, schema, favorite);
        if (favorite) starred.push_back(row);
        if (candidate.suggested) suggested.push_back(row);
        const auto [index, inserted] = category_indices.try_emplace(schema.category, category_rows.size());
        if (inserted) category_rows.push_back({schema.category, {}});
        category_rows[index->second].items.push_back(std::move(row));
    }

    PanePaletteRows result;
    special.insert(special.end(), std::make_move_iterator(suggested.begin()), std::make_move_iterator(suggested.end()));
    append_group(result.rows, {"Suggested", "VscLightbulbAutofix", {}, {0.0f, 0.65f, 0.77f}, false, {}}, special);
    append_group(result.rows, {"Favorites", "StarIcon", {}, {0.84f, 0.62f, 0.18f}, false, {}, true}, starred);
    for (auto& category : category_rows) {
        const auto* info = catalog.find_category(category.id);
        const auto accent = info ? std::array{info->r, info->g, info->b} : category.items.front().accent;
        append_group(result.rows, {info ? info->name : SchemaCatalog::fallback_display_name(category.id),
            info ? info->icon : std::string{}, {}, accent, false, {}}, category.items);
    }
    for (size_t i = 0; i < result.rows.size(); ++i) {
        const auto& id = result.rows[i].schema_id;
        if (id.empty()) continue;
        if (!result.selected) result.selected = i;
        if (!best_schema.empty() && id == best_schema) {
            result.selected = i;
            break;
        }
    }
    return result;
}

std::optional<AuthoringEdit> pane_palette_edit(const GraphStore& store, const SchemaCatalog& catalog,
                                              const std::optional<PortRef>& anchor, const PanePaletteRow& row,
                                              double x, double y, std::string& error) {
    if (!store.envelope().can_edit_and_save()) {
        error = "This chain is view-only.";
        return std::nullopt;
    }
    const auto* schema = catalog.find(row.schema_id);
    if (!schema || schema->deprecated) {
        error = "This node is no longer available in the editor catalog.";
        return std::nullopt;
    }
    if (!anchor) return AuthoringEdit::make_add_node(row.schema_id, x, y, {}, true, row.initial_inputs);

    const PalettePorts ports(store, catalog, *anchor);
    const auto fit = ports.first(*schema);
    if (!fit) {
        error = "This node no longer has a compatible port for the connection.";
        return std::nullopt;
    }
    const std::string id = generate_uuid_v4();
    const bool from_output = anchor->direction == PortDirection::Output;
    const PortRef added{id, fit->id, from_output ? PortDirection::Input : PortDirection::Output};
    std::vector<AuthoringEdit> edits;
    edits.push_back(AuthoringEdit::make_add_node(row.schema_id, x, y, id, true, row.initial_inputs));
    edits.push_back(from_output ? AuthoringEdit::make_connect_ports(*anchor, added)
                               : AuthoringEdit::make_connect_ports(added, *anchor));
    return AuthoringEdit::make_batch(std::move(edits));
}

} // namespace cn::app
