#pragma once

#include "authoring/pane_palette.hpp"
#include "core/filter_library_model.hpp"
#include "platform/editor_shell.hpp"

namespace cn::app {

// Child pane menu keeps focus in the main editor window while the graph stays live underneath.
class PaneSearchPopup {
public:
    using Choose = std::function<void(PanePaletteRow)>;

    PaneSearchPopup();
    ~PaneSearchPopup();
    PaneSearchPopup(const PaneSearchPopup&) = delete;
    PaneSearchPopup& operator=(const PaneSearchPopup&) = delete;

    bool show(HWND owner, HINSTANCE instance, POINT client_origin, const preview::PaneRect& canvas, float scale,
              const EditorShellTheme& theme, std::shared_ptr<const SchemaCatalog> catalog,
              std::vector<PanePaletteCandidate> candidates, std::span<const std::string> favorites, Choose choose);
    void dismiss(bool return_focus = false);
    void destroy() noexcept;
    bool visible() const noexcept;
    // The popup's bounds in the owner's client coordinates; empty while hidden.
    preview::PaneRect bounds() const noexcept;
    bool translate_message(const MSG& message);
    void set_translator(const I18nTranslator& translator);
    void set_candidates(std::shared_ptr<const SchemaCatalog> catalog, std::vector<PanePaletteCandidate> candidates);
    void set_feature_states(std::shared_ptr<const FeatureStateMap> feature_states);
    // The Filter Library's group under the nodes: "Available to install" hits from the loaded catalog
    // (filter_install_hits) and "Add filter...". `open` gets the chosen entry's identifier (empty for
    // Add filter); no callback, no group.
    void set_filter_library(std::shared_ptr<const FilterCatalog> catalog, std::function<void(std::string)> open);
    void layout(const preview::PaneRect& canvas, float scale);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
