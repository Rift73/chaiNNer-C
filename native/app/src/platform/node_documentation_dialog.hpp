#pragma once

#include "platform/editor_shell.hpp"

#include <windows.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

class I18nTranslator;
struct InputSchema;
class SchemaCatalog;
struct UiChromeState;
struct FontAtlas;

// Genuine native Win32 modal implementing stock NodeDocumentationModal.tsx:
// - Exact stock modal geometry (calc(100% - 7.5rem) -> [60, 60, 1480, 880] at 1600x1000 DIP)
// - Left 256 DIP searchable categorized node list with MiniSearch-equivalent scoring & highlight
// - Right scrollable rich documentation + live interactive isolated NodeExample card
// - Preserved selection/search across header re-opens, targeted open from node context menu,
//   clickable internal SchemaLinks with back history, external link click handling, and Esc close.
class NodeDocumentationDialog {
public:
    using NoticeCallback = std::function<void(std::string message, bool is_error)>;
    using PathPickerCallback = std::function<std::optional<std::string>(
        HWND owner, std::string_view schema_id, const InputSchema& input, std::string_view current_path)>;

    NodeDocumentationDialog();
    ~NodeDocumentationDialog();
    NodeDocumentationDialog(const NodeDocumentationDialog&) = delete;
    NodeDocumentationDialog& operator=(const NodeDocumentationDialog&) = delete;

    void set_catalog(std::shared_ptr<const SchemaCatalog> catalog);
    void set_theme(const EditorShellTheme& theme);
    void set_translator(const I18nTranslator& translator);
    void set_image_unavailable_caption(std::string_view caption);
    void set_editor_scale(float scale);
    void set_notice_callback(NoticeCallback callback);
    void set_path_picker_callback(PathPickerCallback callback);

    // Opens the documentation modal owned by `owner`.
    // - If `schema_id` is supplied, opens directly to that node (clearing search if filtered out).
    // - If `schema_id` is nullopt, preserves the previous selection and search query.
    void open(HWND owner, HINSTANCE instance, EditorShell& shell, const UiChromeState& chrome,
              const FontAtlas& font, std::optional<std::string_view> schema_id = std::nullopt);
    void close();
    void destroy() noexcept;

    bool is_open() const noexcept;
    void sync_owner_bounds();
    void restore_focus();
    bool translate_message(const MSG& msg);

    const std::string& selected_schema_id() const noexcept;
    const std::string& search_query() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
