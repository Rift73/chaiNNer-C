#include "platform/win32_app.hpp"
#include "core/connection_types.hpp"
#include "platform/stock_context_menu.hpp"
#include "render/note_node.hpp"
#include "render/text_shaper.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

namespace cn::app {
namespace {

enum Command : UINT {
    Copy = 1, Duplicate, ResetInputs, ResetConnections, ResetAll,
    Enable, Disable, Skip, ToggleLock, ClearCache, Delete, Documentation, Reload, PreviewClip,
};

enum NoteBodyCommand : UINT {
    NoteCopyText = 1,
    NotePasteText = 2,
};

bool write_unicode_text_to_clipboard(HWND owner, std::string_view utf8_text) noexcept {
    const Utf8ToUtf16Result decoded = decode_utf8_to_utf16_checked(utf8_text, /*single_line=*/false, 4u * 1024u * 1024u);
    const size_t bytes = (decoded.utf16.size() + 1u) * sizeof(wchar_t);
    HGLOBAL hmem = ::GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (!hmem) return false;
    void* dst = ::GlobalLock(hmem);
    if (!dst) {
        ::GlobalFree(hmem);
        return false;
    }
    if (!decoded.utf16.empty()) {
        std::memcpy(dst, decoded.utf16.data(), decoded.utf16.size() * sizeof(wchar_t));
    }
    static_cast<wchar_t*>(dst)[decoded.utf16.size()] = L'\0';
    ::GlobalUnlock(hmem);

    if (!::OpenClipboard(owner)) {
        ::GlobalFree(hmem);
        return false;
    }
    if (!::EmptyClipboard() || !::SetClipboardData(CF_UNICODETEXT, hmem)) {
        ::CloseClipboard();
        ::GlobalFree(hmem);
        return false;
    }
    ::CloseClipboard();
    return true;
}

std::optional<std::string> read_unicode_text_from_clipboard(HWND owner) {
    if (::IsClipboardFormatAvailable(CF_UNICODETEXT) == FALSE) {
        return std::nullopt;
    }
    if (!::OpenClipboard(owner)) {
        return std::nullopt;
    }
    HANDLE data = ::GetClipboardData(CF_UNICODETEXT);
    if (!data) {
        ::CloseClipboard();
        return std::nullopt;
    }
    const auto* wide = static_cast<const wchar_t*>(::GlobalLock(data));
    if (!wide) {
        ::CloseClipboard();
        return std::nullopt;
    }
    const size_t max_chars = ::GlobalSize(data) / sizeof(wchar_t);
    size_t len = 0u;
    while (len < max_chars && wide[len] != L'\0') ++len;
    std::string utf8 = encode_utf16_to_utf8(std::wstring_view(wide, len));
    ::GlobalUnlock(data);
    ::CloseClipboard();
    return utf8;
}

constexpr std::array<std::string_view, 7> kClearableSchemas = {
    "chainner:tensorrt:upscale_image", "chainner:tensorrt:load_engine",
    "chainner:migraphx:upscale_image", "chainner:migraphx:load_program",
    "chainner:pytorch:upscale_image_vosr", "chainner:pytorch:upscale_image_kandinsky",
    "chainner:pytorch:upscale_image",
};

std::optional<int> clip_output(const GraphStore& store, const SchemaCatalog& catalog, const NodeRecord& node) {
    const auto index = store.find_node_index(node.id);
    const auto* schema = catalog.find(node.schema_id);
    if (!index || !schema) return std::nullopt;
    ConnectionTypes types(store, catalog);
    for (const auto& output : schema->outputs) {
        if (!output.has_handle) continue;
        const auto type = types.output(*index, output.id);
        if (!type.unavailable && type.domains == kTypeVideoClip) return output.id;
    }
    return std::nullopt;
}

} // namespace

void Win32App::set_node_mode(const std::string& node_id, NodeMode mode) {
    const auto& store = controller_.store();
    const auto* node = store.find_node(node_id);
    if (!node || !store.envelope().can_edit_and_save()) return;
    const auto& catalog = editor_catalog();
    const auto state = node_mode_state(*node, catalog.find(node->schema_id), catalog);
    if ((mode == NodeMode::Disabled && !state.can_disable) || (mode == NodeMode::Skipped && !state.can_skip)) return;
    const auto toggle = AuthoringEdit::make_batch({
        AuthoringEdit::make_set_node_property(node_id, NodeAuthoringProperty::Disabled, JsonValue(mode == NodeMode::Disabled)),
        AuthoringEdit::make_set_node_property(node_id, NodeAuthoringProperty::Passthrough, JsonValue(mode == NodeMode::Skipped)),
    });
    const auto result = controller_.apply_authoring(toggle, catalog, true);
    if (!result.ok) set_notice(result.error.empty() ? "Could not change the node mode." : result.error, true);
    else if (result.changed) on_graph_mutated(false);
}

bool Win32App::apply_node_context_edit(const AuthoringEdit& edit, bool selection_may_change) {
    if (!controller_.store().envelope().can_edit_and_save()) return false;
    const auto result = controller_.apply_authoring(edit, editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not apply graph edit." : result.error, true);
    } else if (result.changed) {
        on_graph_mutated(selection_may_change);
    }
    return result.ok;
}

void Win32App::show_node_context_menu(std::string node_id, POINT screen_point, bool opened_by_keyboard) {
    const auto& store = controller_.store();
    const auto* node = store.find_node(node_id);
    if (!node) return;
    if (is_breakpoint_node(*node)) {
        show_breakpoint_context_menu(std::move(node_id), screen_point);
        return;
    }
    const uint64_t document = store.document_id();
    const bool editable = store.envelope().can_edit_and_save();
    const auto& catalog = editor_catalog();
    const auto* schema = catalog.find(node->schema_id);
    const auto mode = node_mode_state(*node, schema, catalog);
    const bool clear = std::ranges::find(kClearableSchemas, std::string_view(node->schema_id)) != kClearableSchemas.end();
    const auto can_preview = [&] {
        const auto* live = live_catalog();
        return store.envelope().can_run() && cached_exec_snap_.lifecycle == BackendLifecycle::Ready
            && cached_exec_snap_.exec_status == ExecutionStatus::Ready && !cached_dep_snap_.mutation_in_progress
            && live && live->find(kClipPreviewSchemaId);
    };
    std::vector<StockContextMenuItem> menu;
    menu.reserve(14);
    const auto item = [&](UINT cmd, std::string_view key, std::string_view label, std::string_view icon, bool enabled = true) {
        menu.push_back(graph_context_item(cmd, key, label, icon, enabled));
    };
    item(Copy, "nodeMenu.copy", "Copy", "CopyIcon");
    item(Duplicate, "nodeMenu.duplicate", "Duplicate", "CopyIcon", editable);
    menu.emplace_back();
    auto reset = graph_context_item(0, "nodeMenu.resetNode", "Reset Node", "CloseIcon", editable);
    reset.submenu_style = StockContextSubmenuStyle::HoverAttached;
    reset.children = {
        graph_context_item(ResetInputs, "nodeMenu.resetInputs", "Reset Inputs", "CloseIcon", editable && schema),
        graph_context_item(ResetConnections, "nodeMenu.resetConnections", "Reset Connections", "CloseIcon", editable),
        graph_context_item(ResetAll, "nodeMenu.resetAll", "Reset All", "CloseIcon", editable && schema),
    };
    menu.push_back(std::move(reset));
    menu.emplace_back();
    if (mode.has_switch()) {
        if (node->is_disabled || node->is_passthrough) item(Enable, "nodeMenu.enable", "Enable", "MdPlayArrow", editable);
        if (!node->is_disabled) item(Disable, "nodeMenu.disable", "Disable", "MdPlayDisabled", editable);
        if (mode.can_skip && (node->is_disabled || !node->is_passthrough)) {
            item(Skip, "nodeMenu.skip", "Skip", "IoMdFastforward", editable);
        }
    }
    if (node->is_locked) item(ToggleLock, "nodeMenu.unlock", "Unlock", "UnlockIcon", editable);
    else item(ToggleLock, "nodeMenu.lock", "Lock", "LockIcon", editable);
    if (clip_output(store, catalog, *node)) item(PreviewClip, "nodeMenu.previewClip", "Preview", "BsEyeFill", can_preview());
    if (is_automatic_source(node_id)) item(Reload, "nodeMenu.refreshPreview", "Refresh Preview", "RepeatIcon");
    if (clear) item(ClearCache, "nodeMenu.clear", "Clear", "CloseIcon", cached_exec_snap_.lifecycle == BackendLifecycle::Ready);
    // As useNodeMenu.tsx and the Delete key: a locked node can be deleted.
    item(Delete, "nodeMenu.delete", "Delete", "DeleteIcon", editable);
    menu.emplace_back();
    item(Documentation, "nodeMenu.openDocumentation", "Open Documentation", "BsFillJournalBookmarkFill", schema != nullptr);
    const auto picked = static_cast<Command>(track_graph_context_menu(screen_point, menu, opened_by_keyboard));

    if (store.document_id() != document || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    node = store.find_node(node_id);
    if (!node) return;
    switch (picked) {
        case Copy:
            if (node->selected) action_copy();
            else copy_nodes({node_id});
            break;
        case Duplicate:
            action_duplicate(false, std::vector{node_id});
            break;
        case ResetInputs:
        case ResetConnections:
        case ResetAll: {
            const bool inputs = picked != ResetConnections;
            const bool connections = picked != ResetInputs;
            if (apply_node_context_edit(AuthoringEdit::make_reset_node(node_id, inputs, connections), connections) && inputs) {
                reset_node_context_outputs(std::span{&node_id, 1u});
            }
            break;
        }
        case Enable:
        case Disable:
        case Skip:
            set_node_mode(node_id, picked == Disable ? NodeMode::Disabled : picked == Skip ? NodeMode::Skipped : NodeMode::Enabled);
            break;
        case ToggleLock:
            apply_node_context_edit(AuthoringEdit::make_set_node_locked(node_id, !node->is_locked));
            break;
        case ClearCache:
            if (cached_exec_snap_.lifecycle == BackendLifecycle::Ready) backend_.clear_node_cache(node_id);
            break;
        case Reload:
            reload_automatic_source(node_id);
            break;
        case Delete:
            apply_node_context_edit(AuthoringEdit::make_delete_nodes({node_id}), true);
            break;
        case Documentation:
            request_node_documentation(node->schema_id);
            break;
        case PreviewClip:
            if (can_preview()) {
                if (const auto output = clip_output(store, editor_catalog(), *node)) {
                    ScopedRunRequest request{{BackendRunPartKind::UpTo, node_id}};
                    request.preview_clip_output = *output;
                    action_run(std::move(request));
                }
            }
            break;
        default:
            break;
    }
}

void Win32App::show_selected_nodes_context_menu(POINT screen_point, bool opened_by_keyboard) {
    const auto& store = controller_.store();
    const uint64_t document = store.document_id();
    const uint64_t selection = store.selection_revision();
    const auto selected = store.selected_node_ids();
    if (selected.empty()) return;

    const bool editable = store.envelope().can_edit_and_save();
    const auto& catalog = editor_catalog();
    bool enableable = false;
    bool disableable = false;
    bool has_defaults = false;
    for (const size_t i : store.selected_node_indices()) {
        const auto& node = store.nodes()[i];
        const auto* schema = catalog.find(node.schema_id);
        has_defaults |= schema && !is_breakpoint_node(node);
        if (node_mode_state(node, schema, catalog).can_disable) {
            enableable |= node.is_disabled;
            disableable |= !node.is_disabled;
        }
    }

    auto reset = graph_context_item(0, "nodesMenu.resetNodes", "Reset Nodes", "CloseIcon", editable);
    reset.submenu_style = StockContextSubmenuStyle::HoverAttached;
    reset.children = {
        graph_context_item(ResetInputs, "nodesMenu.resetInputs", "Reset Inputs", "CloseIcon", editable && has_defaults),
        graph_context_item(ResetConnections, "nodesMenu.resetConnections", "Reset Connections", "CloseIcon", editable),
        graph_context_item(ResetAll, "nodesMenu.resetAll", "Reset All", "CloseIcon", editable),
    };
    const std::array menu{
        graph_context_item(Copy, "nodesMenu.copy", "Copy", "CopyIcon"),
        graph_context_item(Duplicate, "nodesMenu.duplicate", "Duplicate", "CopyIcon", editable),
        StockContextMenuItem{},
        std::move(reset),
        StockContextMenuItem{},
        graph_context_item(Enable, "nodesMenu.enableAll", "Enable All", "MdPlayArrow", editable && enableable),
        graph_context_item(Disable, "nodesMenu.disableAll", "Disable All", "MdPlayDisabled", editable && disableable),
        StockContextMenuItem{},
        graph_context_item(Delete, "nodesMenu.delete", "Delete", "DeleteIcon", editable),
    };
    const auto picked = static_cast<Command>(track_graph_context_menu(screen_point, menu, opened_by_keyboard));
    if (store.document_id() != document || store.selection_revision() != selection
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;

    switch (picked) {
        case Copy:
            copy_nodes(selected);
            break;
        case Duplicate:
            action_duplicate(false, selected);
            break;
        case ResetInputs:
        case ResetConnections:
        case ResetAll: {
            const bool inputs = picked != ResetConnections;
            const bool connections = picked != ResetInputs;
            const auto& current_catalog = editor_catalog();
            std::vector<AuthoringEdit> edits;
            std::vector<std::string> breakpoints;
            std::vector<std::string> reset_outputs;
            for (const size_t i : store.selected_node_indices()) {
                const auto& node = store.nodes()[i];
                if (is_breakpoint_node(node)) {
                    if (connections) breakpoints.push_back(node.id);
                    continue;
                }
                const bool reset_inputs = inputs && current_catalog.find(node.schema_id);
                if (reset_inputs) reset_outputs.push_back(node.id);
                if (reset_inputs || connections) edits.push_back(AuthoringEdit::make_reset_node(node.id, reset_inputs, connections));
            }
            // Remove chosen breakpoints first so subsequent node resets can prune orphan routes.
            if (!breakpoints.empty()) edits.insert(edits.begin(), AuthoringEdit::make_delete_nodes(std::move(breakpoints)));
            if (!edits.empty() && apply_node_context_edit(AuthoringEdit::make_batch(std::move(edits)), connections)
                && !reset_outputs.empty()) reset_node_context_outputs(reset_outputs);
            break;
        }
        case Enable:
        case Disable: {
            const bool disabled = picked == Disable;
            const auto& current_catalog = editor_catalog();
            std::vector<AuthoringEdit> edits;
            for (const size_t i : store.selected_node_indices()) {
                const auto& node = store.nodes()[i];
                if (node.is_disabled == disabled) continue;
                if (node_mode_state(node, current_catalog.find(node.schema_id), current_catalog).can_disable) {
                    edits.push_back(AuthoringEdit::make_set_node_property(node.id, NodeAuthoringProperty::Disabled, JsonValue(disabled)));
                }
            }
            if (!edits.empty()) apply_node_context_edit(AuthoringEdit::make_batch(std::move(edits)));
            break;
        }
        case Delete:
            apply_node_context_edit(AuthoringEdit::make_delete_nodes(selected), true);
            break;
        default:
            break;
    }
}

void Win32App::reset_node_context_outputs(std::span<const std::string> nodes) {
    for (const auto& id : nodes) {
        backend_.clear_node_cache(id);
        if (const auto source = automatic_sources_.find(id); source != automatic_sources_.end()) {
            revoke_automatic_source_preview(id, source->second);
        } else {
            controller_.invalidate_runtime_output_types(id);
            preview_host_.invalidate_source_preview(id);
        }
    }
    poll_preview_updates_for_render();
    force_present_ = true;
}

void Win32App::show_note_body_context_menu(std::string node_id, POINT screen_point) {
    const auto& store = controller_.store();
    const auto* node = store.find_node(node_id);
    if (!node || !is_note_schema(node->schema_id)) return;
    const uint64_t document = store.document_id();
    const bool editable = store.envelope().can_edit_and_save() && !node->is_locked;
    const bool has_clip_text = ::IsClipboardFormatAvailable(CF_UNICODETEXT) != FALSE;

    const std::array menu{
        graph_context_item(NoteCopyText, "inputs.text.copyText", "Copy Text", "MdContentCopy"),
        graph_context_item(NotePasteText, "inputs.text.paste", "Paste", "MdContentPaste", editable && has_clip_text),
    };
    const auto picked = static_cast<NoteBodyCommand>(track_graph_context_menu(screen_point, menu));

    if (store.document_id() != document || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    node = store.find_node(node_id);
    if (!node || !is_note_schema(node->schema_id)) return;

    if (picked == NoteCopyText) {
        const std::string_view text = resolve_note_text(*node);
        if (!write_unicode_text_to_clipboard(hwnd_, text)) {
            set_notice("Could not copy note text to the clipboard.", true);
        }
    } else if (picked == NotePasteText) {
        if (!store.envelope().can_edit_and_save() || node->is_locked) return;
        const auto clip = read_unicode_text_from_clipboard(hwnd_);
        if (!clip.has_value() || clip->empty()) return;
        std::string normalized = normalize_note_newlines(*clip);
        if (normalized.empty()) return;
        const auto res = controller_.apply_authoring(
            AuthoringEdit::make_set_node_input(node_id, 0, JsonValue(std::move(normalized))),
            editor_catalog(),
            true
        );
        if (!res.ok) {
            set_notice(res.error.empty() ? "Could not paste note text." : res.error, true);
        } else if (res.changed) {
            on_graph_mutated(false);
        }
    }
}

void Win32App::request_node_documentation(std::string_view schema_id) {
    action_open_documentation(schema_id);
}

} // namespace cn::app
