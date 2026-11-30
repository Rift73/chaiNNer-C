#include "platform/win32_app.hpp"

#include "atomic_file.hpp"
#include "authoring/number_draft.hpp"
#include "core/migrations.hpp"
#include "core/path_field_display.hpp"
#include "platform/clipboard_text.hpp"
#include "platform/editor_window_messages.hpp"
#include "platform/stock_context_menu.hpp"

#include <ole2.h>
#include <shlobj.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

namespace cn::app {
namespace {

struct HdropInfo {
    UINT count = 0;
    std::filesystem::path single_path;
};

struct LegacyDrop {
    POINT point{};
    HdropInfo info;
};

bool is_chn_extension(const std::filesystem::path& path) noexcept {
    const auto ext = path.extension().native();
    return ext.size() == 4u
        && ::CompareStringOrdinal(ext.c_str(), 4, L".chn", 4, TRUE) == CSTR_EQUAL;
}

std::optional<HdropInfo> read_hdrop_info(HDROP handle) {
    if (!handle) return std::nullopt;
    HdropInfo info{};
    info.count = ::DragQueryFileW(handle, 0xFFFFFFFFu, nullptr, 0);
    if (info.count != 1u) return info;
    const auto length = ::DragQueryFileW(handle, 0u, nullptr, 0);
    if (length == 0u) return std::nullopt;
    std::wstring value(static_cast<size_t>(length) + 1u, L'\0');
    if (::DragQueryFileW(handle, 0u, value.data(), length + 1u) != length) return std::nullopt;
    value.resize(length);
    info.single_path = std::move(value);
    return info;
}

std::optional<HdropInfo> read_hdrop_from_data_object(IDataObject* data) {
    if (!data) return std::nullopt;
    FORMATETC fmt{};
    fmt.cfFormat = CF_HDROP;
    fmt.ptd = nullptr;
    fmt.dwAspect = DVASPECT_CONTENT;
    fmt.lindex = -1;
    fmt.tymed = TYMED_HGLOBAL;
    if (data->QueryGetData(&fmt) != S_OK) return std::nullopt;
    STGMEDIUM medium{};
    if (data->GetData(&fmt, &medium) != S_OK) return std::nullopt;
    struct MediumGuard {
        STGMEDIUM& m;
        ~MediumGuard() { ::ReleaseStgMedium(&m); }
    } release_medium{medium};
    if (medium.tymed != TYMED_HGLOBAL || !medium.hGlobal) return std::nullopt;
    // ReleaseStgMedium owns medium.hGlobal; never call DragFinish on an IDataObject HDROP.
    return read_hdrop_info(reinterpret_cast<HDROP>(medium.hGlobal));
}

std::optional<LegacyDrop> read_legacy_drop(HDROP handle) {
    struct Finish {
        HDROP drop;
        ~Finish() { ::DragFinish(drop); }
    } finish{handle};
    LegacyDrop drop;
    if (!::DragQueryPoint(handle, &drop.point)) return std::nullopt;
    const auto info = read_hdrop_info(handle);
    if (!info) return std::nullopt;
    drop.info = *info;
    return drop;
}

std::string path_utf8(const std::filesystem::path& path) {
    const auto value = path.u8string();
    return {reinterpret_cast<const char*>(value.data()), value.size()};
}

std::filesystem::path native_path(std::string_view utf8) {
    return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

bool is_path_input(const InputSchema& input) noexcept {
    return input.kind == "file" || input.kind == "directory";
}

bool accepts_file_drop(const InputSchema& input, std::string_view path) {
    return !input.filetypes.empty() && file_matches_input_extensions(input, path);
}

DWORD dropped_path_attributes(const std::filesystem::path& path) {
    // Use the extended spelling only for Windows I/O. The graph keeps the dropped path.
    return ::GetFileAttributesW(cn::files::write_path(path).c_str());
}

bool reveal_path(const std::filesystem::path& path) {
    const HRESULT apartment = ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    if (FAILED(apartment) && apartment != RPC_E_CHANGED_MODE) return false;
    PIDLIST_ABSOLUTE item = nullptr;
    const HRESULT parse = ::SHParseDisplayName(path.c_str(), nullptr, &item, 0, nullptr);
    const bool ok = SUCCEEDED(parse) && item && SUCCEEDED(::SHOpenFolderAndSelectItems(item, 0, nullptr, 0));
    ::CoTaskMemFree(item);
    if (SUCCEEDED(apartment)) ::CoUninitialize();
    return ok;
}

std::wstring wide_label(std::string_view value) {
    return native_path(value).wstring();
}

} // namespace

bool Win32App::inline_slider_thumb_at(const NodeSchema& schema, const NodeRecord& node, const InputSchema& input,
    const preview::PaneRect& track, float zoom, float x, float y) const {
    if (!slider_thumb_may_hit(track, zoom, x, y)) return false;
    const auto* effective = resolve_effective_input_value(schema, node.input_data, input.id);
    const auto display = resolve_inline_slider_display(chrome_, controller_.store().document_id(),
        node.id, input, effective, true);
    const auto fraction = slider_fraction_for_value(input, display.value);
    return fraction && hit_slider_thumb(track, *fraction, zoom, display.pointer_drag, x, y);
}

std::optional<Win32App::InlineFieldHit> Win32App::inline_field_at(size_t index, float x, float y) {
    const auto& store = controller_.store();
    if (index >= store.nodes().size() || !frame_seek_bounds().contains(x, y)) return std::nullopt;
    const auto& node = store.nodes()[index];
    if (maximized_preview_) {
        if (node.id != maximized_preview_->node_id || !maximized_frame_seek_.footer.contains(x, y)) {
            return std::nullopt;
        }
        const auto* schema = editor_catalog().find(node.schema_id);
        if (!schema) return std::nullopt;
        for (const auto& row : maximized_frame_seek_.companions) {
            if (!row.layout.field.valid() || !row.layout.field.contains(x, y)) continue;
            if (const auto* input = schema->find_input(row.input_id)) {
                return InlineFieldHit{input, row.connected, {}};
            }
        }
        return std::nullopt;
    }
    const auto& geometry = synced_scene_geometry();
    if (index >= geometry.nodes().size()) return std::nullopt;
    const auto& entry = geometry.nodes()[index];
    if (entry.is_collapsed) return std::nullopt;
    const auto* schema = editor_catalog().find(node.schema_id);
    if (!schema) return std::nullopt;
    const auto viewport = canvas_screen_viewport();
    const float zoom = static_cast<float>(viewport.zoom);
    const bool editable = !node.is_locked && store.envelope().can_edit_and_save();
    for (uint32_t i = 0; i < entry.input_count; ++i) {
        const auto& port = geometry.input_ports()[entry.input_begin + i];
        if (port.schema_port_index >= schema->inputs.size()) continue;
        const auto& input = schema->inputs[port.schema_port_index];
        if (!is_inline_input(input)) continue;
        const auto layout = project_node_input_layout(entry, port, viewport);
        const bool slider = input.kind == "slider" && editable && !port.is_connected && layout.label.valid();
        const bool on_slider_thumb = slider && inline_slider_thumb_at(*schema, node, input, layout.label, zoom, x, y);
        const bool on_slider_track = slider && (layout.label.contains(x, y) || on_slider_thumb);
        if (on_slider_track || (layout.field.valid() && layout.field.contains(x, y))) {
            const auto checkbox = port.field_presentation == InputFieldPresentation::Regular && is_inline_checkbox(input)
                ? inline_checkbox_square(layout.field, zoom) : preview::PaneRect{};
            std::optional<size_t> grouped_choice;
            if (editable && !port.is_connected) {
                const auto choice = inline_choice_layout(input);
                if (port.field_presentation == InputFieldPresentation::GroupedIcons && is_inline_checkbox(input)) {
                    grouped_choice = 0u;
                } else if (choice == InlineChoiceLayout::Icons || choice == InlineChoiceLayout::Anchor) {
                    grouped_choice = inline_choice_at(input, layout.field, x, y);
                    const auto enabled = geometry.card_state(index).option_flags_for(port.schema_port_index, input.options.size());
                    if (grouped_choice && *grouped_choice < enabled.size() && !enabled[*grouped_choice]) {
                        grouped_choice.reset();
                    }
                }
            }
            return InlineFieldHit{&input, port.is_connected, checkbox, on_slider_track, on_slider_thumb, grouped_choice};
        }
    }
    return std::nullopt;
}

bool Win32App::slider_thumb_over_port(size_t node_index, float x, float y) {
    const auto field = inline_field_at(node_index, x, y);
    // A stock positioned thumb paints above the handle's halo within its own card.
    return field && field->on_slider_thumb && canvas_node_at(x, y) == node_index;
}

void Win32App::prefer_inline_slider_thumb(CanvasHitResult& hit, float x, float y) {
    if (hit.kind == CanvasHitResult::Kind::Port && slider_thumb_over_port(hit.port.node_index, x, y)) {
        const size_t node_index = hit.port.node_index;
        hit = {};
        hit.kind = CanvasHitResult::Kind::Node;
        hit.node_index = node_index;
    }
}

bool Win32App::set_node_input_path(const std::string& node_id, int input_id, std::optional<std::string> path, bool pair_ncnn) {
    auto edit = path ? AuthoringEdit::make_set_node_input(node_id, input_id, JsonValue(std::move(*path)))
                     : AuthoringEdit::make_clear_node_input(node_id, input_id);
    const auto result = controller_.apply_authoring(edit, editor_catalog(), true);
    if (!result.ok) set_notice(result.error.empty() ? "Could not set the input path." : result.error, true);
    else {
        if (result.changed) on_graph_mutated(false);
        if (pair_ncnn) probe_ncnn_companion(node_id, path ? std::optional{input_id} : std::nullopt);
    }
    return result.ok;
}

void Win32App::probe_ncnn_companion(std::string_view node_id, std::optional<int> picked_input) {
    const auto& store = controller_.store();
    if (!store.envelope().can_edit_and_save() || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    const auto index = store.find_node_index(node_id);
    if (!index) return;
    const auto& node = store.nodes()[*index];
    const auto* schema = editor_catalog().find(node.schema_id);
    if (!schema || !schema->ncnn_file_inputs || node.is_locked) return;
    const auto [param_input, bin_input] = *schema->ncnn_file_inputs;
    if (picked_input && *picked_input != param_input && *picked_input != bin_input) return;
    const auto* param = node.input_data.find(std::to_string(param_input));
    const auto* bin = node.input_data.find(std::to_string(bin_input));
    const bool param_absent = !param || param->is_null();
    const bool bin_absent = !bin || bin->is_null();
    if (!picked_input && param_absent == bin_absent) return;
    const bool from_param = picked_input ? *picked_input == param_input : !param_absent;
    const auto* source = from_param ? param : bin;
    const auto* target = from_param ? bin : param;
    if (!source || !source->is_string()) return;
    const int source_input = from_param ? param_input : bin_input;
    const int target_input = from_param ? bin_input : param_input;
    if (has_connected_input(store, *index, source_input) || has_connected_input(store, *index, target_input)) return;

    const auto& path = source->as_string();
    const auto dot = path.find_last_of('.');
    if (dot == std::string::npos || dot + 1u == path.size() || path.find('\0') != std::string::npos) return;
    const auto extension = std::string_view(path).substr(dot + 1u);
    if (!std::ranges::all_of(extension, [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'); }))
        return;
    const auto companion = path.substr(0u, dot) + (from_param ? ".bin" : ".param");
    if (companion == path || (target && target->is_string() && target->as_string() == companion)) return;

    const auto previous = target ? std::optional{*target} : std::nullopt;
    const auto document = store.document_id();
    const bool already_queued = std::ranges::any_of(ncnn_companion_probes_, [&](const auto& entry) {
        const auto& probe = entry.second;
        return probe.document == document && probe.node == node.id && probe.source_input == source_input
            && probe.source == path && probe.previous_target == previous;
    });
    if (already_queued) return;
    const auto request_id = file_worker_.enqueue_probe_path(native_path(companion));
    if (request_id != 0u) ncnn_companion_probes_.emplace(request_id, NcnnCompanionProbe{
        document, node.id, source_input, target_input, path, companion, previous});
}

void Win32App::probe_missing_ncnn_companions() {
    const auto& store = controller_.store();
    ncnn_probe_topology_revision_ = store.topology_revision();
    std::erase_if(ncnn_companion_probes_, [&](const auto& entry) { return entry.second.document != store.document_id(); });
    if (!store.envelope().can_edit_and_save()) return;
    for (const auto& node : store.nodes()) {
        const auto* schema = editor_catalog().find(node.schema_id);
        if (schema && schema->ncnn_file_inputs) probe_ncnn_companion(node.id);
    }
}

void Win32App::handle_ncnn_companion_probe(const FileWorkResult& result) {
    auto entry = ncnn_companion_probes_.extract(result.request_id);
    if (entry.empty() || !result.ok || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    const auto& probe = entry.mapped();
    const auto& store = controller_.store();
    if (probe.document != store.document_id() || !store.envelope().can_edit_and_save()) return;
    const auto index = store.find_node_index(probe.node);
    if (!index) return;
    const auto& node = store.nodes()[*index];
    const auto* schema = editor_catalog().find(node.schema_id);
    if (!schema || !schema->ncnn_file_inputs || node.is_locked) return;
    const auto pair = *schema->ncnn_file_inputs;
    if (pair != std::pair{probe.source_input, probe.target_input} && pair != std::pair{probe.target_input, probe.source_input})
        return;
    const auto* source = node.input_data.find(std::to_string(probe.source_input));
    const auto* target = node.input_data.find(std::to_string(probe.target_input));
    const auto current_target = target ? std::optional{*target} : std::nullopt;
    if (!source || !source->is_string() || source->as_string() != probe.source || current_target != probe.previous_target
        || has_connected_input(store, *index, probe.source_input) || has_connected_input(store, *index, probe.target_input)) return;
    set_node_input_path(probe.node, probe.target_input, probe.companion, false);
}

void Win32App::select_node_input_path(const std::string& node_id, int input_id) {
    const auto& store = controller_.store();
    const auto index = store.find_node_index(node_id);
    const auto catalog = editor_catalog_;
    const auto* schema = index ? catalog->find(store.nodes()[*index].schema_id) : nullptr;
    const auto* input = schema ? schema->find_input(input_id) : nullptr;
    if (!input || !is_path_input(*input) || !store.envelope().can_edit_and_save() || store.nodes()[*index].is_locked) return;
    ConnectionTypes types(store, *catalog);
    if (types.incoming_source(*index, input_id)) return;

    const uint64_t document = store.document_id();
    const auto key = schema->schema_id + "-" + std::to_string(input_id);
    const auto* effective = resolve_effective_input_value(*schema, store.nodes()[*index].input_data, input_id);
    const std::string current = effective ? effective->as_string() : std::string{};
    const auto path = browse_inline_input_path(*input, current, last_input_directory(key));
    if (!path || path->empty() || document != store.document_id()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    if (set_node_input_path(node_id, input_id, *path)) {
        remember_input_directory(key, input->kind == "directory" ? *path
            : std::string(parent_directory_path(*path, 1)));
    }
}

std::string Win32App::last_input_directory(std::string_view key) const {
    const auto* history = get_settings_storage_value(settings_, "lastDirectories");
    const auto* directory = history ? history->find(key) : nullptr;
    return directory ? directory->as_string() : std::string{};
}

void Win32App::remember_input_directory(std::string key, std::string directory) {
    if (directory.empty()) return;
    const auto* stored = get_settings_storage_value(settings_, "lastDirectories");
    if (const auto* prior = stored ? stored->find(key) : nullptr; prior && prior->as_string() == directory) return;
    JsonValue updated = stored && stored->is_object() ? *stored : JsonValue::make_object();
    updated.set(std::move(key), JsonValue(std::move(directory)));
    ::cn::app::set_settings_storage_value(settings_, "lastDirectories", std::move(updated));
    if (!isolated_settings_load_pending_ && isolated_settings_error_.empty()) schedule_settings_save();
}

bool Win32App::can_extract_inline_input_value(std::string_view node_id, int input_id) const {
    return can_extract_input_value(controller_.store(), editor_catalog(), node_id, input_id);
}

void Win32App::extract_inline_input_value(const std::string& node_id, int input_id) {
    AuthoringAction action;
    action.kind = AuthoringAction::Kind::ApplyEdit;
    action.edit = AuthoringEdit::make_extract_input_value(node_id, input_id);
    dispatch_authoring_actions({std::move(action)});
}

void Win32App::show_inline_text_context_menu(size_t index, const InputSchema& input, POINT screen_point) {
    const auto& store = controller_.store();
    if (index >= store.nodes().size()) return;
    const auto catalog = editor_catalog_;
    const auto& node = store.nodes()[index];
    const auto* schema = catalog ? catalog->find(node.schema_id) : nullptr;
    if (!schema || input.kind != "text") return;

    const uint64_t document = store.document_id();
    const std::string node_id = node.id;
    const int input_id = input.id;
    const bool multiline = input.multiline;
    const bool has_handle = input.has_handle;

    ConnectionTypes types(store, *catalog);
    const bool connected = types.incoming_source(index, input_id).has_value();
    std::string display_text;
    if (connected) {
        std::string number_text;
        display_text = types.connected_text(index, input_id, number_text);
    } else if (const auto* saved = resolve_effective_input_value(*schema, node.input_data, input_id);
               saved && saved->is_string()) {
        display_text = saved->as_string();
    }

    const bool editable = store.envelope().can_edit_and_save() && !node.is_locked && !connected;
    const bool can_extract = !connected && has_handle && !multiline
        && can_extract_inline_input_value(node_id, input_id);

    enum : UINT { CopyText = 1, PasteText, ExtractText, CopyOverride };
    std::vector<StockContextMenuItem> menu{
        graph_context_item(CopyText, "inputs.text.copyText", "Copy Text", "MdContentCopy", !display_text.empty()),
        graph_context_item(PasteText, "inputs.text.paste", "Paste", "MdContentPaste", editable),
    };
    menu.emplace_back();
    if (has_handle && !multiline) {
        menu.push_back(graph_context_item(ExtractText, "inputs.extractValueIntoNode", "Extract value into node",
            "CgArrowsExpandUpLeft", can_extract));
        menu.emplace_back();
    }
    menu.push_back(graph_context_item(CopyOverride, "inputs.copyInputOverrideId", "Copy Input Override Id",
        "MdContentCopy", is_uuid_string(node_id)));

    const UINT choice = track_graph_context_menu(screen_point, menu);
    if (!choice || document != store.document_id() || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }

    const auto current_index = store.find_node_index(node_id);
    if (!current_index) return;
    const auto current_catalog = editor_catalog_;
    const auto& current_node = store.nodes()[*current_index];
    const auto* current_schema = current_catalog ? current_catalog->find(current_node.schema_id) : nullptr;
    const auto* current_input = current_schema ? current_schema->find_input(input_id) : nullptr;
    if (!current_input || current_input->kind != "text" || current_input->multiline != multiline) return;

    if (choice == CopyText || choice == CopyOverride) {
        if (choice == CopyOverride) display_text = "#" + node_id + ":" + std::to_string(input_id);
        if (!write_clipboard_utf8_text(hwnd_, display_text)) {
            set_notice("Could not access the Windows clipboard.", true);
        }
        return;
    }

    if (choice == ExtractText) {
        if (can_extract_inline_input_value(node_id, input_id)) {
            extract_inline_input_value(node_id, input_id);
        }
        return;
    }

    if (choice == PasteText) {
        if (!store.envelope().can_edit_and_save() || current_node.is_locked
            || ConnectionTypes(store, *current_catalog).incoming_source(*current_index, input_id).has_value()) {
            return;
        }
        if (auto clip = read_clipboard_text(hwnd_)) {
            InlineNodeEditor::apply_pasted_text(*this, {document, node_id, input_id}, std::move(*clip));
        }
    }
}

bool Win32App::show_inline_field_context_menu(size_t index, float x, float y, POINT screen_point) {
    const auto field = inline_field_at(index, x, y);
    if (!field) return false;
    if (field->input->kind == "number" || field->input->kind == "slider") {
        show_inline_number_context_menu(index, *field, screen_point);
        return true;
    }
    if (field->input->kind == "text") {
        show_inline_text_context_menu(index, *field->input, screen_point);
        return true;
    }
    if (!is_path_input(*field->input)) return false;
    const auto& store = controller_.store();
    const auto& node = store.nodes()[index];
    const auto* schema = editor_catalog().find(node.schema_id);
    if (!schema) return false;
    const auto kind = classify_input_kind(field->input->kind);
    const bool directory = kind == InputEditorKind::Directory;
    const int input_id = field->input->id;
    const auto* saved = node.input_data.find(std::to_string(input_id));
    const auto schema_index = schema->find_input_index(input_id);
    if (!schema_index) return false;
    const auto& card_state = synced_scene_geometry().card_state(index);
    const auto resolved = resolve_path_field_display(*schema, node, *field->input, *schema_index, field->connected, card_state);
    const std::string path(resolved.full_path);
    const bool editable_document = store.envelope().can_edit_and_save();
    const bool enabled = editable_document && !node.is_locked && !field->connected;
    const bool can_clear = editable_document && saved && saved->is_string() && !saved->as_string().empty();
    const auto node_id = node.id;
    const uint64_t document = store.document_id();
    enum : UINT { Pick = 1, Reveal, CopyName, CopyPath, Clear, Extract, CopyOverride };

    const bool has_path = !path.empty();
    std::vector<StockContextMenuItem> menu{
        graph_context_item(Pick, directory ? "inputs.directory.selectDirectory" : "inputs.file.selectFile",
            directory ? "Select a directory..." : "Select a file...",
            directory ? "BsFolderPlus" : "BsFileEarmarkPlus", enabled),
        {},
        graph_context_item(Reveal, directory ? "inputs.directory.openInFileExplorer" : "inputs.file.openInFileExplorer",
            "Open in File Explorer", "MdFolder", has_path),
    };
    if (!directory) {
        menu.push_back(graph_context_item(CopyName, "inputs.file.copyFileName", "Copy File Name",
            "MdContentCopy", has_path));
    }
    menu.push_back(graph_context_item(CopyPath,
        directory ? "inputs.directory.copyFullDirectoryPath" : "inputs.file.copyFullFilePath",
        directory ? "Copy Full Directory Path" : "Copy Full File Path", "MdContentCopy", has_path));
    menu.emplace_back();
    menu.push_back(graph_context_item(Clear, directory ? "inputs.directory.clear" : "inputs.file.clear",
        "Clear", "CloseIcon", can_clear));
    menu.emplace_back();
    if (directory && field->input->has_handle) {
        menu.push_back(graph_context_item(Extract, "inputs.extractValueIntoNode", "Extract value into node",
            "CgArrowsExpandUpLeft", can_extract_inline_input_value(node_id, input_id)));
        menu.emplace_back();
    }
    menu.push_back(graph_context_item(CopyOverride, "inputs.copyInputOverrideId", "Copy Input Override Id",
        "MdContentCopy", is_uuid_string(node_id)));
    const UINT command = track_graph_context_menu(screen_point, menu);
    if (!command || document != store.document_id() || closing_for_render_release_ || destroy_window_called_
        || fatal_exit_pending_) return true;
    if (command == Pick) select_node_input_path(node_id, input_id);
    else if (command == Clear) {
        AuthoringAction action;
        action.kind = AuthoringAction::Kind::ApplyEdit;
        action.edit = AuthoringEdit::make_clear_stored_path(node_id, input_id);
        dispatch_authoring_actions({std::move(action)});
    } else if (command == Extract) extract_inline_input_value(node_id, input_id);
    else if (command == CopyOverride) {
        if (!write_clipboard_text(hwnd_, wide_label("#" + node_id + ":" + std::to_string(input_id)))) {
            set_notice("Could not access the Windows clipboard.", true);
        }
    }
    else if (!path.empty()) {
        const auto native = native_path(path);
        if (command == Reveal && !reveal_path(native)) {
            set_notice("Could not reveal the input path in File Explorer.", true);
        } else if (command == CopyName || command == CopyPath) {
            const auto text = command == CopyName ? native.stem().wstring() : native.wstring();
            if (!write_clipboard_text(hwnd_, text)) set_notice("Could not access the Windows clipboard.", true);
        }
    }
    return true;
}

void Win32App::show_inline_number_context_menu(size_t index, InlineFieldHit field, POINT screen_point) {
    const auto& store = controller_.store();
    const auto catalog = editor_catalog_;
    const auto& node = store.nodes()[index];
    const auto& input = *field.input;
    const auto* schema = catalog->find(node.schema_id);
    if (!schema) return;
    const auto* saved = resolve_effective_input_value(*schema, node.input_data, input.id);
    const bool slider = input.kind == "slider";
    const auto id = node.id;
    const uint64_t document = store.document_id();
    const int input_id = input.id;
    const bool editable = store.envelope().can_edit_and_save() && !node.is_locked && !field.connected
        && (!maximized_preview_ || InlineNodeEditor::locate(*this, {document, id, input_id}));
    std::string value;
    if (field.connected) {
        const auto typed = ConnectionTypes(store, *catalog).assigned_input(index, input_id);
        if (const auto* n = std::get_if<double>(&typed.literal)) value = format_js_number(*n);
        else if (slider && input.default_value.is_number()) value = format_js_number(input.default_value.as_number());
    } else if (saved && saved->is_number()) {
        value = slider ? format_js_number(saved->as_number()) : format_number_for_input(input, saved->as_number());
    }
    if (const auto* draft = chrome_.find_number_draft({document, id, input_id});
        editable && draft && draft->matches_effective(saved)) {
        if (slider) {
            const double number = ecmascript_string_to_number(draft->text);
            if (std::isfinite(number)) value = format_js_number(number);
            else if (std::isnan(number)) value = "NaN";
            else value = number < 0.0 ? "-Infinity" : "Infinity";
        } else {
            value = draft->text;
        }
    }
    enum : UINT { Copy = 1, Paste, Extract, Override };
    std::vector<StockContextMenuItem> menu{
        graph_context_item(Copy, "inputs.number.copyText", "Copy Number", "MdContentCopy", !value.empty()),
        graph_context_item(Paste, "inputs.number.paste", "Paste", "MdContentPaste", editable),
    };
    menu.emplace_back();
    if (input.has_handle) {
        menu.push_back(graph_context_item(Extract, "inputs.extractValueIntoNode", "Extract value into node",
            "CgArrowsExpandUpLeft", editable && can_extract_inline_input_value(id, input_id)));
        menu.emplace_back();
    }
    menu.push_back(graph_context_item(Override, "inputs.copyInputOverrideId", "Copy Input Override Id",
        "MdContentCopy", is_uuid_string(id)));
    const UINT command = track_graph_context_menu(screen_point, menu);
    if (!command || document != store.document_id() || closing_for_render_release_ || destroy_window_called_
        || fatal_exit_pending_) return;
    if (command == Copy || command == Override) {
        const auto text = command == Copy ? value : "#" + id + ":" + std::to_string(input_id);
        if (!write_clipboard_text(hwnd_, wide_label(text))) set_notice("Could not access the Windows clipboard.", true);
    } else if (command == Paste) {
        const auto text = read_clipboard_utf8_text(hwnd_);
        if (!text) return;
        // Numeric clipboard text follows JavaScript Number, independently of draft calculations.
        if (const auto number = parse_pasted_number(input, *text)) {
            inline_node_editor_.apply_pasted_number(*this, document, id, input_id, *number);
        }
    } else if (command == Extract) {
        extract_inline_input_value(id, input_id);
    }
}

class ExplorerDropTarget final : public IDropTarget {
public:
    enum class TargetKind : uint8_t {
        None,
        InputField,
        Canvas,
    };

    struct ResolvedTarget {
        TargetKind kind = TargetKind::None;
        size_t node_index = 0;
        const NodeSchema* schema = nullptr;
        const InputSchema* input = nullptr;
        bool input_eligible = false;
    };

    explicit ExplorerDropTarget(Win32App* owner) noexcept : owner_(owner) {}

    void detach() noexcept {
        owner_ = nullptr;
        leave_drag_image();
    }

    STDMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (::IsEqualIID(riid, IID_IUnknown) || ::IsEqualIID(riid, IID_IDropTarget)) {
            *ppv = static_cast<IDropTarget*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    STDMETHODIMP_(ULONG) AddRef() override {
        return ref_count_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    }

    STDMETHODIMP_(ULONG) Release() override {
        const ULONG remaining = ref_count_.fetch_sub(1u, std::memory_order_acq_rel) - 1u;
        if (remaining == 0u) {
            delete this;
        }
        return remaining;
    }

    STDMETHODIMP DragEnter(IDataObject* data, DWORD key_state, POINTL pt, DWORD* effect) override {
        if (!effect) return E_INVALIDARG;
        leave_drag_image();
        if (!owner_) {
            *effect = DROPEFFECT_NONE;
            return S_OK;
        }
        POINT point{pt.x, pt.y};
        owner_->on_explorer_drag_enter(data, key_state, point, *effect);
        if (owner_ && owner_->explorer_drag_.has_hdrop) {
            // Explorer supplies the drag image. The drop target keeps the Shell
            // drag image manager in sync with its resolved effect and position.
            if (!drag_image_helper_) {
                (void)::CoCreateInstance(CLSID_DragDropHelper, nullptr, CLSCTX_INPROC_SERVER,
                    IID_PPV_ARGS(drag_image_helper_.GetAddressOf()));
            }
            if (owner_ && drag_image_helper_) {
                drag_image_active_ = SUCCEEDED(drag_image_helper_->DragEnter(owner_->hwnd_, data, &point, *effect));
                if (!owner_) leave_drag_image();
            }
        }
        return S_OK;
    }

    STDMETHODIMP DragOver(DWORD key_state, POINTL pt, DWORD* effect) override {
        if (!effect) return E_INVALIDARG;
        if (!owner_) {
            *effect = DROPEFFECT_NONE;
            return S_OK;
        }
        POINT point{pt.x, pt.y};
        owner_->on_explorer_drag_over(key_state, point, *effect);
        if (drag_image_active_) (void)drag_image_helper_->DragOver(&point, *effect);
        return S_OK;
    }

    STDMETHODIMP DragLeave() override {
        leave_drag_image();
        if (owner_) {
            owner_->on_explorer_drag_leave();
        }
        return S_OK;
    }

    STDMETHODIMP Drop(IDataObject* data, DWORD key_state, POINTL pt, DWORD* effect) override {
        if (!effect) return E_INVALIDARG;
        if (!owner_) {
            *effect = DROPEFFECT_NONE;
            return S_OK;
        }
        POINT point{pt.x, pt.y};
        owner_->on_explorer_drop(data, key_state, point, *effect);
        if (std::exchange(drag_image_active_, false)) {
            if (data) {
                (void)drag_image_helper_->Drop(data, &point, *effect);
            } else {
                (void)drag_image_helper_->DragLeave();
            }
        }
        return S_OK;
    }

    static bool is_canvas_drop_point(const Win32App& app, float x, float y) noexcept {
        if (!app.hwnd_ || app.maximized_preview_ || app.is_any_modal_open()
            || app.closing_for_render_release_ || app.destroy_window_called_ || app.fatal_exit_pending_) {
            return false;
        }
        return app.canvas_bounds().contains(x, y)
            && app.canvas_control_at(x, y) == CanvasControlAction::None
            && !app.minimap_at(x, y);
    }

    // Resolves the exact stock drop target hierarchy at client pixel (x, y) with zero disk I/O:
    //   1. Direct hit on an inline file/directory input field (FileInput / DirectoryInput)
    //   2. Node-body forwarding to a node's unique kind=="file" input (Node.tsx getSingleFileInput)
    //   3. Canvas fallback (ReactFlowBox.tsx: .chn open or primaryInput node creation)
    static ResolvedTarget resolve_target(Win32App& app, float x, float y) {
        if (!is_canvas_drop_point(app, x, y)) {
            return {};
        }
        const auto& store = app.controller_.store();
        const auto& catalog = app.editor_catalog();
        const auto viewport = app.canvas_screen_viewport();
        const auto& geometry = app.synced_scene_geometry();
        if (const auto hit = hit_test_node(geometry, viewport, x, y, app.canvas_hit_height())) {
            const auto& node = store.nodes()[*hit];
            if (!is_note_schema(node.schema_id) && !is_breakpoint_node(node)) {
                const auto* schema = catalog.find(node.schema_id);
                const auto field = app.inline_field_at(*hit, x, y);
                const InputSchema* chosen = field && is_path_input(*field->input) ? field->input : nullptr;
                if (!chosen && schema && std::ranges::count(schema->inputs, "file", &InputSchema::kind) == 1) {
                    chosen = &*std::ranges::find(schema->inputs, "file", &InputSchema::kind);
                }
                if (chosen && schema) {
                    const bool connected = field && field->input == chosen
                        ? field->connected
                        : has_connected_input(store, *hit, chosen->id);
                    const bool eligible = !node.is_locked
                        && store.envelope().can_edit_and_save()
                        && !connected;
                    return {TargetKind::InputField, *hit, schema, chosen, eligible};
                }
            }
        }
        return {TargetKind::Canvas, 0u, nullptr, nullptr, false};
    }

    static DWORD evaluate_drag_effect(Win32App& app, POINT screen_pt, DWORD allowed_effects) {
        if (!app.explorer_drag_.active || !app.explorer_drag_.has_hdrop || !app.hwnd_) {
            return DROPEFFECT_NONE;
        }
        POINT client_pt = screen_pt;
        if (!::ScreenToClient(app.hwnd_, &client_pt)) {
            return DROPEFFECT_NONE;
        }
        const auto target = resolve_target(app, static_cast<float>(client_pt.x), static_cast<float>(client_pt.y));
        if (target.kind == TargetKind::None) {
            return DROPEFFECT_NONE;
        }
        if (target.kind == TargetKind::InputField) {
            // Matches FileInput.tsx / DirectoryInput.tsx / Node.tsx: locked, connected, or view-only -> 'none', else 'copy'.
            if (!target.input_eligible) {
                return DROPEFFECT_NONE;
            }
            if ((allowed_effects & DROPEFFECT_COPY) != 0u) return DROPEFFECT_COPY;
            if ((allowed_effects & DROPEFFECT_LINK) != 0u) return DROPEFFECT_LINK;
            return DROPEFFECT_NONE;
        }
        // On view-only documents, canvas drops can still open a single .chn file, but cannot create nodes.
        if (!app.controller_.store().envelope().can_edit_and_save() && !app.explorer_drag_.single_is_chn) {
            return DROPEFFECT_NONE;
        }
        // Matches ReactFlowBox.tsx onDragOver (`dropEffect = 'move'`) when permitted by the drag source;
        // on actual Drop we always return DROPEFFECT_COPY/NONE so Explorer never deletes/moves source files.
        if ((allowed_effects & DROPEFFECT_MOVE) != 0u) return DROPEFFECT_MOVE;
        if ((allowed_effects & DROPEFFECT_COPY) != 0u) return DROPEFFECT_COPY;
        if ((allowed_effects & DROPEFFECT_LINK) != 0u) return DROPEFFECT_LINK;
        return DROPEFFECT_NONE;
    }

    static bool apply_drop_at(Win32App& app, const HdropInfo& drop, float x, float y, bool defer_chn_open) {
        if (!is_canvas_drop_point(app, x, y)) return false;
        app.pane_search_.dismiss();
        if (!app.inline_node_editor_.finish_for_command(app)) return false;

        const auto target = resolve_target(app, x, y);
        if (target.kind == TargetKind::None) return false;

        if (target.kind == TargetKind::InputField) {
            if (!target.input_eligible) return false;
            const auto& store = app.controller_.store();
            const auto& node = store.nodes()[target.node_index];
            const InputSchema* chosen = target.input;
            const bool directory = chosen->kind == "directory";
            if (drop.count != 1u) {
                app.show_editor_error_toast(
                    directory
                        ? app.translate_format(
                            "inputs.directory.onlyOneDirectory",
                            "Only one directory is accepted by {{label}}.",
                            {{"label", chosen->label}})
                        : app.translate_format(
                            "node.onlyOneFile",
                            "Only one file is accepted by {{label}}.",
                            {{"label", chosen->label}}));
                return false;
            }
            const DWORD attributes = dropped_path_attributes(drop.single_path);
            if (attributes == INVALID_FILE_ATTRIBUTES) {
                app.set_notice("The dropped path is unavailable.", true);
                return false;
            }
            const bool is_directory = (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0u;
            const auto path = path_utf8(drop.single_path);
            if (directory && !is_directory) {
                app.show_editor_error_toast(
                    app.translate_format(
                        "inputs.directory.dropDirectory",
                        "Drop a directory onto {{label}}, not a file.",
                        {{"label", chosen->label}}));
                return false;
            }
            if (!directory && (is_directory || !accepts_file_drop(*chosen, path))) {
                app.show_editor_error_toast(chosen->label + " does not accept "
                    + path_utf8(drop.single_path.extension()) + " files.");
                return false;
            }
            const std::string node_id = node.id;
            const std::string dir_key = target.schema->schema_id + "-" + std::to_string(chosen->id);
            const int input_id = chosen->id;
            if (app.set_node_input_path(node_id, input_id, path)) {
                if (directory) {
                    app.remember_input_directory(dir_key, path);
                }
                return true;
            }
            return false;
        }

        if (drop.count == 1u) {
            const DWORD attributes = dropped_path_attributes(drop.single_path);
            if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0u) {
                if (is_chn_extension(drop.single_path)) {
                    if (defer_chn_open && app.hwnd_) {
                        app.pending_dropped_open_path_ = drop.single_path;
                        ::PostMessageW(app.hwnd_, kWmAppDroppedOpenPath, 0, 0);
                    } else {
                        app.begin_document_transition(Win32App::PendingAfterSave::Kind::OpenPath, drop.single_path);
                    }
                    return true;
                }
                if (!app.controller_.store().envelope().can_edit_and_save()) {
                    const auto& reason = app.controller_.store().envelope().read_only_reason;
                    app.set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
                    return false;
                }
                const auto& catalog = app.editor_catalog();
                const auto viewport = app.canvas_screen_viewport();
                const auto path = path_utf8(drop.single_path);
                for (const auto& id : catalog.schema_order()) {
                    const auto* schema = catalog.find(id);
                    if (!schema) continue;
                    for (const auto& input : schema->inputs) {
                        if (input.kind != "file" || !input.primary_input || !accepts_file_drop(input, path)) continue;
                        AuthoringAction action;
                        action.kind = AuthoringAction::Kind::ApplyEdit;
                        action.edit = AuthoringEdit::make_add_node(id,
                            viewport.screen_to_world_x(x) - 100.0, viewport.screen_to_world_y(y) - 100.0,
                            {}, true, {{input.id, JsonValue(path)}});
                        app.dispatch_authoring_actions({std::move(action)});
                        return true;
                    }
                }
            }
        }
        app.pending_canvas_drop_warning_document_ = app.controller_.store().document_id();
        app.pending_canvas_drop_warning_arrival_ = app.next_editor_alert_arrival_++;
        // The outer editor loop presents alerts after Explorer's Drop callback returns.
        ::PostMessageW(app.hwnd_, WM_NULL, 0, 0);
        return false;
    }

private:
    ~ExplorerDropTarget() = default;

    void leave_drag_image() noexcept {
        if (std::exchange(drag_image_active_, false)) (void)drag_image_helper_->DragLeave();
    }

    std::atomic<ULONG> ref_count_{1u};
    Win32App* owner_ = nullptr;
    Microsoft::WRL::ComPtr<IDropTargetHelper> drag_image_helper_;
    bool drag_image_active_ = false;
};

void Win32App::install_explorer_drop_target() {
    if (!hwnd_ || explorer_drop_target_) return;
    auto* target = new ExplorerDropTarget(this);
    if (SUCCEEDED(::RegisterDragDrop(hwnd_, target))) {
        explorer_drop_target_ = target;
        return;
    }
    target->detach();
    target->Release();
    ::DragAcceptFiles(hwnd_, TRUE);
}

void Win32App::revoke_explorer_drop_target() noexcept {
    clear_explorer_drag_state();
    if (!explorer_drop_target_) return;
    explorer_drop_target_->detach();
    if (hwnd_) {
        (void)::RevokeDragDrop(hwnd_);
    }
    explorer_drop_target_->Release();
    explorer_drop_target_ = nullptr;
}

void Win32App::clear_explorer_drag_state() noexcept {
    explorer_drag_ = {};
}

void Win32App::on_explorer_drag_enter(IDataObject* data, DWORD /*key_state*/, POINT screen_pt, DWORD& effect) {
    const DWORD allowed = effect;
    clear_explorer_drag_state();
    if (startup_splash_active_ || startup_failure_exit_pending_) {
        effect = DROPEFFECT_NONE;
        return;
    }
    if (auto info = read_hdrop_from_data_object(data); info && info->count > 0u) {
        explorer_drag_.active = true;
        explorer_drag_.has_hdrop = true;
        explorer_drag_.count = info->count;
        explorer_drag_.single_path = std::move(info->single_path);
        explorer_drag_.single_is_chn = explorer_drag_.count == 1u && is_chn_extension(explorer_drag_.single_path);
    }
    effect = ExplorerDropTarget::evaluate_drag_effect(*this, screen_pt, allowed);
}

void Win32App::on_explorer_drag_over(DWORD /*key_state*/, POINT screen_pt, DWORD& effect) {
    if (startup_splash_active_ || startup_failure_exit_pending_) {
        effect = DROPEFFECT_NONE;
        return;
    }
    const DWORD allowed = effect;
    effect = ExplorerDropTarget::evaluate_drag_effect(*this, screen_pt, allowed);
}

void Win32App::on_explorer_drag_leave() noexcept {
    clear_explorer_drag_state();
}

void Win32App::on_explorer_drop(IDataObject* data, DWORD /*key_state*/, POINT screen_pt, DWORD& effect) {
    const DWORD allowed = effect;
    effect = DROPEFFECT_NONE;
    if (startup_splash_active_ || startup_failure_exit_pending_) {
        clear_explorer_drag_state();
        return;
    }

    std::optional<HdropInfo> drop = read_hdrop_from_data_object(data);
    if (!drop && explorer_drag_.active && explorer_drag_.has_hdrop) {
        drop = HdropInfo{explorer_drag_.count, explorer_drag_.single_path};
    }
    clear_explorer_drag_state();

    if (!drop || drop->count == 0u || !hwnd_) {
        return;
    }
    POINT client_pt = screen_pt;
    if (!::ScreenToClient(hwnd_, &client_pt)) {
        return;
    }
    const bool applied = ExplorerDropTarget::apply_drop_at(
        *this,
        *drop,
        static_cast<float>(client_pt.x),
        static_cast<float>(client_pt.y),
        /*defer_chn_open=*/true
    );
    if (applied) {
        if ((allowed & DROPEFFECT_COPY) != 0u) effect = DROPEFFECT_COPY;
        else if ((allowed & DROPEFFECT_LINK) != 0u) effect = DROPEFFECT_LINK;
    }
    submit_frame_if_changed(false);
}

void Win32App::process_pending_dropped_open_path() {
    if (!pending_dropped_open_path_) return;
    const std::filesystem::path path = std::exchange(pending_dropped_open_path_, std::nullopt).value();
    if (startup_splash_active_ || startup_failure_exit_pending_ || maximized_preview_ || is_any_modal_open()
        || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    begin_document_transition(PendingAfterSave::Kind::OpenPath, path);
}

void Win32App::on_drop_files(HDROP handle) {
    const auto drop = read_legacy_drop(handle);
    if (!drop || drop->info.count == 0u) return;
    (void)ExplorerDropTarget::apply_drop_at(
        *this,
        drop->info,
        static_cast<float>(drop->point.x),
        static_cast<float>(drop->point.y),
        /*defer_chn_open=*/false
    );
}

} // namespace cn::app
