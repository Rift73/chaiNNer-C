#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "authoring/graph_authoring.hpp"
#include "authoring/number_draft.hpp"
#include "render/inline_node_fields.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

namespace cn::app {

class Win32App;
class GraphSceneGeometry;
struct Viewport;
struct NodeGeometryEntry;
enum class NoteEditorMode : uint8_t;

// Owns one native EDIT while a graph field has keyboard focus.
class InlineNodeEditor {
public:
    bool on_click(Win32App& app, size_t node_index, float x, float y, bool double_click);
    bool on_header_click(Win32App& app, size_t node_index, float x, float y, bool double_click);
    bool apply_pasted_number(Win32App& app, uint64_t document, const std::string& node, int input, double value);
    bool begin_frame_seek_number(Win32App& app, std::string node, const preview::PaneRect& bounds,
                                 int64_t frame, int step_direction = 0);
    bool owns_edit(HWND hwnd) const noexcept { return edit_ && edit_ == hwnd; }
    bool on_slider_motion(Win32App& app, float x, bool release);
    bool on_number_stepper_motion(Win32App& app, float x, float y, bool release);
    bool on_choice_release(Win32App& app, float x, float y);
    void on_capture_lost(Win32App& app);
    void on_canvas_focus_lost(Win32App& app);
    bool on_canvas_key(Win32App& app, WPARAM key, bool backwards);
    bool translate_message(Win32App& app, const MSG& msg);
    bool on_command(Win32App& app, WPARAM command, HWND sender);
    bool on_timer(Win32App& app, UINT_PTR timer);
    HBRUSH edit_brush(HWND sender, HDC dc) const noexcept;
    bool flush(Win32App& app, bool snapshot = false);
    bool finish_for_command(Win32App& app, bool keep_invalid_number = true);
    bool finish_for_snapshot(Win32App& app, bool keep_invalid_number = true);
    bool has_pending_number_edits(Win32App& app) const;
    void finish(Win32App& app, bool restore_focus = false);
    void discard(Win32App& app);
    void synchronize(Win32App& app);
    void append_keyboard_focus(Win32App& app, FrameScene& scene) const;

private:
    friend class Win32App;
    struct Target {
        uint64_t document = 0;
        std::string node;
        int input = -1;
        bool operator==(const Target&) const = default;
    };
    struct Field {
        const InputSchema* input = nullptr;
        const JsonValue* effective = nullptr;
        preview::PaneRect bounds;
        preview::PaneRect track;
        bool is_note = false;
        preview::PaneRect cutout{};
        bool icon_toggle = false;
        float stroke = 0.0f; // The field's border width in screen pixels.
        bool is_grouped_choice() const noexcept;
        std::optional<size_t> selected_grouped_choice() const noexcept;
    };
    struct PressedField {
        Target target;
        std::optional<JsonValue> option_value;
        std::optional<size_t> grouped_choice = std::nullopt;
    };
    struct NoteModeButton {
        uint64_t document;
        std::string node;
        NoteEditorMode mode;
        bool operator==(const NoteModeButton&) const noexcept = default;
    };
    using PressedControl = std::variant<PressedField, NoteModeButton>;
    struct NumberField {
        NumberDraftRules rules;
        JsonValue effective;
        preview::PaneRect bounds;
        preview::PaneRect edit_bounds;
    };
    enum class NumberCommit { Delayed, Final, Enter, SeekStep, Snapshot };
    enum class FieldScope { ActiveView, Document };

    static Viewport screen_viewport(const Win32App& app);
    static preview::PaneRect canvas_bounds(const Win32App& app);
    static std::optional<Field> locate(Win32App& app, const Target& target, const GraphSceneGeometry* geometry = nullptr);
    static std::optional<Field> locate(Win32App& app, uint64_t document, std::string_view node, int input,
        const GraphSceneGeometry* geometry, FieldScope scope);
    static void select_input_node(Win32App& app, const NodeRecord& node);
    static bool apply(Win32App& app, const Target& target, std::optional<JsonValue> value,
                      uint64_t coalesce = 0);
    static std::optional<AuthoringEdit> value_edit(Win32App& app, const Target& target, const Field& field,
        std::optional<JsonValue> value, uint64_t coalesce, bool staged = false);
    static void apply_pasted_text(Win32App& app, const Target& target, std::wstring text);
    bool apply_accessible_value(Win32App& app, const Target& target,
        std::wstring_view text, std::optional<double> number);
    static bool apply_edit(Win32App& app, const AuthoringEdit& edit);
    static void set_note_mode(Win32App& app, const NodeRecord& node, NoteEditorMode mode);
    static bool apply_linked_value(Win32App& app, const NodeRecord& node, const NodeSchema& schema,
        const InputGroupControlSchema& group, const JsonValue& value, uint64_t coalesce = 0);
    static std::optional<AuthoringEdit> linked_value_edit(const NodeRecord& node, const NodeSchema& schema,
        const InputGroupControlSchema& group, const JsonValue& value, uint64_t coalesce, bool staged = false);
    static void toggle_linked_group(Win32App& app, const NodeRecord& node, const NodeSchema& schema,
        const NodeGeometryEntry& entry, const InputGroupControlSchema& group);
    bool advance(Win32App& app, bool backwards);
    void click_field(Win32App& app, const Target& target, const Field& field,
                     float x, float y, bool double_click, bool track);
    bool begin(Win32App& app, const Target& target, const Field& field, bool select_text);
    bool begin_name(Win32App& app, Target target, std::string_view name);
    static preview::PaneRect name_edit_bounds(Win32App& app, const Target& target);
    static preview::PaneRect image_name_bounds(Win32App& app, const Target& target, bool editing);
    static void activate(Win32App& app, const Target& target, const Field& field);
    static void choose(Win32App& app, const Target& target, const Field& field);
    static std::optional<NodeSelectedInputState> choice_state(Win32App& app, const Target& target);
    static bool choose_option(Win32App& app, const Target& target, const JsonValue& value, bool require_visible_list = false);
    bool on_choice_key(Win32App& app, WPARAM key, const Target& target, const Field& field);
    void press_choice(Win32App& app, const Target& target, const Field& field, float x, float y);
    void capture_control_press(Win32App& app, PressedControl press);
    void cancel_control_press(Win32App& app);
    const Target* number_target() const noexcept;
    static std::optional<NumberField> locate_number(Win32App& app, const Target& target);
    bool write_number_text(std::string_view text);
    bool step_draft(Win32App& app, double steps);
    void set_slider_number_preview(Win32App& app, std::optional<double> value);
    bool on_active_stepper_click(Win32App& app, float x, float y);
    void begin_number_stepper(Win32App& app, int direction);
    void end_number_stepper(Win32App& app, bool auto_publish);
    bool focus_slider_track(Win32App& app, const Target& target, const Field& field, bool keyboard = true);
    bool on_slider_key(Win32App& app, WPARAM key);
    void begin_slider(Win32App& app, const Target& target, const Field& field, float x, bool reset);
    void finish_slider(Win32App& app, bool commit);
    void schedule_publish(Win32App& app);
    void cancel_publish(Win32App& app);
    bool publish(Win32App& app, bool final);
    bool publish_number(Win32App& app, NumberCommit commit);
    bool commit_number_drafts(Win32App& app, const Target* active = nullptr, NumberDraftValue active_value = {});
    bool publish_name(Win32App& app);
    static bool matches_invalid_number(const Win32App& app, const Target& target) noexcept;
    static void clear_invalid_number(Win32App& app, const Target& target);
    bool has_stock_edit_context_menu() const noexcept;
    void show_edit_context_menu(Win32App& app, POINT screen_point);
    static LRESULT CALLBACK edit_context_menu_proc(HWND edit, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR context);
    void remove_invalid_characters(Win32App& app);
    void hide_invalid_character_hint(Win32App& app);
    bool uses_theme_colors() const noexcept;
    RgbaColor fill_under(Win32App& app, float x) const;
    void sync_themed_colors(const ThemePalette& theme, const RgbaColor& bg);
    bool finish_command_edit(Win32App& app, bool keep_invalid_number, bool snapshot);
    void close(Win32App& app, bool restore_focus);
    void position(Win32App& app, const Field& field);
    void position(Win32App& app, const preview::PaneRect& inner, float font_px, float zoom,
                  const preview::PaneRect& cutout = {}, bool text_box = false);

    HWND edit_ = nullptr;
    HFONT font_ = nullptr;
    HBRUSH brush_ = nullptr;
    int font_height_ = 0;
    int font_ascent_ = 0; // GDI ascent and line height of font_, in pixels.
    int font_line_ = 0;
    RECT edit_rect_{};
    preview::PaneRect maximized_edit_layout_;
    std::optional<BYTE> maximized_edit_alpha_;
    std::optional<RECT> edit_clip_; // No region when unclipped, an empty region when wholly outside the canvas.
    RECT edit_cutout_{};
    COLORREF themed_bg_ = 0;
    COLORREF themed_fg_ = 0;
    COLORREF cue_ink_ = 0;
    preview::PaneRect keyboard_focus_bounds_;
    float keyboard_checkbox_zoom_ = 0.0f;
    std::optional<Target> last_field_;
    std::optional<Target> rename_target_;
    std::optional<Target> seek_number_target_;
    std::optional<Target> slider_target_;
    std::optional<PressedControl> pressed_control_;
    std::optional<Target> checkbox_space_press_;
    size_t focused_option_ = 0;
    InputEditorKind edit_kind_ = InputEditorKind::Generic;
    bool multiline_ = false;
    bool note_edit_ = false;
    bool button_focused_ = false;
    bool slider_track_focused_ = false;
    bool slider_track_focus_visible_ = false;
    int number_step_direction_ = 0;
    ULONGLONG number_step_deadline_ = 0;
    bool dirty_ = false;
    uint64_t edit_session_ = uint64_t{1} << 40u;
    ULONGLONG deadline_ = 0;
    // The invalid-character hint on screen (empty when none).
    std::string invalid_character_hint_;
};

} // namespace cn::app
