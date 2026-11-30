#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <UIAutomation.h>

#include <compare>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cn::app::accessibility {

// Key zero identifies the fragment root. Graph keys also carry the document ID
// so a provider kept by a client cannot be redirected to a newly opened file.
struct Key {
    uint32_t kind = 0u;
    std::string id{};
    int part = 0;
    uint64_t document = 0u;
    int detail = -1;

    auto operator<=>(const Key&) const = default;
};

enum Pattern : uint32_t {
    Invoke = 1u << 0u,
    Selection = 1u << 1u,
    SelectionItem = 1u << 2u,
    ExpandCollapse = 1u << 3u,
    Toggle = 1u << 4u,
    Scroll = 1u << 5u,
    Value = 1u << 6u,
    RangeValue = 1u << 7u,
};

enum class Command {
    Focus, Invoke, Select, AddToSelection, RemoveFromSelection,
    Expand, Collapse, Toggle, ScrollBy, ScrollTo, SetTextValue, SetNumberValue,
};

struct Action {
    Command command;
    double amount = 0.0;
    std::wstring value{};
};

struct Element {
    CONTROLTYPEID type = UIA_GroupControlTypeId;
    std::wstring name;
    std::wstring automation_id;
    std::wstring help;
    std::wstring accelerator;
    std::wstring value;
    std::wstring status;
    RECT bounds{}; // physical client pixels of the fragment's window
    Key parent;
    uint32_t patterns = 0u;
    bool enabled = true;
    bool focusable = false;
    bool focused = false;
    bool offscreen = false;
    bool selected = false;
    bool expanded = false;
    bool toggled = false;
    bool multi_select = false;
    bool add_replaces_selection = false;
    bool read_only = true;
    double number = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    double small_step = 1.0;
    double large_step = 10.0;
    double scroll_percent = -1.0;
    double scroll_view_size = 100.0;
    bool polite_live = false;
};

struct Callbacks {
    std::function<std::optional<Element>(const Key&)> describe;
    std::function<std::vector<Key>(const Key&)> children;
    std::function<std::optional<Key>(POINT)> hit;
    std::function<std::optional<Key>()> focus;
    std::function<std::vector<Key>(const Key&)> selection;
    std::function<void(const Key&, const Action&)> act;
};

// An HWND publishes a virtual fragment without creating per-item HWNDs. The
// owners build item descriptions from their current layout only on UIA request.
class Window {
public:
    Window() = default;
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    void bind(HWND hwnd, Callbacks callbacks);
    // Add a Scroll pattern while the host provider owns navigation of native child windows.
    void bind_host_scroll(HWND hwnd, Callbacks callbacks);
    void close() noexcept;
    std::optional<LRESULT> message(UINT message, WPARAM wp, LPARAM lp);
    void structure_changed();
    void focus_changed(const Key& key);
    void selection_changed(const Key& key);
    void expand_collapse_changed(Key key, bool expanded);
    void name_changed(Key key, std::wstring previous, std::wstring current);
    void range_value_changed(Key key, double previous, double current);
    void live_region_changed(Key key);

private:
    struct State;
    std::shared_ptr<State> state_;
    IRawElementProviderSimple* root_ = nullptr;
};

void set_native_name(HWND hwnd, const wchar_t* name);
bool native_text_composing(HWND hwnd) noexcept;

} // namespace cn::app::accessibility
