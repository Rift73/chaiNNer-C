#include <initguid.h>
#include "platform/editor_automation.hpp"

#include <commctrl.h>
#include <oleacc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>

namespace cn::app::accessibility {
namespace {

constexpr UINT kDispatch = WM_APP + 0x173u;
constexpr size_t kMaxRequests = 64u;
constexpr auto kQueryTimeout = std::chrono::milliseconds(250);
constexpr HRESULT kUnavailable = static_cast<HRESULT>(UIA_E_ELEMENTNOTAVAILABLE);
constexpr HRESULT kDisabled = static_cast<HRESULT>(UIA_E_ELEMENTNOTENABLED);
constexpr HRESULT kInvalid = static_cast<HRESULT>(UIA_E_INVALIDOPERATION);
constexpr UINT_PTR kCompositionSubclass = 1u;

LRESULT CALLBACK native_edit_proc(HWND hwnd, UINT message, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR) {
    if (message == WM_IME_STARTCOMPOSITION || message == WM_IME_ENDCOMPOSITION) {
        ::SetWindowSubclass(hwnd, native_edit_proc, id, message == WM_IME_STARTCOMPOSITION ? 1u : 0u);
    } else if (message == WM_NCDESTROY) {
        ::RemoveWindowSubclass(hwnd, native_edit_proc, id);
    }
    return ::DefSubclassProc(hwnd, message, wp, lp);
}

bool contains(const RECT& rect, POINT point) noexcept {
    return point.x >= rect.left && point.x < rect.right && point.y >= rect.top && point.y < rect.bottom;
}

void boolean(VARIANT& output, bool value) noexcept {
    output.vt = VT_BOOL;
    output.boolVal = value ? VARIANT_TRUE : VARIANT_FALSE;
}

ExpandCollapseState expand_collapse_state(bool expanded) noexcept {
    return expanded ? ExpandCollapseState_Expanded : ExpandCollapseState_Collapsed;
}

VARIANT expand_collapse_property(bool expanded) noexcept {
    VARIANT value{};
    value.vt = VT_I4;
    value.lVal = expand_collapse_state(expanded);
    return value;
}

HRESULT text(VARIANT& output, const std::wstring& value) noexcept {
    output.bstrVal = ::SysAllocStringLen(value.data(), static_cast<UINT>(value.size()));
    if (!output.bstrVal) return E_OUTOFMEMORY;
    output.vt = VT_BSTR;
    return S_OK;
}

} // namespace

struct Window::State : std::enable_shared_from_this<State> {
    class Provider;
    using Work = std::function<void(State&)>;

    explicit State(HWND window, Callbacks initial, bool use_host_scroll = false)
        : hwnd(window), owner_thread(::GetCurrentThreadId()), host_scroll(use_host_scroll),
          callbacks(std::move(initial)) {}

    std::atomic<HWND> hwnd;
    const DWORD owner_thread;
    const bool host_scroll;
    Callbacks callbacks;
    std::map<Key, LONG> item_ids;
    std::mutex mutex;
    std::deque<Work> pending;
    bool posted = false;
    bool structure_pending = false;
    std::optional<Key> focus_pending;
    std::optional<Key> selection_pending;

    bool post(Work work) {
        std::lock_guard lock(mutex);
        const HWND handle = hwnd.load();
        if (!handle || pending.size() == kMaxRequests) return false;
        pending.push_back(std::move(work));
        if (!request_dispatch(handle)) {
            pending.pop_back();
            return false;
        }
        return true;
    }

    bool request_dispatch(HWND handle) {
        if (!posted) posted = ::PostMessageW(handle, kDispatch, 0, 0) != FALSE;
        return posted;
    }

    template<class Query>
    auto read(Query query) -> std::optional<std::invoke_result_t<Query, State&>> {
        using Result = std::invoke_result_t<Query, State&>;
        if (!hwnd.load()) return std::nullopt;
        if (::GetCurrentThreadId() == owner_thread) return query(*this);

        auto task = std::make_shared<std::packaged_task<Result(State&)>>(std::move(query));
        auto cancelled = std::make_shared<std::atomic<bool>>(false);
        auto result = task->get_future();
        if (!post([task, cancelled](State& state) {
            if (!cancelled->load()) (*task)(state);
        })) return std::nullopt;
        if (result.wait_for(kQueryTimeout) != std::future_status::ready) {
            cancelled->store(true);
            return std::nullopt;
        }
        try {
            return result.get();
        } catch (const std::future_error&) {
            return std::nullopt;
        }
    }

    std::optional<Element> describe(const Key& key) const {
        if (!hwnd.load() || !callbacks.describe) return std::nullopt;
        return callbacks.describe(key);
    }

    LONG stable_id(const Key& key) {
        const auto serial = static_cast<LONG>(item_ids.size()) + 1;
        return item_ids.try_emplace(key, serial).first->second;
    }
};

class Window::State::Provider final : public IRawElementProviderSimple, public IRawElementProviderFragment,
    public IRawElementProviderFragmentRoot, public IInvokeProvider, public ISelectionProvider,
    public ISelectionItemProvider, public IExpandCollapseProvider, public IToggleProvider, public IScrollProvider,
    public IValueProvider, public IRangeValueProvider {
public:
    Provider(std::shared_ptr<State> state, Key key) : state_(std::move(state)), key_(std::move(key)) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        if (iid == __uuidof(IUnknown) || iid == __uuidof(IRawElementProviderSimple))
            *output = static_cast<IRawElementProviderSimple*>(this);
        else if (iid == __uuidof(IScrollProvider)) *output = static_cast<IScrollProvider*>(this);
        else if (state_->host_scroll) return E_NOINTERFACE; // Keep fragment navigation on the HWND host.
        else if (iid == __uuidof(IRawElementProviderFragment))
            *output = static_cast<IRawElementProviderFragment*>(this);
        else if (iid == __uuidof(IRawElementProviderFragmentRoot) && key_.kind == 0u)
            *output = static_cast<IRawElementProviderFragmentRoot*>(this);
        else if (iid == __uuidof(IInvokeProvider)) *output = static_cast<IInvokeProvider*>(this);
        else if (iid == __uuidof(ISelectionProvider)) *output = static_cast<ISelectionProvider*>(this);
        else if (iid == __uuidof(ISelectionItemProvider)) *output = static_cast<ISelectionItemProvider*>(this);
        else if (iid == __uuidof(IExpandCollapseProvider)) *output = static_cast<IExpandCollapseProvider*>(this);
        else if (iid == __uuidof(IToggleProvider)) *output = static_cast<IToggleProvider*>(this);
        else if (iid == __uuidof(IValueProvider)) *output = static_cast<IValueProvider*>(this);
        else if (iid == __uuidof(IRangeValueProvider)) *output = static_cast<IRangeValueProvider*>(this);
        if (!*output) return E_NOINTERFACE;
        AddRef();
        return S_OK;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++references_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG count = --references_;
        if (count == 0u) delete this;
        return count;
    }

    HRESULT STDMETHODCALLTYPE get_ProviderOptions(ProviderOptions* output) override {
        if (!output) return E_POINTER;
        *output = static_cast<ProviderOptions>(ProviderOptions_ServerSideProvider | ProviderOptions_UseComThreading);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetPatternProvider(PATTERNID id, IUnknown** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        if (state_->host_scroll && id != UIA_ScrollPatternId) return S_OK;
        const auto item = element();
        if (!item) return kUnavailable;
        if (id == UIA_InvokePatternId && (item->patterns & Pattern::Invoke)) *output = static_cast<IInvokeProvider*>(this);
        else if (id == UIA_SelectionPatternId && (item->patterns & Pattern::Selection))
            *output = static_cast<ISelectionProvider*>(this);
        else if (id == UIA_SelectionItemPatternId && (item->patterns & Pattern::SelectionItem))
            *output = static_cast<ISelectionItemProvider*>(this);
        else if (id == UIA_ExpandCollapsePatternId && (item->patterns & Pattern::ExpandCollapse))
            *output = static_cast<IExpandCollapseProvider*>(this);
        else if (id == UIA_TogglePatternId && (item->patterns & Pattern::Toggle)) *output = static_cast<IToggleProvider*>(this);
        else if (id == UIA_ScrollPatternId && (item->patterns & Pattern::Scroll)) *output = static_cast<IScrollProvider*>(this);
        else if (id == UIA_ValuePatternId && (item->patterns & Pattern::Value)) *output = static_cast<IValueProvider*>(this);
        else if (id == UIA_RangeValuePatternId && (item->patterns & Pattern::RangeValue))
            *output = static_cast<IRangeValueProvider*>(this);
        if (*output) AddRef();
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetPropertyValue(PROPERTYID id, VARIANT* output) override {
        if (!output) return E_POINTER;
        ::VariantInit(output);
        const auto item = element();
        if (!item) return kUnavailable;
        switch (id) {
            case UIA_NamePropertyId: return text(*output, item->name);
            case UIA_AutomationIdPropertyId: return text(*output, item->automation_id);
            case UIA_HelpTextPropertyId: return text(*output, item->help);
            case UIA_ItemStatusPropertyId: return text(*output, item->status);
            case UIA_AcceleratorKeyPropertyId: return text(*output, item->accelerator);
            case UIA_FrameworkIdPropertyId: return text(*output, L"Win32");
            case UIA_ControlTypePropertyId: output->vt = VT_I4; output->lVal = item->type; break;
            case UIA_IsControlElementPropertyId:
            case UIA_IsContentElementPropertyId: boolean(*output, true); break;
            case UIA_IsEnabledPropertyId: boolean(*output, item->enabled); break;
            case UIA_IsKeyboardFocusablePropertyId: boolean(*output, item->focusable); break;
            case UIA_HasKeyboardFocusPropertyId: boolean(*output, item->focused); break;
            case UIA_IsOffscreenPropertyId: boolean(*output, item->offscreen); break;
            case UIA_LiveSettingPropertyId:
                if (item->polite_live) {
                    output->vt = VT_I4;
                    output->lVal = Polite;
                }
                break;
            case UIA_ExpandCollapseExpandCollapseStatePropertyId:
                if ((item->patterns & Pattern::ExpandCollapse) != 0u)
                    *output = expand_collapse_property(item->expanded);
                break;
            default: break;
        }
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_HostRawElementProvider(IRawElementProviderSimple** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        const HWND window = state_->hwnd.load();
        if (!window) return kUnavailable;
        return key_.kind == 0u ? ::UiaHostProviderFromHwnd(window, output) : S_OK;
    }

    HRESULT STDMETHODCALLTYPE Navigate(NavigateDirection direction, IRawElementProviderFragment** output) override {
        return fragment(output, [key = key_, direction](State& state) -> std::optional<Key> {
            const auto description = state.describe(key);
            if (!description) return std::nullopt;
            if (direction == NavigateDirection_Parent) return key.kind == 0u ? std::nullopt : std::optional{description->parent};
            if (!state.callbacks.children) return std::nullopt;
            if (direction == NavigateDirection_FirstChild || direction == NavigateDirection_LastChild) {
                const auto children = state.callbacks.children(key);
                if (children.empty()) return std::nullopt;
                return direction == NavigateDirection_FirstChild ? children.front() : children.back();
            }
            if (key.kind == 0u) return std::nullopt;
            const auto siblings = state.callbacks.children(description->parent);
            const auto current = std::find(siblings.begin(), siblings.end(), key);
            if (current == siblings.end()) return std::nullopt;
            if (direction == NavigateDirection_NextSibling && current + 1 != siblings.end()) return *(current + 1);
            if (direction == NavigateDirection_PreviousSibling && current != siblings.begin()) return *(current - 1);
            return std::nullopt;
        });
    }

    HRESULT STDMETHODCALLTYPE GetRuntimeId(SAFEARRAY** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        if (!state_->hwnd.load()) return kUnavailable;
        if (key_.kind == 0u) return S_OK;
        const auto id = state_->read([key = key_](State& state) { return state.stable_id(key); });
        if (!id) return kUnavailable;
        SAFEARRAY* result = ::SafeArrayCreateVector(VT_I4, 0, 2);
        if (!result) return E_OUTOFMEMORY;
        LONG values[] = {UiaAppendRuntimeId, *id};
        for (LONG i = 0; i < 2; ++i) {
            if (const HRESULT hr = ::SafeArrayPutElement(result, &i, &values[i]); FAILED(hr)) {
                ::SafeArrayDestroy(result);
                return hr;
            }
        }
        *output = result;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE get_BoundingRectangle(UiaRect* output) override {
        if (!output) return E_POINTER;
        *output = {};
        const auto result = state_->read([key = key_](State& state) -> std::optional<UiaRect> {
            const auto item = state.describe(key);
            if (!item) return std::nullopt;
            if (item->offscreen) return UiaRect{};
            POINT origin{item->bounds.left, item->bounds.top};
            if (!::ClientToScreen(state.hwnd.load(), &origin)) return std::nullopt;
            return UiaRect{static_cast<double>(origin.x), static_cast<double>(origin.y),
                static_cast<double>(item->bounds.right - item->bounds.left),
                static_cast<double>(item->bounds.bottom - item->bounds.top)};
        });
        if (!result || !*result) return kUnavailable;
        *output = **result;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE GetEmbeddedFragmentRoots(SAFEARRAY** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE SetFocus() override { return act({Command::Focus}, 0u); }
    HRESULT STDMETHODCALLTYPE get_FragmentRoot(IRawElementProviderFragmentRoot** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        if (!state_->hwnd.load()) return kUnavailable;
        *output = new (std::nothrow) Provider(state_, {});
        return *output ? S_OK : E_OUTOFMEMORY;
    }

    HRESULT STDMETHODCALLTYPE ElementProviderFromPoint(double x, double y, IRawElementProviderFragment** output) override {
        return fragment(output, [x, y](State& state) -> std::optional<Key> {
            if (!std::isfinite(x) || !std::isfinite(y) || x < std::numeric_limits<LONG>::min()
                || y < std::numeric_limits<LONG>::min() || x > std::numeric_limits<LONG>::max()
                || y > std::numeric_limits<LONG>::max()) return std::nullopt;
            POINT point{static_cast<LONG>(x), static_cast<LONG>(y)};
            const HWND window = state.hwnd.load();
            if (!::ScreenToClient(window, &point)) return std::nullopt;
            RECT rect{};
            if (!::GetClientRect(window, &rect) || !contains(rect, point)) return std::nullopt;
            return state.callbacks.hit ? state.callbacks.hit(point) : std::optional{Key{}};
        });
    }
    HRESULT STDMETHODCALLTYPE GetFocus(IRawElementProviderFragment** output) override {
        return fragment(output, [](State& state) {
            return state.callbacks.focus ? state.callbacks.focus() : std::optional<Key>{};
        });
    }

    HRESULT STDMETHODCALLTYPE Invoke() override { return act({Command::Invoke}, Pattern::Invoke); }
    HRESULT STDMETHODCALLTYPE Select() override { return act({Command::Select}, Pattern::SelectionItem); }
    HRESULT STDMETHODCALLTYPE AddToSelection() override { return act({Command::AddToSelection}, Pattern::SelectionItem); }
    HRESULT STDMETHODCALLTYPE RemoveFromSelection() override { return act({Command::RemoveFromSelection}, Pattern::SelectionItem); }
    HRESULT STDMETHODCALLTYPE Expand() override { return act({Command::Expand}, Pattern::ExpandCollapse); }
    HRESULT STDMETHODCALLTYPE Collapse() override { return act({Command::Collapse}, Pattern::ExpandCollapse); }
    HRESULT STDMETHODCALLTYPE Toggle() override { return act({Command::Toggle}, Pattern::Toggle); }
    HRESULT STDMETHODCALLTYPE get_CanSelectMultiple(BOOL* output) override {
        return read_field(output, [](const Element& item) { return item.multi_select ? TRUE : FALSE; });
    }
    HRESULT STDMETHODCALLTYPE get_IsSelectionRequired(BOOL* output) override {
        return read_field(output, [](const Element&) { return FALSE; });
    }
    HRESULT STDMETHODCALLTYPE get_IsSelected(BOOL* output) override {
        return read_field(output, [](const Element& item) { return item.selected ? TRUE : FALSE; });
    }
    HRESULT STDMETHODCALLTYPE get_ExpandCollapseState(ExpandCollapseState* output) override {
        return read_field(output, [](const Element& item) { return expand_collapse_state(item.expanded); });
    }
    HRESULT STDMETHODCALLTYPE get_ToggleState(ToggleState* output) override {
        return read_field(output, [](const Element& item) { return item.toggled ? ToggleState_On : ToggleState_Off; });
    }

    HRESULT STDMETHODCALLTYPE GetSelection(SAFEARRAY** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        const auto keys = state_->read([key = key_](State& state) {
            return state.callbacks.selection ? state.callbacks.selection(key) : std::vector<Key>{};
        });
        if (!keys) return kUnavailable;
        SAFEARRAY* selection = ::SafeArrayCreateVector(VT_UNKNOWN, 0, static_cast<ULONG>(keys->size()));
        if (!selection) return E_OUTOFMEMORY;
        for (LONG i = 0; i < static_cast<LONG>(keys->size()); ++i) {
            auto* provider = new (std::nothrow) Provider(state_, (*keys)[static_cast<size_t>(i)]);
            if (!provider) {
                ::SafeArrayDestroy(selection);
                return E_OUTOFMEMORY;
            }
            const HRESULT hr = ::SafeArrayPutElement(selection, &i, static_cast<IRawElementProviderSimple*>(provider));
            provider->Release();
            if (FAILED(hr)) {
                ::SafeArrayDestroy(selection);
                return hr;
            }
        }
        *output = selection;
        return S_OK;
    }
    HRESULT STDMETHODCALLTYPE get_SelectionContainer(IRawElementProviderSimple** output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        const auto item = element();
        if (!item) return kUnavailable;
        *output = new (std::nothrow) Provider(state_, item->parent);
        return *output ? S_OK : E_OUTOFMEMORY;
    }

    HRESULT STDMETHODCALLTYPE Scroll(ScrollAmount horizontal, ScrollAmount vertical) override {
        if (horizontal != ScrollAmount_NoAmount) return kInvalid;
        if (vertical == ScrollAmount_NoAmount) return S_OK;
        const double step = vertical == ScrollAmount_LargeDecrement ? -3.0
            : vertical == ScrollAmount_LargeIncrement ? 3.0
            : vertical == ScrollAmount_SmallDecrement ? -1.0 : 1.0;
        return act({Command::ScrollBy, step}, Pattern::Scroll);
    }
    HRESULT STDMETHODCALLTYPE SetScrollPercent(double horizontal, double vertical) override {
        if (horizontal != -1.0 || !std::isfinite(vertical) || vertical < -1.0 || vertical > 100.0) return E_INVALIDARG;
        return vertical == -1.0 ? S_OK : act({Command::ScrollTo, vertical}, Pattern::Scroll);
    }
    HRESULT STDMETHODCALLTYPE get_HorizontallyScrollable(BOOL* output) override {
        return read_field(output, [](const Element&) { return FALSE; });
    }
    HRESULT STDMETHODCALLTYPE get_VerticallyScrollable(BOOL* output) override {
        return read_field(output, [](const Element& item) { return item.scroll_percent >= 0.0 ? TRUE : FALSE; });
    }
    HRESULT STDMETHODCALLTYPE get_HorizontalScrollPercent(double* output) override {
        return read_field(output, [](const Element&) { return -1.0; });
    }
    HRESULT STDMETHODCALLTYPE get_VerticalScrollPercent(double* output) override {
        return read_field(output, [](const Element& item) { return item.scroll_percent; });
    }
    HRESULT STDMETHODCALLTYPE get_HorizontalViewSize(double* output) override {
        return read_field(output, [](const Element&) { return 100.0; });
    }
    HRESULT STDMETHODCALLTYPE get_VerticalViewSize(double* output) override {
        return read_field(output, [](const Element& item) { return item.scroll_view_size; });
    }
    HRESULT STDMETHODCALLTYPE SetValue(LPCWSTR value) override {
        return value ? act({Command::SetTextValue, 0.0, value}, Pattern::Value) : E_INVALIDARG;
    }
    HRESULT STDMETHODCALLTYPE SetValue(double value) override {
        return std::isfinite(value) ? act({Command::SetNumberValue, value}, Pattern::RangeValue) : E_INVALIDARG;
    }
    HRESULT STDMETHODCALLTYPE get_Value(BSTR* output) override {
        if (!output) return E_POINTER;
        *output = nullptr;
        const auto item = element();
        if (!item) return kUnavailable;
        *output = ::SysAllocStringLen(item->value.data(), static_cast<UINT>(item->value.size()));
        return *output ? S_OK : E_OUTOFMEMORY;
    }
    HRESULT STDMETHODCALLTYPE get_Value(double* output) override {
        return read_field(output, [](const Element& item) { return item.number; });
    }
    HRESULT STDMETHODCALLTYPE get_IsReadOnly(BOOL* output) override {
        return read_field(output, [](const Element& item) { return item.read_only ? TRUE : FALSE; });
    }
    HRESULT STDMETHODCALLTYPE get_Minimum(double* output) override {
        return read_field(output, [](const Element& item) { return item.minimum; });
    }
    HRESULT STDMETHODCALLTYPE get_Maximum(double* output) override {
        return read_field(output, [](const Element& item) { return item.maximum; });
    }
    HRESULT STDMETHODCALLTYPE get_SmallChange(double* output) override {
        return read_field(output, [](const Element& item) { return item.small_step; });
    }
    HRESULT STDMETHODCALLTYPE get_LargeChange(double* output) override {
        return read_field(output, [](const Element& item) { return item.large_step; });
    }

private:
    std::optional<Element> element() const {
        auto item = state_->read([key = key_](State& state) { return state.describe(key); });
        return item ? std::move(*item) : std::nullopt;
    }

    template<class Query>
    HRESULT fragment(IRawElementProviderFragment** output, Query query) {
        if (!output) return E_POINTER;
        *output = nullptr;
        const auto key = state_->read(std::move(query));
        if (!key) return kUnavailable;
        if (!*key) return S_OK;
        *output = new (std::nothrow) Provider(state_, **key);
        return *output ? S_OK : E_OUTOFMEMORY;
    }

    template<class T, class Read>
    HRESULT read_field(T* output, Read read) {
        if (!output) return E_POINTER;
        *output = {};
        const auto item = element();
        if (!item) return kUnavailable;
        *output = read(*item);
        return S_OK;
    }

    HRESULT act(Action request, uint32_t pattern) {
        const auto item = element();
        if (!item) return kUnavailable;
        if (!item->enabled) return kDisabled;
        if (request.command == Command::Focus ? !item->focusable : (item->patterns & pattern) == 0u) return kInvalid;
        if ((request.command == Command::SetTextValue || request.command == Command::SetNumberValue)
            && item->read_only) return kInvalid;
        if (request.command == Command::SetNumberValue
            && (request.amount < item->minimum || request.amount > item->maximum)) return E_INVALIDARG;
        if (request.command == Command::AddToSelection && !item->selected && !item->add_replaces_selection) {
            const auto can_add = state_->read([parent = item->parent](State& state) {
                const auto container = state.describe(parent);
                return container && (container->multi_select || !state.callbacks.selection
                    || state.callbacks.selection(parent).empty());
            });
            if (!can_add) return kUnavailable;
            if (!*can_add) return kInvalid;
        }
        return state_->post([key = key_, request = std::move(request), pattern](State& state) {
            const auto current = state.describe(key);
            if (!current || !current->enabled || !::IsWindowVisible(state.hwnd.load()) || !state.callbacks.act) return;
            if (request.command == Command::Focus ? !current->focusable : (current->patterns & pattern) == 0u) return;
            const bool edits_value = request.command == Command::SetTextValue || request.command == Command::SetNumberValue;
            if (edits_value && current->read_only) return;
            state.callbacks.act(key, request);
            if (edits_value && ::UiaClientsAreListening()) {
                const auto next = state.describe(key);
                const bool numerical = request.command == Command::SetNumberValue;
                if (!next || (numerical ? next->number == current->number : next->value == current->value)) return;
                VARIANT previous{}, value{};
                if (numerical) {
                    previous.vt = value.vt = VT_R8;
                    previous.dblVal = current->number;
                    value.dblVal = next->number;
                } else {
                    text(previous, current->value);
                    text(value, next->value);
                }
                auto* provider = new (std::nothrow) Provider(state.shared_from_this(), key);
                if (provider) {
                    ::UiaRaiseAutomationPropertyChangedEvent(provider,
                        numerical ? UIA_RangeValueValuePropertyId : UIA_ValueValuePropertyId,
                        previous, value);
                    provider->Release();
                }
                ::VariantClear(&previous);
                ::VariantClear(&value);
            }
        }) ? S_OK : kUnavailable;
    }

    std::atomic<ULONG> references_{1u};
    std::shared_ptr<State> state_;
    Key key_;
};

Window::~Window() { close(); }

void Window::bind(HWND hwnd, Callbacks callbacks) {
    close();
    state_ = std::make_shared<State>(hwnd, std::move(callbacks));
}

void Window::bind_host_scroll(HWND hwnd, Callbacks callbacks) {
    close();
    state_ = std::make_shared<State>(hwnd, std::move(callbacks), true);
}

void Window::close() noexcept {
    auto state = std::exchange(state_, {});
    if (!state) return;
    state->hwnd.store(nullptr);
    state->callbacks = {};
    {
        std::lock_guard lock(state->mutex);
        state->pending.clear();
    }
    if (auto* root = std::exchange(root_, nullptr)) {
        ::UiaDisconnectProvider(root);
        root->Release();
    }
}

std::optional<LRESULT> Window::message(UINT message, WPARAM wp, LPARAM lp) {
    if (!state_) return std::nullopt;
    if (message == WM_GETOBJECT && static_cast<LONG>(lp) == UiaRootObjectId) {
        if (!root_) root_ = new (std::nothrow) State::Provider(state_, {});
        return root_ ? ::UiaReturnRawElementProvider(state_->hwnd.load(), wp, lp, root_) : 0;
    }
    if (message != kDispatch) return std::nullopt;
    const auto state = state_;
    std::deque<State::Work> work;
    bool structure = false;
    std::optional<Key> focus;
    std::optional<Key> selection;
    {
        std::lock_guard lock(state->mutex);
        work.swap(state->pending);
        state->posted = false;
        structure = std::exchange(state->structure_pending, false);
        focus = std::exchange(state->focus_pending, std::nullopt);
        selection = std::exchange(state->selection_pending, std::nullopt);
    }
    for (const auto& request : work) {
        if (!state->hwnd.load()) break;
        request(*state);
    }
    if (!state->hwnd.load() || !::UiaClientsAreListening()) return 0;
    if (structure) {
        auto* provider = new (std::nothrow) State::Provider(state, {});
        if (provider) {
            ::UiaRaiseStructureChangedEvent(provider, StructureChangeType_ChildrenInvalidated, nullptr, 0);
            provider->Release();
        }
    }
    auto raise = [&](const std::optional<Key>& key, EVENTID event) {
        if (!key) return;
        const auto item = state->describe(*key);
        if (!item || (event == UIA_AutomationFocusChangedEventId && !item->focused)
            || (event == UIA_SelectionItem_ElementSelectedEventId && !item->selected)) return;
        auto* provider = new (std::nothrow) State::Provider(state, *key);
        if (provider) {
            ::UiaRaiseAutomationEvent(provider, event);
            provider->Release();
        }
    };
    raise(selection, selection && selection->kind == 0u
        ? UIA_Selection_InvalidatedEventId : UIA_SelectionItem_ElementSelectedEventId);
    raise(focus, UIA_AutomationFocusChangedEventId);
    return 0;
}

void Window::structure_changed() {
    if (!state_ || !::UiaClientsAreListening()) return;
    std::lock_guard lock(state_->mutex);
    state_->structure_pending = true;
    state_->request_dispatch(state_->hwnd.load());
}

void Window::focus_changed(const Key& key) {
    if (!state_ || !::UiaClientsAreListening()) return;
    std::lock_guard lock(state_->mutex);
    state_->focus_pending = key;
    state_->request_dispatch(state_->hwnd.load());
}

void Window::selection_changed(const Key& key) {
    if (!state_ || !::UiaClientsAreListening()) return;
    std::lock_guard lock(state_->mutex);
    state_->selection_pending = key;
    state_->request_dispatch(state_->hwnd.load());
}

void Window::expand_collapse_changed(Key key, bool expanded) {
    if (!state_ || !::UiaClientsAreListening()) return;
    state_->post([key = std::move(key), expanded](State& state) {
        if (!::UiaClientsAreListening()) return;
        const auto item = state.describe(key);
        if (!item || (item->patterns & Pattern::ExpandCollapse) == 0u) return;
        auto* provider = new (std::nothrow) State::Provider(state.shared_from_this(), key);
        if (!provider) return;
        // The picker can close before this dispatch, so report the captured transition.
        ::UiaRaiseAutomationPropertyChangedEvent(provider, UIA_ExpandCollapseExpandCollapseStatePropertyId,
            VARIANT{}, expand_collapse_property(expanded));
        provider->Release();
    });
}

void Window::range_value_changed(Key key, double previous, double current) {
    if (!state_ || !::UiaClientsAreListening() || previous == current) return;
    state_->post([key = std::move(key), previous, current](State& state) {
        if (!::UiaClientsAreListening()) return;
        const auto item = state.describe(key);
        if (!item || !(item->patterns & RangeValue) || item->number != current) return;
        auto* provider = new (std::nothrow) State::Provider(state.shared_from_this(), key);
        if (!provider) return;
        VARIANT before{}, after{};
        before.vt = after.vt = VT_R8;
        before.dblVal = previous;
        after.dblVal = current;
        ::UiaRaiseAutomationPropertyChangedEvent(provider, UIA_RangeValueValuePropertyId, before, after);
        provider->Release();
    });
}

void Window::name_changed(Key key, std::wstring previous, std::wstring current) {
    if (!state_ || !::UiaClientsAreListening() || previous == current) return;
    state_->post([key = std::move(key), previous = std::move(previous), current = std::move(current)](State& state) {
        if (!::UiaClientsAreListening()) return;
        const auto item = state.describe(key);
        if (!item) return;
        auto* provider = new (std::nothrow) State::Provider(state.shared_from_this(), key);
        if (!provider) return;
        VARIANT old_value{};
        VARIANT new_value{};
        if (SUCCEEDED(text(old_value, previous)) && SUCCEEDED(text(new_value, current))) {
            ::UiaRaiseAutomationPropertyChangedEvent(provider, UIA_NamePropertyId, old_value, new_value);
        }
        ::VariantClear(&old_value);
        ::VariantClear(&new_value);
        provider->Release();
    });
}

void Window::live_region_changed(Key key) {
    if (!state_ || !::UiaClientsAreListening()) return;
    state_->post([key = std::move(key)](State& state) {
        if (!::UiaClientsAreListening()) return;
        const auto item = state.describe(key);
        if (!item || !item->polite_live) return;
        auto* provider = new (std::nothrow) State::Provider(state.shared_from_this(), key);
        if (!provider) return;
        ::UiaRaiseAutomationEvent(provider, UIA_LiveRegionChangedEventId);
        provider->Release();
    });
}

void set_native_name(HWND hwnd, const wchar_t* name) {
    if (name) ::SetWindowSubclass(hwnd, native_edit_proc, kCompositionSubclass, 0u);
    else ::RemoveWindowSubclass(hwnd, native_edit_proc, kCompositionSubclass);
    IAccPropServices* services = nullptr;
    if (SUCCEEDED(::CoCreateInstance(CLSID_AccPropServices, nullptr, CLSCTX_INPROC_SERVER,
        __uuidof(IAccPropServices), reinterpret_cast<void**>(&services)))) {
        if (name)
            services->SetHwndPropStr(hwnd, static_cast<DWORD>(OBJID_CLIENT), CHILDID_SELF, PROPID_ACC_NAME, name);
        else
            services->ClearHwndProps(hwnd, static_cast<DWORD>(OBJID_CLIENT), CHILDID_SELF, &PROPID_ACC_NAME, 1);
        services->Release();
    }
}

bool native_text_composing(HWND hwnd) noexcept {
    DWORD_PTR composing = 0u;
    return hwnd && ::GetWindowSubclass(hwnd, native_edit_proc, kCompositionSubclass, &composing) && composing != 0u;
}

} // namespace cn::app::accessibility
