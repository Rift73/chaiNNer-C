#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/clipboard_text.hpp"

#include "render/text_shaper.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace cn::app {
namespace {

struct ClipboardAccess {
    HWND owner;
    bool opened = ::OpenClipboard(owner) != FALSE;
    ~ClipboardAccess() { if (opened) ::CloseClipboard(); }
};

struct LockedClipboardData {
    HGLOBAL memory;
    void* data = ::GlobalLock(memory);
    ~LockedClipboardData() { if (data) ::GlobalUnlock(memory); }
};

} // namespace

bool write_clipboard_text(HWND owner, std::wstring_view text) noexcept {
    if (text.size() >= std::numeric_limits<size_t>::max() / sizeof(wchar_t)) return false;
    const size_t bytes = (text.size() + 1u) * sizeof(wchar_t);
    const HGLOBAL memory = ::GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (!memory) return false;
    if (auto* data = static_cast<wchar_t*>(::GlobalLock(memory))) {
        if (!text.empty()) std::memcpy(data, text.data(), bytes - sizeof(wchar_t));
        data[text.size()] = L'\0';
        ::GlobalUnlock(memory);
        const ClipboardAccess access{owner};
        if (access.opened && ::EmptyClipboard() && ::SetClipboardData(CF_UNICODETEXT, memory)) return true;
    }
    ::GlobalFree(memory);
    return false;
}

bool write_clipboard_utf8_text(HWND owner, std::string_view text) {
    // UTF-16 takes at most one code unit per UTF-8 byte. Preserve the full text and whitespace.
    return write_clipboard_text(owner, decode_utf8_to_utf16_checked(text, false, text.size()).utf16);
}

std::optional<std::wstring> read_clipboard_text(HWND owner) {
    const ClipboardAccess access{owner};
    if (!access.opened) return std::nullopt;
    const auto memory = ::GetClipboardData(CF_UNICODETEXT);
    if (!memory) return std::nullopt;
    const size_t len = ::GlobalSize(memory) / sizeof(wchar_t);
    if (len == 0) return std::nullopt;
    const LockedClipboardData value{memory};
    const auto* start = static_cast<const wchar_t*>(value.data);
    if (!start) return std::nullopt;
    const auto* limit = start + len;
    const auto* end = std::find(start, limit, L'\0');
    if (end == limit) return std::nullopt;
    return std::wstring(start, end);
}

std::optional<std::string> read_clipboard_utf8_text(HWND owner) {
    const auto text = read_clipboard_text(owner);
    if (!text) return std::nullopt;
    return encode_utf16_to_utf8(*text);
}

} // namespace cn::app
