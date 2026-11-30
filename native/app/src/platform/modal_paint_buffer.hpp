#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace cn::app {

// Paints current owner-drawn content of the clipped client area offscreen. Visible
// child HWNDs paint independently.
class ModalPaintBuffer {
public:
    ModalPaintBuffer(HDC destination, const RECT& client) noexcept
        : destination_(destination) {
        RECT clip = client;
        const int type = ::GetClipBox(destination, &clip);
        if (type == ERROR) clip = client;
        if (type == NULLREGION || !::IntersectRect(&clip, &clip, &client)) return;

        dirty_ = clip;
        if (::IsRectEmpty(&dirty_)) return;
        buffer_ = ::CreateCompatibleDC(destination);
        if (buffer_) {
            bitmap_ = ::CreateCompatibleBitmap(destination, dirty_.right - dirty_.left, dirty_.bottom - dirty_.top);
            if (bitmap_) {
                previous_ = ::SelectObject(buffer_, bitmap_);
                if (previous_ && previous_ != HGDI_ERROR) {
                    ::SetViewportOrgEx(buffer_, -dirty_.left, -dirty_.top, nullptr);
                    return;
                }
                previous_ = nullptr;
            }
        }

        // Buffer allocation can fail independently of the window's paint DC.
        // Draw directly so controls still have a usable frame.
        direct_ = true;
    }

    ~ModalPaintBuffer() {
        if (previous_) ::SelectObject(buffer_, previous_);
        if (bitmap_) ::DeleteObject(bitmap_);
        if (buffer_) ::DeleteDC(buffer_);
    }

    ModalPaintBuffer(const ModalPaintBuffer&) = delete;
    ModalPaintBuffer& operator=(const ModalPaintBuffer&) = delete;

    HDC dc() const noexcept { return direct_ ? destination_ : previous_ ? buffer_ : nullptr; }
    const RECT& dirty() const noexcept { return dirty_; }

    void present() const noexcept {
        if (!previous_) return;
        ::BitBlt(destination_, dirty_.left, dirty_.top, dirty_.right - dirty_.left, dirty_.bottom - dirty_.top,
            buffer_, dirty_.left, dirty_.top, SRCCOPY);
    }

private:
    HDC destination_;
    RECT dirty_{};
    HDC buffer_ = nullptr;
    HBITMAP bitmap_ = nullptr;
    HGDIOBJ previous_ = nullptr;
    bool direct_ = false;
};

} // namespace cn::app
