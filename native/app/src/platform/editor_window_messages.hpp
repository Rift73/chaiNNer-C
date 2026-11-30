#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace cn::app {

// Worker completions and deferred UI actions addressed to the main editor window.
enum EditorWindowMessage : UINT {
    kWmAppBackendEvent = WM_APP + 1,
    kWmAppFileEvent,
    kWmAppRenderEvent,
    kWmAppAuthoringEvent,
    kWmAppPreviewEvent,
    kWmAppRestoreModalFocus,
    kSourceFileChangedMessage,
    kWmAppFormatChainReady,
    kWmAppDroppedOpenPath,
    kWmAppSecondInstance,
    kWmAppUpdateEvent,
    kWmAppVsviewFrame = WM_APP + 0x16C, // Sent by the vsview bridge, without a payload.
};

} // namespace cn::app
