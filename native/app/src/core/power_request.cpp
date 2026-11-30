#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/power_request.hpp"

namespace cn::app {

void* begin_system_required_request(std::wstring reason) {
    REASON_CONTEXT context{};
    context.Version = POWER_REQUEST_CONTEXT_VERSION;
    context.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
    context.Reason.SimpleReasonString = reason.data();
    const HANDLE request = ::PowerCreateRequest(&context);
    if (request == INVALID_HANDLE_VALUE) return nullptr;
    if (!::PowerSetRequest(request, PowerRequestSystemRequired)) {
        ::CloseHandle(request);
        return nullptr;
    }
    return request;
}

void end_system_required_request(void* request) noexcept {
    if (!request) return;
    ::PowerClearRequest(request, PowerRequestSystemRequired);
    ::CloseHandle(request);
}

} // namespace cn::app
