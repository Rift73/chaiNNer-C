#pragma once

#include <string>

namespace cn::app {

// Keeps the PC from sleeping (a PowerRequestSystemRequired request, listed by `powercfg /requests`
// under `reason`). Returns the request, or nullptr when Windows refused it.
void* begin_system_required_request(std::wstring reason);
// Ends a request from begin_system_required_request; nullptr is ignored.
void end_system_required_request(void* request) noexcept;

} // namespace cn::app
