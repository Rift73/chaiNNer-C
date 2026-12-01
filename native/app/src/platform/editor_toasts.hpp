#pragma once

#include <algorithm>
#include <string_view>

namespace cn::app {

enum class EditorToastKind { OpenInformation, Error, Warning, ExecutionRunning, ExecutionPaused };

// A warning notice stays until it is closed, so a warning whose text a warning notice on screen already shows adds
// no second notice. A notice in its closing animation counts as gone.
template <class Toasts>
bool repeats_shown_warning(const Toasts& toasts, EditorToastKind kind, std::string_view message) {
    return kind == EditorToastKind::Warning && std::ranges::any_of(toasts, [&](const auto& toast) {
        return toast.kind == EditorToastKind::Warning && !toast.closing_at && toast.message == message;
    });
}

} // namespace cn::app
