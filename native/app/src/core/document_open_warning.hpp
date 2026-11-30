#pragma once

#include <cstddef>
#include <string>

namespace cn::app {

enum class DocumentOpenWarningKind {
    InvalidConnections,
    UnknownNodes,
    InvalidInputs,
    ModifiedChecksum,
    DeprecatedNodes,
    ClipboardUnknownNodes,
    InvalidatedConnections,
    InvalidatedInputs,
};

// Emitted in presentation order after accepting an open or a paste.
struct DocumentOpenWarning {
    DocumentOpenWarningKind kind;
    std::size_t count = 0;
    std::string details;
};

} // namespace cn::app
