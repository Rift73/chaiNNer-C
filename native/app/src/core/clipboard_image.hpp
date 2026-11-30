#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace cn::app {

bool is_clipboard_image_available() noexcept;

// Called on FileWorker. Captures the requested clipboard generation, closes the
// clipboard, and publishes a complete content-addressed PNG in the OS temp directory.
std::filesystem::path store_clipboard_image(
    uint32_t clipboard_sequence,
    uint32_t chain_clipboard_format,
    std::string& out_error
);

} // namespace cn::app
