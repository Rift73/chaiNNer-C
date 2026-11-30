#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cn::app {

struct WindowsPathLess {
    using is_transparent = void;
    bool operator()(std::wstring_view a, std::wstring_view b) const;
};

struct WatchedSourceFile {
    uint64_t id;
    std::wstring path;
};

struct SourceFileChange {
    bool started = false;
    bool settling = false;
};

class SourceFileWatcher {
public:
    SourceFileWatcher();
    ~SourceFileWatcher();

    void set_files(HWND window, std::vector<WatchedSourceFile> files);
    std::unordered_map<uint64_t, SourceFileChange> take_changes();
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
