#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <filesystem>
#include <string>
#include <vector>

namespace cn::app {

struct OpenDialogFilter {
    std::wstring name;
    std::vector<std::wstring> extensions;
};

struct OpenDialogRequest {
    std::wstring title;
    std::filesystem::path default_path;
    std::vector<OpenDialogFilter> filters;
    bool open_directory = false;
};

// The stock main-process wrapper remembers only successful open-dialog selections.
struct OpenDialogSessionState {
    std::filesystem::path last_directory;
};

struct OpenDialogResult {
    std::filesystem::path path;
    std::string error;
};

struct SaveDialogResult {
    std::filesystem::path path;
    std::string error;
};

// Called on the editor's OLE STA. Cancellation returns an empty path and error.
OpenDialogResult show_open_dialog_native(
    HWND owner, const OpenDialogRequest& request, OpenDialogSessionState* session
);
SaveDialogResult show_chain_save_dialog_native(HWND owner, const std::filesystem::path& default_path);

// The user's Downloads folder (Electron's app.getPath('downloads')), or empty when Windows names none.
std::filesystem::path known_downloads_folder();
// The user's Documents folder (Electron's app.getPath('documents')), or empty when Windows names none.
std::filesystem::path known_documents_folder();

} // namespace cn::app
