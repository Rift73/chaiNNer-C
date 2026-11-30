#include "platform/open_dialog.hpp"

#include <knownfolders.h>
#include <pathcch.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <wrl/client.h>

#include <iterator>
#include <memory>
#include <utility>

namespace cn::app {
namespace {

using Microsoft::WRL::ComPtr;
using ShellString = std::unique_ptr<wchar_t, decltype(&::CoTaskMemFree)>;

std::filesystem::path known_folder(REFKNOWNFOLDERID id) {
    PWSTR raw = nullptr;
    const HRESULT hr = ::SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, nullptr, &raw);
    const ShellString path(raw, &::CoTaskMemFree);
    return SUCCEEDED(hr) && path ? std::filesystem::path(path.get()) : std::filesystem::path{};
}

bool directory_attributes(DWORD attributes) noexcept {
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

std::filesystem::path default_directory() {
    auto downloads = known_downloads_folder();
    if (downloads.empty()) {
        auto documents = known_documents_folder();
        if (!documents.empty()) downloads = documents / L"Downloads";
    }
    if (!downloads.empty() && directory_attributes(::GetFileAttributesW(downloads.c_str()))) return downloads;
    return known_folder(FOLDERID_Profile);
}

// The Shell needs a drive/volume root's separator and the complete UNC share name.
std::filesystem::path parent_directory(const std::filesystem::path& file) {
    auto directory = file.native();
    if (SUCCEEDED(::PathCchRemoveFileSpec(directory.data(), directory.size() + 1))) {
        return std::filesystem::path(directory.c_str());
    }
    return file.parent_path();
}

void set_folder(IFileDialog& dialog, const std::filesystem::path& folder) {
    if (!folder.is_absolute()) return;
    ComPtr<IShellItem> item;
    if (SUCCEEDED(::SHCreateItemFromParsingName(folder.c_str(), nullptr, IID_PPV_ARGS(item.GetAddressOf())))) {
        (void)dialog.SetFolder(item.Get());
    }
}

struct StartingLocation {
    std::filesystem::path folder;
    std::filesystem::path name;
};

StartingLocation starting_location(std::filesystem::path path) {
    if (path.empty()) return {default_directory(), {}};
    path.make_preferred();
    const DWORD attributes = ::GetFileAttributesW(path.c_str());
    const bool directory = attributes == INVALID_FILE_ATTRIBUTES
        ? (path.native().back() == L'\\' || ::PathCchIsRoot(path.c_str()) != FALSE)
        : directory_attributes(attributes);
    if (directory) return {std::move(path), {}};

    // Match Electron even when a suggested file does not exist yet.
    return {path.is_absolute() ? parent_directory(path) : std::filesystem::path{}, path.filename()};
}

HRESULT apply_filters(IFileOpenDialog& dialog, const std::vector<OpenDialogFilter>& filters) {
    if (filters.empty()) {
        const COMDLG_FILTERSPEC all_files{L"All Files (*.*)", L"*.*"};
        return dialog.SetFileTypes(1, &all_files);
    }

    std::vector<std::wstring> patterns;
    std::vector<COMDLG_FILTERSPEC> specs;
    patterns.reserve(filters.size());
    specs.reserve(filters.size());
    for (const auto& filter : filters) {
        auto& pattern = patterns.emplace_back();
        for (const auto& extension : filter.extensions) {
            if (!pattern.empty()) pattern += L';';
            pattern += L"*.";
            pattern += extension;
        }
        if (pattern.empty()) pattern = L"*.*";
        specs.push_back({filter.name.c_str(), pattern.c_str()});
    }

    const HRESULT hr = dialog.SetFileTypes(static_cast<UINT>(specs.size()), specs.data());
    if (FAILED(hr)) return hr;
    for (size_t i = 0; i < patterns.size(); ++i) {
        if (patterns[i] == L"*.*") continue;
        (void)dialog.SetFileTypeIndex(static_cast<UINT>(i + 1));
        (void)dialog.SetDefaultExtension(filters[i].extensions.front().c_str());
        break;
    }
    return hr;
}

} // namespace

std::filesystem::path known_downloads_folder() {
    return known_folder(FOLDERID_Downloads);
}

std::filesystem::path known_documents_folder() {
    return known_folder(FOLDERID_Documents);
}

OpenDialogResult show_open_dialog_native(
    HWND owner, const OpenDialogRequest& request, OpenDialogSessionState* session
) {
    ComPtr<IFileOpenDialog> dialog;
    if (FAILED(::CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(dialog.GetAddressOf())))) {
        return {{}, "Could not create the Windows open dialog."};
    }
    DWORD options = FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_NOCHANGEDIR;
    if (request.open_directory) options |= FOS_PICKFOLDERS;
    if (FAILED(dialog->SetOptions(options))) {
        return {{}, "Could not configure the Windows open dialog."};
    }
    const auto& start = request.default_path.empty() && session ? session->last_directory : request.default_path;
    const auto location = starting_location(start);
    if (!location.name.empty()) (void)dialog->SetFileName(location.name.c_str());
    if (!request.title.empty()) (void)dialog->SetTitle(request.title.c_str());
    if (!request.open_directory && FAILED(apply_filters(*dialog.Get(), request.filters))) {
        return {{}, "Could not set the Windows open dialog's file filters."};
    }
    set_folder(*dialog.Get(), location.folder);

    const HRESULT shown = dialog->Show(owner);
    if (shown == HRESULT_FROM_WIN32(ERROR_CANCELLED)) return {};
    if (FAILED(shown)) return {{}, "Could not show the Windows open dialog."};

    ComPtr<IShellItem> item;
    if (FAILED(dialog->GetResult(item.GetAddressOf())) || !item) {
        return {{}, "Could not read the Windows open dialog's selection."};
    }
    PWSTR raw = nullptr;
    const HRESULT selected = item->GetDisplayName(SIGDN_FILESYSPATH, &raw);
    const ShellString path(raw, &::CoTaskMemFree);
    if (FAILED(selected) || !path || path.get()[0] == L'\0') {
        return {{}, "The Windows open dialog did not return a file-system path."};
    }
    std::filesystem::path picked(path.get());
    if (session) session->last_directory = request.open_directory ? picked : parent_directory(picked);
    return {std::move(picked), {}};
}

SaveDialogResult show_chain_save_dialog_native(HWND owner, const std::filesystem::path& default_path) {
    ComPtr<IFileSaveDialog> dialog;
    if (FAILED(::CoCreateInstance(CLSID_FileSaveDialog, nullptr, CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(dialog.GetAddressOf())))) {
        return {{}, "Could not create the Windows save dialog."};
    }
    constexpr COMDLG_FILTERSPEC filters[] = {
        {L"chaiNNer Chains (*.chn)", L"*.chn"},
        {L"All Files (*.*)", L"*.*"},
    };
    if (FAILED(dialog->SetOptions(FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_OVERWRITEPROMPT | FOS_NOCHANGEDIR))
        || FAILED(dialog->SetTitle(L"Save Chain File"))
        || FAILED(dialog->SetFileTypes(static_cast<UINT>(std::size(filters)), filters))
        || FAILED(dialog->SetDefaultExtension(L"chn"))) {
        return {{}, "Could not configure the Windows save dialog."};
    }
    // A full path in the legacy filename field can fail before the dialog is shown.
    const auto location = starting_location(default_path);
    if (!location.name.empty()) (void)dialog->SetFileName(location.name.c_str());
    set_folder(*dialog.Get(), location.folder);

    const HRESULT shown = dialog->Show(owner);
    if (shown == HRESULT_FROM_WIN32(ERROR_CANCELLED)) return {};
    if (FAILED(shown)) return {{}, "Could not show the Windows save dialog."};

    ComPtr<IShellItem> item;
    if (FAILED(dialog->GetResult(item.GetAddressOf())) || !item) {
        return {{}, "Could not read the Windows save dialog's selection."};
    }
    PWSTR raw = nullptr;
    const HRESULT selected = item->GetDisplayName(SIGDN_FILESYSPATH, &raw);
    const ShellString path(raw, &::CoTaskMemFree);
    if (FAILED(selected) || !path || path.get()[0] == L'\0') {
        return {{}, "The Windows save dialog did not return a file-system path."};
    }
    return {std::filesystem::path(path.get()), {}};
}

} // namespace cn::app
