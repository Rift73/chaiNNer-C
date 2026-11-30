#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>

#include "platform/update_gate.hpp"

#include "core/app_log.hpp"
#include "update/install_files.hpp"
#include "update/startup_gate.hpp"

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {
namespace {

std::wstring wide(std::string_view text) {
    return update::utf8_path(text).native();
}

// dialog.showErrorBox
void show_error_box(std::string_view title, std::string_view text) {
    ::MessageBoxW(nullptr, wide(text).c_str(), wide(title).c_str(), MB_OK | MB_ICONERROR);
}

// updater.ts showUpdateAtStart: a question with "Keep this release" and "Quit", Quit the default and
// the cancel; whether the release is kept.
bool ask_keep_this_release(const update::StartupNotice& notice) {
    constexpr int kKeepButton = 100;
    constexpr int kQuitButton = 101;
    const std::wstring title = wide(notice.title);
    const std::wstring text = wide(notice.text);
    const std::wstring keep = wide(update::kKeepThisRelease);
    const std::wstring quit = wide(update::kQuit);
    const TASKDIALOG_BUTTON buttons[] = {{kKeepButton, keep.c_str()}, {kQuitButton, quit.c_str()}};

    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.dwFlags = TDF_SIZE_TO_CONTENT | TDF_ALLOW_DIALOG_CANCELLATION;
    // Electron's Windows task dialog displays the information icon for a question.
    config.pszMainIcon = TD_INFORMATION_ICON;
    config.pszWindowTitle = title.c_str();
    config.pszMainInstruction = title.c_str();
    config.pszContent = text.c_str();
    config.cButtons = static_cast<UINT>(std::size(buttons));
    config.pButtons = buttons;
    config.nDefaultButton = kQuitButton;

    int pressed = kQuitButton;
    const HRESULT shown = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    if (FAILED(shown)) {
        throw std::runtime_error("The question about the unfinished update cannot be shown (error "
                                 + std::to_string(static_cast<unsigned long>(shown)) + ").");
    }
    return pressed == kKeepButton;
}

} // namespace

update::InstallContext running_install_context(const std::filesystem::path& exe_dir) {
    std::vector<wchar_t> buffer(32768);
    const DWORD length = ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) {
        throw std::runtime_error("The program's file name cannot be read (Windows error "
                                 + std::to_string(::GetLastError()) + ").");
    }
    const std::filesystem::path program(std::wstring(buffer.data(), length));
    return {exe_dir, update::path_utf8(program.filename()), exe_dir / update::utf8_path(update::kUpdateResult)};
}

std::optional<int> pass_unfinished_update_gate(const std::filesystem::path& exe_dir, bool window_session) {
    const int ended = window_session ? 0 : 1;
    try {
        const update::InstallContext context = running_install_context(exe_dir);
        const update::UpdateHost host = update::system_update_host([](std::string_view warning) {
            write_app_log(warning);
        });
        const std::optional<update::StartupNotice> notice = update::check_unfinished_update(context, host);
        if (!notice) return std::nullopt;
        if (notice->action != update::StartupNotice::Action::AskKeep) {
            show_error_box(notice->title, notice->text);
            if (notice->action == update::StartupNotice::Action::Resume) {
                update::resume_update(context, host, *notice);
            }
            return ended;
        }
        if (!ask_keep_this_release(*notice)) return ended;
        update::keep_this_release(context, host, *notice);
        // only a window session starts now; a command-line run is not repeated on its own
        if (window_session) return std::nullopt;
        write_app_log("The release in the install was kept. Run the command again.");
        return ended;
    } catch (const std::exception& error) {
        write_app_log(std::string("Could not finish the last update. ") + error.what());
        show_error_box("The update did not finish", error.what());
        return ended;
    }
}

} // namespace cn::app
