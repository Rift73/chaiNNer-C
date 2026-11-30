import { shell } from 'electron/common';
import {
    BrowserWindow,
    MessageBoxOptions,
    app,
    dialog,
    nativeTheme,
    powerSaveBlocker,
} from 'electron/main';
import EventSource from 'eventsource';
import fs from 'fs/promises';
import { t } from 'i18next';
import os from 'os';
import path from 'path';
import { BackendEventMap } from '../../common/Backend';
import { FileSaveResult, Version } from '../../common/common-types';
import { log } from '../../common/log';
import { ChainnerSettings } from '../../common/settings/settings';
import { CriticalError } from '../../common/ui/error';
import { Progress, ProgressController, ProgressToken, SubProgress } from '../../common/ui/progress';
import { assertNever } from '../../common/util';
import { chainnerCVersion } from '../../common/version';
import { OpenArguments, parseArgs } from '../arguments';
import { BackendProcess, getBackendPath, stopBackendOnQuit } from '../backend/process';
import { setupBackend } from '../backend/setup';
import { buildInfo } from '../buildInfo';
import { readClipboardForPaste, writeChainToClipboard } from '../clipboard';
import { writePngDataUrlToClipboard } from '../clipboardImage';
import { isArmMac, isMac } from '../env';
import { addBrowserWindow, addFiles, removeFiles } from '../fileWatcher';
import { sendFilterJob } from '../filters';
import { getRootDir, installDir } from '../platform';
import { BrowserWindowWithSafeIpc, ipcMain } from '../safeIpc';
import { SaveData, SaveFile, openSaveFile } from '../SaveFile';
import { SettingsWriter } from '../setting-storage';
import { UiCache, getUiCacheFile } from '../uiCache';
import {
    StagedUpdate,
    discardUpdate,
    stageUpdate,
    startInstaller,
    takeUpdateResult,
} from '../updater';
import { checkFileExists, isInFolder } from '../util';
import { exitOnBackendFailure } from './backendFailure';
import { showOpenDialog } from './dialogs';
import { MenuData, setMainMenu } from './menu';
import { serveRenderer } from './rendererProtocol';

const version = app.getVersion() as Version;
const documentsDir = app.getPath('documents');

const initiateSaveDialog = async (
    mainWindow: BrowserWindowWithSafeIpc,
    saveData: SaveData,
    defaultPath: string | undefined
): Promise<FileSaveResult> => {
    const { canceled, filePath } = await dialog.showSaveDialog(mainWindow, {
        title: 'Save Chain File',
        filters: [{ name: 'Chain File', extensions: ['chn'] }],
        defaultPath: defaultPath ?? documentsDir,
    });
    if (!canceled && filePath) {
        if (isInFolder(filePath, installDir)) {
            await dialog.showMessageBox(mainWindow, {
                type: 'error',
                title: 'Cannot save in install directory',
                message: `Cannot save chain files in chaiNNer's install directory. Please choose a different location.`,
                buttons: ['OK'],
            });
            return initiateSaveDialog(mainWindow, saveData, defaultPath);
        }
        await SaveFile.write(filePath, saveData, version);
        return { kind: 'Success', path: filePath };
    }
    return { kind: 'Canceled' };
};

const registerEventHandlerPreSetup = (
    mainWindow: BrowserWindowWithSafeIpc,
    args: OpenArguments,
    settings: ChainnerSettings,
    settingsWriter: SettingsWriter
) => {
    // Synchronous handlers for preload script
    ipcMain.on('get-app-version-sync', (event) => {
        // eslint-disable-next-line no-param-reassign
        event.returnValue = version;
    });
    ipcMain.on('get-is-mac-sync', (event) => {
        // eslint-disable-next-line no-param-reassign
        event.returnValue = isMac;
    });
    ipcMain.on('get-is-arm-mac-sync', (event) => {
        // eslint-disable-next-line no-param-reassign
        event.returnValue = isArmMac;
    });
    ipcMain.on('get-appdata-sync', (event) => {
        // eslint-disable-next-line no-param-reassign
        event.returnValue = getRootDir();
    });
    ipcMain.on('get-build-info-sync', (event) => {
        // eslint-disable-next-line no-param-reassign
        event.returnValue = buildInfo;
    });

    ipcMain.handle('refresh-nodes', () => args.refresh);

    // settings
    let currentSettings = settings;
    ipcMain.handle('get-settings', () => currentSettings);
    ipcMain.handle('set-settings', (_, newSettings) => {
        currentSettings = newSettings;
        settingsWriter.save(newSettings);
    });
    // the last changes (e.g. the window size) are written before the app ends
    app.on('will-quit', (event) => {
        if (settingsWriter.idle) return;
        event.preventDefault();
        settingsWriter
            .flush()
            .finally(() => app.quit())
            .catch(log.error);
    });

    // menu
    const menuData: MenuData = { openRecentRev: [] };
    setMainMenu({ mainWindow, menuData, enabled: false });
    ipcMain.on('update-open-recent-menu', (_, openRecent) => {
        menuData.openRecentRev = openRecent;
        setMainMenu({ mainWindow, menuData, enabled: true });
    });
    ipcMain.on('disable-menu', () => {
        setMainMenu({ mainWindow, menuData, enabled: false });
    });
    ipcMain.on('enable-menu', () => {
        setMainMenu({ mainWindow, menuData, enabled: true });
    });

    // dialogs
    ipcMain.handle('dir-select', (event, dirPath, title = undefined) =>
        showOpenDialog(mainWindow, {
            title,
            defaultPath: dirPath,
            properties: ['openDirectory', 'createDirectory'],
        })
    );

    ipcMain.handle(
        'file-select',
        (
            event,
            filters,
            allowMultiple = false,
            dirPath = undefined,
            title = undefined,
            allFiles = true
        ) =>
            showOpenDialog(mainWindow, {
                title,
                filters: allFiles
                    ? [...filters, { name: 'All Files', extensions: ['*'] }]
                    : filters,
                defaultPath: dirPath,
                properties: allowMultiple ? ['openFile', 'multiSelections'] : ['openFile'],
            })
    );

    // file IO
    ipcMain.handle(
        'file-save-as-json',
        async (event, saveData, defaultPath): Promise<FileSaveResult> => {
            try {
                return await initiateSaveDialog(mainWindow, saveData, defaultPath);
            } catch (error) {
                log.error(error);
                throw error;
            }
        }
    );

    ipcMain.handle('file-save-json', async (event, saveData, savePath) => {
        try {
            await SaveFile.write(savePath, saveData, version);
        } catch (error) {
            log.error(error);
            throw error;
        }
    });

    // sleep
    let blockerId: number | undefined;
    ipcMain.on('start-sleep-blocker', () => {
        if (blockerId === undefined) {
            blockerId = powerSaveBlocker.start('prevent-app-suspension');
        }
    });
    ipcMain.on('stop-sleep-blocker', () => {
        if (blockerId !== undefined) {
            powerSaveBlocker.stop(blockerId);
            blockerId = undefined;
        }
    });

    ipcMain.handle('open-url', (event, url) => shell.openExternal(url));
    ipcMain.handle('open-save-file', async (event, p) => {
        // Renderer-to-renderer messages (`ipcRenderer.sendTo`) were removed in Electron 28, so the
        // main process delivers the result to the window.
        mainWindow.webContents.send('file-open', await openSaveFile(p));
    });

    // Set the progress bar on the taskbar. 0-1 = progress, > 1 = indeterminate, -1 = none
    ipcMain.on('set-progress-bar', (event, progress) => {
        try {
            mainWindow.setProgressBar(progress ?? -1);
        } catch (err) {
            log.error(err);
        }
    });

    // window events
    mainWindow.on('maximize', () => {
        mainWindow.webContents.send('window-maximized-change', true);
    });
    mainWindow.on('unmaximize', () => {
        mainWindow.webContents.send('window-maximized-change', false);
    });
    mainWindow.on('blur', () => {
        mainWindow.webContents.send('window-blur');
    });

    // the chain the app was opened with (macOS hands it over in main.ts), else the Startup Template
    const startupChain = (isMac ? globalThis.startupFile : args.file) || settings.startupTemplate;
    globalThis.startupFile = null;
    // The page asks at every start, View > Reload included, when the chain on screen is newer than
    // the file: only its first start opens it.
    let autoOpen = startupChain ? openSaveFile(startupChain) : undefined;
    ipcMain.handle('get-auto-open', () => {
        const result = autoOpen;
        autoOpen = undefined;
        return result;
    });

    if (isMac) {
        // We remove the event we created in main.ts earlier on
        app.removeAllListeners('open-file');

        // We register this event again to handle file-opening during runtime.
        app.on('open-file', (event, filePath) => {
            event.preventDefault();
            (async () => {
                const result = await openSaveFile(filePath);
                mainWindow.webContents.send('file-open', result);
            })().catch(log.error);
        });
    } else {
        app.on('second-instance', (_event, commandLine) => {
            (async () => {
                const { file } = parseArgs(commandLine.slice(app.isPackaged ? 2 : 3));
                if (file) {
                    const result = await openSaveFile(file);
                    mainWindow.webContents.send('file-open', result);
                }
                // Focus main window if a second instance was attempted
                if (mainWindow.isMinimized()) mainWindow.restore();
                mainWindow.focus();
            })().catch(log.error);
        });
    }

    // Handle filesystem
    ipcMain.handle('fs-exists', (event, p) => checkFileExists(p));
    ipcMain.handle('fs-mkdir', async (event, p, options) => fs.mkdir(p, options));
    ipcMain.handle('fs-readdir', async (event, p) => fs.readdir(p));
    ipcMain.handle('fs-rm', async (event, p, options) => fs.rm(p, options));
    ipcMain.handle('fs-access', async (event, p) => fs.access(p));

    // Handle electron
    ipcMain.handle('shell-showItemInFolder', (event, fullPath) => shell.showItemInFolder(fullPath));
    ipcMain.handle('shell-openPath', (event, fullPath) => shell.openPath(fullPath));
    ipcMain.handle('app-quit', () => app.quit());
    ipcMain.handle('clipboard-writeChain', (event, json) => writeChainToClipboard(json));
    ipcMain.handle('clipboard-readForPaste', () => readClipboardForPaste(os.tmpdir()));
    ipcMain.handle('clipboard-writeImageFromURL', (event, url) => writePngDataUrlToClipboard(url));

    // File watching
    addBrowserWindow(mainWindow);
    ipcMain.handle('watch-files', (event, ps) => addFiles(ps));
    ipcMain.handle('unwatch-files', (event, ps) => removeFiles(ps));
};

/**
 * The handlers the renderer calls at its start, registered before it loads: they answer once the
 * backend process has started, which runs beside the window's loading.
 */
const registerEventHandlerBackendInfo = (
    backendPromise: Promise<BackendProcess>,
    uiCache: UiCache | undefined
) => {
    ipcMain.handle('owns-backend', async () => (await backendPromise).owned);
    ipcMain.handle('get-backend-url', async () => (await backendPromise).url);
    ipcMain.handle('get-python', async () => (await backendPromise).python);
    ipcMain.handle('filter-job', async (_, job) => sendFilterJob((await backendPromise).url, job));

    ipcMain.handle('get-ui-cache', async () => uiCache?.read());
    ipcMain.on('update-ui-cache', (_, data) => {
        uiCache?.write(data).catch(log.error);
    });
};

const registerEventHandlerPostSetup = (
    mainWindow: BrowserWindowWithSafeIpc,
    backend: BackendProcess,
    settingsWriter: SettingsWriter
) => {
    if (backend.owned) {
        exitOnBackendFailure(backend, settingsWriter);
    }

    ipcMain.handle('restart-backend', async () => {
        if (backend.owned) {
            await backend.restart();
        } else {
            log.warn('Tried to restart non-owned backend');
        }
    });

    let hasUnsavedChanges = false;
    ipcMain.on('update-has-unsaved-changes', (_, value) => {
        hasUnsavedChanges = value;
    });

    let forceExit = false;
    ipcMain.on('exit-after-save', () => {
        forceExit = true;
        mainWindow.close();
    });

    // A downloaded update installs on the next restart: its installer starts the app again.
    let stagedUpdate: StagedUpdate | undefined;
    const relaunch = async () => {
        if (stagedUpdate) {
            try {
                await startInstaller(stagedUpdate);
                return;
            } catch (error) {
                log.error(`Could not start the update's installer: ${String(error)}`);
            }
        }
        app.relaunch();
    };

    const restartChainner = (): void => {
        if (backend.owned) {
            backend
                .tryKill()
                .then(() => settingsWriter.flush())
                .finally(() => {
                    relaunch()
                        .catch(log.error)
                        .finally(() => app.exit());
                })
                .catch(log.error);
        }
    };

    ipcMain.on('reboot-after-save', () => {
        restartChainner();
    });

    /** Asks about the chain's unsaved changes; whether the user canceled. */
    const handleUnsavedChanges = (
        event: Electron.Event,
        onSave: () => void,
        onDontSave?: () => void
    ): boolean => {
        const choice = dialog.showMessageBoxSync(mainWindow, {
            type: 'question',
            title: 'Unsaved changes',
            message: 'The current chain has unsaved changes.',
            buttons: ['&Save', "Do&n't Save", 'Cancel'],
            defaultId: 0,
            cancelId: 2,
            noLink: true,
            normalizeAccessKeys: true,
        });
        if (choice === 1) {
            if (onDontSave) {
                onDontSave();
            }
        } else if (choice === 2) {
            event.preventDefault();
            return true;
        } else {
            event.preventDefault();
            onSave();
        }
        return false;
    };

    ipcMain.handle('relaunch-application', (event) => {
        if (hasUnsavedChanges) {
            handleUnsavedChanges(
                event,
                () => {
                    mainWindow.webContents.send('save-before-reboot');
                },
                () => {
                    restartChainner();
                }
            );
        } else {
            restartChainner();
        }
    });

    // update: download, check and unpack the latest release, then install it on a restart
    ipcMain.handle('download-update', async () => {
        // checked before the download: installing restarts the app, which only an owned backend can
        if (!backend.owned) {
            throw new Error('chaiNNer-C runs on a backend it did not start, so it cannot restart.');
        }
        if (stagedUpdate) {
            await discardUpdate(stagedUpdate);
            stagedUpdate = undefined;
        }
        stagedUpdate = await stageUpdate((percentage) => {
            if (!mainWindow.isDestroyed()) {
                mainWindow.webContents.send('update-download-progress', percentage);
            }
        });
        return stagedUpdate.release;
    });
    ipcMain.handle('install-update', async (event) => {
        if (!stagedUpdate) {
            throw new Error('No update has been downloaded.');
        }
        if (!backend.owned) {
            throw new Error('chaiNNer-C runs on a backend it did not start, so it cannot restart.');
        }
        const canceled =
            hasUnsavedChanges &&
            handleUnsavedChanges(
                event,
                () => mainWindow.webContents.send('save-before-reboot'),
                restartChainner
            );
        if (!hasUnsavedChanges) {
            restartChainner();
        }
        if (canceled) {
            await discardUpdate(stagedUpdate);
            stagedUpdate = undefined;
        }
        return !canceled;
    });
    ipcMain.handle('take-update-result', () => takeUpdateResult());

    mainWindow.on('close', (event) => {
        if (forceExit) {
            // we want to exit and nothing in here may stop this
            return;
        }
        if (hasUnsavedChanges) {
            handleUnsavedChanges(event, () => {
                mainWindow.webContents.send('save-before-exit');
            });
        }
    });
};

const createBackend = async (token: ProgressToken, args: OpenArguments) => {
    log.info(`chaiNNer-C ${chainnerCVersion} (upstream ${version})`);

    return setupBackend(token, getRootDir(), args.remoteBackend);
};

const setupProgressListeners = (
    mainWindow: BrowserWindow,
    progressController: ProgressController
) => {
    let progressFinished = false;
    let lastProgress: Progress | undefined;

    // This is a hack that solves 2 problems at one:
    // 1. Even after 'ready-to-show', React might still not be ready,
    //    so it's hard to say when we should re-send the last progress.
    // 2. The splash screen sometimes randomly reloads which resets the displayed progress.
    const intervalId = setInterval(() => {
        if (progressFinished || mainWindow.isDestroyed()) {
            clearInterval(intervalId);
            return;
        }

        if (lastProgress) {
            mainWindow.webContents.send('setup-progress', lastProgress);
        }
    }, 100);

    progressController.addProgressListener((progress) => {
        lastProgress = { ...progress };

        if (progress.totalProgress === 1) {
            progressFinished = true;
        }
    });

    progressController.addInterruptListener(async (interrupt) => {
        const options = interrupt.options ?? [];

        let messageBoxOptions: MessageBoxOptions;
        if (interrupt.type === 'critical error') {
            if (!mainWindow.isDestroyed()) {
                mainWindow.hide();
            }

            messageBoxOptions = {
                type: 'error',
                title: interrupt.title ?? 'Critical error occurred',
                buttons: [...options.map((o) => o.title), 'Exit'],
                defaultId: options.length,
                cancelId: options.length,
                message: interrupt.message,
            };
        } else {
            messageBoxOptions = {
                type: 'warning',
                title: interrupt.title ?? 'Critical error occurred',
                buttons: [...options.map((o) => o.title), 'Ok'],
                defaultId: options.length,
                cancelId: options.length,
                message: interrupt.message,
            };
        }

        const { response } = await dialog.showMessageBox(messageBoxOptions);
        if (response < options.length) {
            const { action } = options[response];

            try {
                switch (action.type) {
                    case 'open-url': {
                        await shell.openExternal(action.url);
                        break;
                    }
                    case 'run': {
                        action.action();
                        break;
                    }
                    default:
                        return assertNever(action);
                }
            } catch (error) {
                log.error(`Failed to execute action of type ${action.type}`, error);
            }
        }

        if (interrupt.type === 'critical error') {
            progressFinished = true;
            app.exit(1);
        }
    });
};

export const createMainWindow = async (args: OpenArguments, settings: ChainnerSettings) => {
    const mainWindow = new BrowserWindow({
        width: settings.lastWindowSize.width,
        height: settings.lastWindowSize.height,
        backgroundColor: '#1A202C',
        minWidth: 720,
        minHeight: 640,
        darkTheme: nativeTheme.shouldUseDarkColors,
        roundedCorners: true,
        webPreferences: {
            webSecurity: false,
            nodeIntegration: false,
            nodeIntegrationInWorker: false,
            contextIsolation: true,
            v8CacheOptions: 'bypassHeatCheck',
            preload: path.join(__dirname, '/preload.js'),
        },
        icon: `${__dirname}/../public/icons/cross_platform/icon`,
        show: false,
    }) as BrowserWindowWithSafeIpc;

    mainWindow.webContents.setWindowOpenHandler(({ url }) => {
        shell.openExternal(url).catch(log.error);
        return { action: 'deny' };
    });

    const progressController = new ProgressController();

    setupProgressListeners(mainWindow, progressController);

    const settingsWriter = new SettingsWriter();

    try {
        registerEventHandlerPreSetup(mainWindow, args, settings, settingsWriter);

        // The backend starts while the window loads. A remote backend's node list is not cached:
        // its Python and packages are not on this computer.
        const backendPromise = createBackend(SubProgress.slice(progressController, 0, 0.25), args);
        stopBackendOnQuit(backendPromise);
        const uiCache = args.remoteBackend
            ? undefined
            : new UiCache(
                  getUiCacheFile(getRootDir()),
                  async () => (await backendPromise).python,
                  path.dirname(getBackendPath())
              );
        registerEventHandlerBackendInfo(backendPromise, uiCache);

        let shown = false;
        const showWindow = () => {
            if (shown || mainWindow.isDestroyed()) return;
            shown = true;
            mainWindow.show();
            if (settings.lastWindowSize.maximized) {
                mainWindow.maximize();
            }
        };
        mainWindow.once('ready-to-show', showWindow);
        // Under native Wayland, 'ready-to-show' sometimes never fires for a window created with
        // `show: false`, which then stays hidden: https://github.com/electron/electron/issues/48859
        if (process.platform === 'linux') {
            mainWindow.webContents.once('did-finish-load', showWindow);
        }

        const loading = mainWindow.loadURL(
            MAIN_WINDOW_VITE_DEV_SERVER_URL ||
                serveRenderer(path.join(__dirname, `../renderer/${MAIN_WINDOW_VITE_NAME}`))
        );

        const backend = await backendPromise;
        registerEventHandlerPostSetup(mainWindow, backend, settingsWriter);

        const sse = new EventSource(`${backend.url}/setup-sse`, {
            withCredentials: true,
        });
        sse.onopen = () => {
            log.info('Successfully connected to setup SSE.');
        };

        const backendStatusProgressSlice = SubProgress.slice(progressController, 0.25, 0.95);
        sse.addEventListener('backend-status', (e: MessageEvent<string>) => {
            if (e.data) {
                const data = JSON.parse(e.data) as BackendEventMap['backend-status'];
                backendStatusProgressSlice.submitProgress({
                    status: data.message,
                    totalProgress: data.progress,
                    statusProgress: data.statusProgress ?? undefined,
                });
            }
        });
        // a failed update of a package leaves the backend on the older one: the nodes and models
        // that need the new one do not load, which nothing else would tell
        sse.addEventListener('startup-install-failed', (e: MessageEvent<string>) => {
            if (!e.data) return;
            const data = JSON.parse(e.data) as BackendEventMap['startup-install-failed'];
            progressController
                .submitInterrupt({
                    type: 'warning',
                    title: t('setup.installFailedTitle', 'A package could not be updated'),
                    message:
                        `${t(
                            'setup.installFailed',
                            '{{packages}} could not be installed, so chaiNNer runs with the older version: models that need the new one (such as RSR) will not load. The next start tries again.',
                            { packages: data.packages.join(', ') }
                        )} ${t(
                            'setup.installProxyHint',
                            'It needs internet access; a proxy must be set in HTTPS_PROXY.'
                        )}` +
                        `

${t('setup.errorLabel', 'Error:')} ${data.error}`,
                })
                .catch(log.error);
        });

        await loading;
    } catch (error) {
        if (error instanceof CriticalError) {
            await progressController.submitInterrupt(error.interrupt);
        } else {
            log.error(error);
            await progressController.submitInterrupt({
                type: 'critical error',
                message: `Unable to set up the backend: ${String(error)}`,
            });
        }

        return;
    }

    if (args.devtools && !mainWindow.isDestroyed()) {
        mainWindow.webContents.openDevTools();
    }
};
