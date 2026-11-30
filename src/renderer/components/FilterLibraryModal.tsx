import { memo, useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useReactFlow } from 'reactflow';
import { useContext } from 'use-context-selector';
import { EdgeData, NodeData } from '../../common/common-types';
import {
    filterJobRestartsWorker,
    filterReplyResult,
    makeDiscardJob,
    makeRemoveJob,
    makeStageJob,
    makeUpdateJob,
    transportError,
} from '../../common/filters/api';
import { FilterCatalog, FilterJob } from '../../common/filters/types';
import { log } from '../../common/log';
import { EMPTY_ARRAY, assertNever } from '../../common/util';
import { BackendContext } from '../contexts/BackendContext';
import {
    FAVOURITES_STORAGE_KEY,
    FILTER_FILE_TYPES,
    FilterNotice,
    LayoutEdit,
    RECENT_STORAGE_KEY,
    busyProps,
    chainFunctionIds,
    closeNeedsCancel,
    editAddNode,
    editDeleteNode,
    editHide,
    editMove,
    editRename,
    editRenameNode,
    errorBand,
    filterFileAccepted,
    filterLibraryReducer,
    finishedFromReply,
    initialFilterLibraryState,
    libraryPackages,
    makeCommitJob,
    makeSetLayoutJob,
    manageEntries,
    manageNodes,
    nextAutomaticJob,
    notReadyError,
    noticeTone,
    placementNodes,
    placementTargets,
    pushRecent,
    stageSummary,
    startLayoutEdit,
    toggleFavourite,
} from '../helpers/filterLibrary';
import { useBackendEventSourceListener } from '../hooks/useBackendEventSource';
import { useStored } from '../hooks/useStored';
import { ipcRenderer } from '../safeIpc';
import { FilterLibraryDialog } from './filterLibrary/FilterLibraryDialog';
import { FilterLibraryDialogProps, FilterLibraryViewId } from './filterLibrary/props';

export interface FilterLibraryModalProps {
    isOpen: boolean;
    onClose: () => void;
    /** A catalog entry to select on opening; empty for none. */
    initialSelection: string;
    /** Each catalog the window loads (the node search offers its entries). */
    onCatalog: (catalog: FilterCatalog) => void;
}

/**
 * The Filter Library window: its state (helpers/filterLibrary.ts) mapped onto the views' props.
 * Its requests go through the main process ('filter-job'); a commit, removal or layout change
 * restarts the backend's worker, after which the node list is loaded again as the Dependency
 * Manager does after an install.
 */
export const FilterLibraryModal = memo(
    ({ isOpen, onClose, initialSelection, onCatalog }: FilterLibraryModalProps) => {
        const { t } = useTranslation();
        const { isBackendReady, setupEventSource, refreshNodes, backendDownRef } =
            useContext(BackendContext);

        const { getNodes } = useReactFlow<NodeData, EdgeData>();
        const [state, dispatch] = useReducer(filterLibraryReducer, initialFilterLibraryState);
        const [view, setView] = useState<FilterLibraryViewId>('library');
        const [selected, setSelected] = useState('');
        const [selectedNode, setSelectedNode] = useState('');
        const [favourites, setFavourites] = useStored<readonly string[]>(
            FAVOURITES_STORAGE_KEY,
            EMPTY_ARRAY
        );
        const [recent, setRecent] = useStored<readonly string[]>(RECENT_STORAGE_KEY, EMPTY_ARRAY);

        const notReady = t(
            'filterLibrary.errors.notReady',
            'The backend is not ready, or another job is running.'
        );
        const runningRef = useRef(false);
        const runJob = useCallback(
            async (job: FilterJob, user: boolean): Promise<void> => {
                if (runningRef.current) {
                    dispatch({ type: 'refused', error: notReadyError(notReady) });
                    return;
                }
                runningRef.current = true;
                dispatch({ type: 'start', job, user });
                const restarts = filterJobRestartsWorker(job.kind);
                if (restarts) {
                    // the worker restarts: losing it for a while is not a failure
                    backendDownRef.current = true;
                }
                try {
                    const reply = await ipcRenderer
                        .invoke('filter-job', job)
                        .catch((error: unknown) => {
                            log.error(error);
                            return { failure: String(error) };
                        });
                    dispatch({ type: 'finish', finished: finishedFromReply(job, reply) });
                } finally {
                    runningRef.current = false;
                    if (restarts) {
                        backendDownRef.current = false;
                        refreshNodes();
                    }
                }
            },
            [backendDownRef, refreshNodes, notReady]
        );
        const startJob = useCallback(
            (job: FilterJob) => {
                runJob(job, true).catch(log.error);
            },
            [runJob]
        );

        const cancelJob = useCallback(() => {
            dispatch({ type: 'cancelSent' });
            ipcRenderer
                .invoke('filter-job', { kind: 'cancel' })
                .catch((error: unknown) => {
                    log.error(error);
                    return { failure: String(error) };
                })
                .then((reply) => {
                    dispatch({ type: 'cancelDone', result: filterReplyResult('cancel', reply) });
                })
                .catch(log.error);
        }, []);

        useBackendEventSourceListener(setupEventSource, 'package-install-status', (f) => {
            if (f) dispatch({ type: 'progress', message: f.message, progress: f.progress });
        });

        // opening: the asked-for entry is selected; a failed catalog may be loaded again
        useEffect(() => {
            if (isOpen) {
                dispatch({ type: 'reopen' });
                if (initialSelection) {
                    setView('library');
                    setSelected(initialSelection);
                }
            }
        }, [isOpen, initialSelection]);

        // the loads, the refresh after a change and a pending close's discard
        useEffect(() => {
            if (!isOpen) return;
            if (closeNeedsCancel(state)) {
                cancelJob();
                return;
            }
            const job = nextAutomaticJob(state, isBackendReady);
            if (job && !runningRef.current) runJob(job, false).catch(log.error);
        }, [isOpen, state, isBackendReady, runJob, cancelJob]);

        // the window may close: the next opening starts from a window that is not closing
        useEffect(() => {
            if (state.closed) {
                onClose();
                dispatch({ type: 'reopen' });
            }
        }, [state.closed, onClose]);

        const { catalog, layout, placement, stage, running, message } = state;
        useEffect(() => {
            if (catalog) onCatalog(catalog);
        }, [catalog, onCatalog]);
        const disabled = running !== null;

        const packages = useMemo(
            () => (catalog ? libraryPackages(catalog, layout) : null),
            [catalog, layout]
        );
        const nodes = useMemo(() => (layout ? manageNodes(layout) : null), [layout]);
        const entries = useMemo(() => (layout ? manageEntries(layout) : []), [layout]);

        const saveLayout = useCallback(
            (change: (edit: LayoutEdit) => boolean) => {
                if (!layout) {
                    dispatch({ type: 'refused', error: notReadyError(notReady) });
                    return;
                }
                const edit = startLayoutEdit(layout);
                if (change(edit)) startJob(makeSetLayoutJob(edit));
            },
            [layout, startJob, notReady]
        );

        const removePackage = useCallback(
            (identifier: string, removeUnusedDependencies: boolean) => {
                if (!layout) {
                    dispatch({ type: 'refused', error: notReadyError(notReady) });
                    return;
                }
                startJob(makeRemoveJob([identifier], layout.revision, removeUnusedDependencies));
            },
            [layout, startJob, notReady]
        );

        const stageFiles = useCallback(
            (paths: string[], folder: boolean) => {
                const accepted = folder ? paths : paths.filter(filterFileAccepted);
                const refused = paths
                    .filter((p) => !accepted.includes(p))
                    .map((p) => p.split(/[\\/]/).pop() ?? p);
                dispatch({ type: 'addFiles', chosen: accepted, refused });
                if (accepted.length > 0) startJob(makeStageJob([], accepted));
            },
            [startJob]
        );

        // a dropped item is a plugin, a script or an archive by its name, else a folder when it
        // can be listed as one
        const dropPaths = useCallback(
            (paths: string[]) => {
                Promise.all(
                    paths.map((p) =>
                        filterFileAccepted(p)
                            ? Promise.resolve(true)
                            : ipcRenderer.invoke('fs-readdir', p).then(
                                  () => true,
                                  () => false
                              )
                    )
                )
                    .then((accepted) => {
                        const staged = paths.filter((_, i) => accepted[i]);
                        const refused = paths
                            .filter((_, i) => !accepted[i])
                            .map((p) => p.split(/[\\/]/).pop() ?? p);
                        dispatch({ type: 'addFiles', chosen: staged, refused });
                        if (staged.length > 0) startJob(makeStageJob([], staged));
                    })
                    .catch(log.error);
            },
            [startJob]
        );

        const pickFile = useCallback(() => {
            const filters = [
                {
                    name: t('filterLibrary.addFile.types.all', 'Plugins, scripts and archives'),
                    extensions: [
                        ...FILTER_FILE_TYPES.plugin,
                        ...FILTER_FILE_TYPES.script,
                        ...FILTER_FILE_TYPES.archive,
                    ],
                },
                {
                    name: t('filterLibrary.addFile.types.plugin', 'VapourSynth plugin'),
                    extensions: [...FILTER_FILE_TYPES.plugin],
                },
                {
                    name: t('filterLibrary.addFile.types.script', 'Python script'),
                    extensions: [...FILTER_FILE_TYPES.script],
                },
                {
                    name: t('filterLibrary.addFile.types.archive', 'Archive'),
                    extensions: [...FILTER_FILE_TYPES.archive],
                },
            ];
            ipcRenderer
                .invoke(
                    'file-select',
                    filters,
                    false,
                    undefined,
                    t('filterLibrary.addFile.pickTitle', 'Add a plugin, a script or an archive'),
                    false
                )
                .then(({ canceled, filePaths }) => {
                    if (!canceled && filePaths.length > 0) stageFiles(filePaths, false);
                })
                .catch((error: unknown) => {
                    log.error(error);
                    dispatch({ type: 'refused', error: transportError(String(error)) });
                });
        }, [t, stageFiles]);

        const pickFolder = useCallback(() => {
            ipcRenderer
                .invoke(
                    'dir-select',
                    '',
                    t('filterLibrary.addFile.pickFolderTitle', 'Add a folder as one package')
                )
                .then(({ canceled, filePaths }) => {
                    if (!canceled && filePaths.length > 0) stageFiles(filePaths.slice(0, 1), true);
                })
                .catch((error: unknown) => {
                    log.error(error);
                    dispatch({ type: 'refused', error: transportError(String(error)) });
                });
        }, [t, stageFiles]);

        const openWebsite = useCallback(
            (url: string) => {
                if (!url.startsWith('https://') && !url.startsWith('http://')) return;
                ipcRenderer.invoke('open-url', url).catch((error: unknown) => {
                    log.error(error);
                    dispatch({
                        type: 'refused',
                        error: transportError(
                            t(
                                'filterLibrary.details.websiteFailed',
                                'Could not open {{url}} (error {{code}}).',
                                { url, code: String(error) }
                            )
                        ),
                    });
                });
            },
            [t]
        );

        const noticeText = (notice: FilterNotice): string => {
            switch (notice.kind) {
                case 'installed':
                    return [
                        t('filterLibrary.place.done', 'Installed: {{packages}}.', {
                            packages: notice.packages.join(', '),
                        }),
                        ...notice.warnings,
                    ].join(' ');
                case 'removed':
                    return [
                        t('filterLibrary.remove.done', 'Removed: {{packages}}.', {
                            packages: notice.packages.join(', '),
                        }),
                        ...notice.warnings,
                    ].join(' ');
                case 'saved':
                    return [
                        t('filterLibrary.manage.saved', 'Saved. The node list has been reloaded.'),
                        ...notice.warnings,
                    ].join(' ');
                case 'cancelled':
                    return t('filterLibrary.errors.cancelled', 'The install was cancelled.');
                case 'refused':
                    return t(
                        'filterLibrary.addFile.refused',
                        'Not a plugin (.dll), a script (.py), an archive or a folder: {{files}}',
                        { files: notice.files.join(', ') }
                    );
                default:
                    return assertNever(notice);
            }
        };

        const summary = stage ? stageSummary(stage) : null;

        const dialog: FilterLibraryDialogProps = {
            frame: {
                isOpen,
                onClose: () => dispatch({ type: 'close' }),
                closeDisabled: running !== null && filterJobRestartsWorker(running.job.kind),
                view,
                onViewChange: setView,
                tabsDisabled: disabled || placement !== null,
                busy: busyProps(running),
                onCancelJob: cancelJob,
                error: errorBand(message, state),
                onRetry: () => {
                    if (message?.type === 'error' && message.retry) startJob(message.retry);
                    else dispatch({ type: 'retryLoad' });
                },
                onDismissError: () => dispatch({ type: 'dismiss' }),
                notice: message?.type === 'notice' ? noticeText(message.notice) : undefined,
                noticeTone: message?.type === 'notice' ? noticeTone(message.notice) : undefined,
                backendWaiting: !isBackendReady && !(catalog && layout),
                onDropPaths: dropPaths,
            },
            library: {
                packages,
                catalogFailed: state.catalogFailed && catalog === null,
                favourites: [...favourites],
                recent: [...recent],
                selected,
                onSelect: setSelected,
                onInstall: (identifier) => {
                    setRecent((prev) => pushRecent(prev, identifier));
                    startJob(makeStageJob([identifier], []));
                },
                onUpdate: (identifier) => {
                    setRecent((prev) => pushRecent(prev, identifier));
                    startJob(makeUpdateJob([identifier]));
                },
                onRemove: removePackage,
                onToggleFavourite: (identifier) =>
                    setFavourites((prev) => toggleFavourite(prev, identifier)),
                onOpenWebsite: openWebsite,
                disabled,
            },
            add: {
                onPickFile: pickFile,
                onPickFolder: pickFolder,
                chosen: state.addChosen,
                refused: state.addRefused,
                disabled,
            },
            manage: {
                nodes,
                selectedNode,
                onSelectNode: setSelectedNode,
                entries,
                // the open chain's VapourSynth nodes' Method values: function ids (schema_gen.py)
                chainFunctionIds: isOpen ? chainFunctionIds(getNodes().map((n) => n.data)) : [],
                reservedNames: layout?.reserved ?? [],
                layoutNodes: layout ? placementNodes(layout) : [],
                onMoveEntry: (id, node, newNode) =>
                    saveLayout(
                        (edit) => (!newNode || editAddNode(edit, node)) && editMove(edit, id, node)
                    ),
                onRenameEntry: (id, label) => saveLayout((edit) => editRename(edit, id, label)),
                onHideEntry: (id, hidden) => saveLayout((edit) => editHide(edit, id, hidden)),
                onRemoveFilter: removePackage,
                onCreateNode: (name) => saveLayout((edit) => editAddNode(edit, name)),
                onRenameNode: (key, name) => saveLayout((edit) => editRenameNode(edit, key, name)),
                onDeleteNode: (key, toAnyFunction) =>
                    saveLayout(
                        (edit) =>
                            layout !== null && editDeleteNode(edit, layout, key, toAnyFunction)
                    ),
                disabled,
            },
            placement:
                placement && layout && summary
                    ? {
                          packages: summary.packages,
                          functionCount: summary.functionCount,
                          notices: summary.notices,
                          rows: placement.rows,
                          targets: placementTargets(layout),
                          nodes: placementNodes(layout),
                          reservedNames: layout.reserved,
                          onChangeRow: (index, change) =>
                              dispatch({ type: 'changeRow', index, change }),
                          onConfirm: () => {
                              const job = makeCommitJob(placement, layout);
                              if (job) startJob(job);
                          },
                          onBack: () => startJob(makeDiscardJob(placement.stageId)),
                          disabled,
                      }
                    : undefined,
        };

        return (
            <FilterLibraryDialog
                add={dialog.add}
                frame={dialog.frame}
                library={dialog.library}
                manage={dialog.manage}
                placement={dialog.placement}
            />
        );
    }
);
