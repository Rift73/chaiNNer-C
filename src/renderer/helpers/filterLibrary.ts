import { InputId, NodeData } from '../../common/common-types';
import {
    FilterTransportReply,
    filterJobCancellable,
    filterJobReportsProgress,
    filterJobRestartsWorker,
    filterReplyResult,
    makeDiscardJob,
} from '../../common/filters/api';
import {
    FilterCancelReply,
    FilterCatalog,
    FilterCatalogEntry,
    FilterError,
    FilterJob,
    FilterJobKind,
    FilterLayout,
    FilterMethodPlace,
    FilterNode,
    FilterReplyByKind,
    FilterResult,
    FilterSetLayoutRequest,
    FilterStage,
} from '../../common/filters/types';
import { assertNever } from '../../common/util';
import { checkNodeName, validatePlacement } from '../components/filterLibrary/nodeName';
import {
    FilterLibraryBusy,
    FilterLibraryError,
    LibraryPackage,
    ManageEntry,
    ManageNode,
    PlacementNode,
    PlacementNotice,
    PlacementRow,
    PlacementRowChange,
} from '../components/filterLibrary/props';

// The Filter Library window's state and decisions, without React (native/app/src/core/
// filter_library_model.cpp and the job handling of platform/filter_library_dialog.cpp).

export const ANY_FUNCTION = 'Any Function';

/** A table's entry, or undefined when the table has none (the replies' tables are keyed by id). */
const entryOf = <T>(table: Readonly<Record<string, T>>, key: string): T | undefined =>
    Object.prototype.hasOwnProperty.call(table, key) ? table[key] : undefined;

/** A finished job's outcome, shown in the band (the container gives each its text). */
export type FilterNotice =
    | { kind: 'installed'; packages: string[]; warnings: string[] }
    | { kind: 'removed'; packages: string[]; warnings: string[] }
    | { kind: 'saved'; warnings: string[] }
    | { kind: 'cancelled' }
    | { kind: 'refused'; files: string[] };

/** How the band draws a notice: a cancel is information, refused files a warning. */
export const noticeTone = (notice: FilterNotice): 'success' | 'info' | 'warning' => {
    if (notice.kind === 'cancelled') return 'info';
    if (notice.kind === 'refused') return 'warning';
    return 'success';
};

export type FilterMessage =
    | { type: 'error'; error: FilterError; retry: FilterJob | null }
    | { type: 'notice'; notice: FilterNotice };

export interface FilterRunningJob {
    job: FilterJob;
    progress: number;
    message: string;
    cancelling: boolean;
}

export interface FilterPlacement {
    stageId: string;
    baseRevision: number;
    rows: PlacementRow[];
    /** A commit was refused as stale: the next layout is the base of the next try. */
    rebase: boolean;
}

export interface FilterLibraryState {
    catalog: FilterCatalog | null;
    /** The catalog request failed: no new one until Retry. */
    catalogFailed: boolean;
    /** A commit or removal changed what is installed: the catalog is loaded again. */
    catalogStale: boolean;
    layout: FilterLayout | null;
    /** The layout request failed: no new one until Retry. */
    layoutFailed: boolean;
    layoutStale: boolean;
    running: FilterRunningJob | null;
    stage: FilterStage | null;
    placement: FilterPlacement | null;
    message: FilterMessage | null;
    /** Close was asked for while a stage ran or a stage was open: it closes once that has ended. */
    closePending: boolean;
    /** The window may close now (the container closes it and dispatches 'reopen' when opened again). */
    closed: boolean;
    /** The Add view's last choice and the items it refused. */
    addChosen: string[];
    addRefused: string[];
}

export const initialFilterLibraryState: FilterLibraryState = {
    catalog: null,
    catalogFailed: false,
    catalogStale: false,
    layout: null,
    layoutFailed: false,
    layoutStale: false,
    running: null,
    stage: null,
    placement: null,
    message: null,
    closePending: false,
    closed: false,
    addChosen: [],
    addRefused: [],
};

/** A finished job's result, typed by its kind. */
export type FilterFinished = {
    [K in FilterJobKind]: { kind: K; result: FilterResult<FilterReplyByKind[K]> };
}[FilterJobKind];

/** The main process's answer to `job`, read by the job's kind. */
export const finishedFromReply = (job: FilterJob, reply: FilterTransportReply): FilterFinished => {
    switch (job.kind) {
        case 'catalog':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'layout':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'stage':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'update':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'discard':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'commit':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'remove':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'setLayout':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        case 'cancel':
            return { kind: job.kind, result: filterReplyResult(job.kind, reply) };
        default:
            return assertNever(job);
    }
};

export type FilterLibraryAction =
    /** `user`: started by the user (the message band is cleared), else a load or refresh. */
    | { type: 'start'; job: FilterJob; user: boolean }
    | { type: 'progress'; message: string; progress: number }
    | { type: 'finish'; finished: FilterFinished }
    | { type: 'cancelSent' }
    | { type: 'cancelDone'; result: FilterResult<FilterCancelReply> }
    | { type: 'refused'; error: FilterError }
    | { type: 'changeRow'; index: number; change: PlacementRowChange }
    | { type: 'addFiles'; chosen: string[]; refused: string[] }
    | { type: 'dismiss' }
    /** Retry of a failed catalog or layout load. */
    | { type: 'retryLoad' }
    | { type: 'close' }
    | { type: 'reopen' };

// ---- errors ----

/** A job asked for while another runs; `message`: filterLibrary.errors.notReady's text. */
export const notReadyError = (message: string): FilterError => ({
    code: 'transport',
    codeText: 'transport',
    message,
    detail: null,
    httpStatus: 0,
});

/** busy names its job: "run" (a chain is running) or "recovery" (an unfinished install). */
export const busyReason = (error: FilterError): 'run' | 'recovery' | undefined => {
    if (error.code !== 'busy' || !error.detail) return undefined;
    const { job } = error.detail;
    return job === 'run' || job === 'recovery' ? job : undefined;
};

/** The band offers to send a refused request again only when a chain was running. */
export const errorOffersRetry = (error: FilterError): boolean => busyReason(error) === 'run';

export const errorBand = (
    message: FilterMessage | null,
    state: Pick<
        FilterLibraryState,
        'catalog' | 'catalogFailed' | 'layout' | 'layoutFailed' | 'running'
    >
): FilterLibraryError | undefined => {
    if (message?.type !== 'error') return undefined;
    const { error } = message;
    return {
        code: error.code,
        busyReason: busyReason(error),
        // an unknown code is shown as the backend sent it, before its message
        message: error.code === 'unknown' ? `${error.codeText}: ${error.message}` : error.message,
        retry:
            state.running === null &&
            (message.retry !== null ||
                (state.catalogFailed && state.catalog === null) ||
                (state.layoutFailed && state.layout === null)),
    };
};

// ---- placement ----

/** The node names a function may go to: the layout's nodes and Any Function. */
export const placementTargets = (layout: FilterLayout): string[] => [
    ...layout.nodes.map((node) => node.name),
    ANY_FUNCTION,
];

export const placementNodes = (layout: FilterLayout): PlacementNode[] =>
    layout.nodes.map((node) => ({ name: node.name, builtin: node.builtin }));

/** One row per staged function: the suggested node when it exists, else a new node of that name. */
export const makePlacement = (stage: FilterStage, layout: FilterLayout): FilterPlacement => {
    const targets = placementTargets(layout);
    const rows = stage.packages.flatMap((pkg) =>
        pkg.functions.map((fn): PlacementRow => {
            const placed = entryOf(layout.methods, fn.id);
            return {
                functionId: fn.id,
                packageName: pkg.name,
                node: fn.suggested_node,
                newNode: !targets.includes(fn.suggested_node),
                label: placed?.label ?? fn.suggested_label,
                hide: placed?.hide ?? false,
                alreadyPlaced: placed?.family !== undefined,
            };
        })
    );
    return { stageId: stage.stage_id, baseRevision: layout.revision, rows, rebase: false };
};

/** Whether every row can be committed: an existing target, or a new node's name that is free. */
export const placementValid = (placement: FilterPlacement, layout: FilterLayout): boolean => {
    const targets = placementTargets(layout);
    const known = placement.rows.every(
        (row) => row.alreadyPlaced || row.newNode || targets.includes(row.node)
    );
    return (
        known &&
        validatePlacement(placement.rows, placementNodes(layout), layout.reserved).every(
            (problem) => problem === undefined
        )
    );
};

/** The commit's request; null for a placement that has problems. */
export const makeCommitJob = (
    placement: FilterPlacement,
    layout: FilterLayout
): FilterJob | null => {
    if (!placementValid(placement, layout)) return null;
    const newNodes: { name: string }[] = [];
    const placements: Record<string, FilterMethodPlace> = {};
    // a function the layout places already keeps its place
    for (const row of placement.rows.filter((r) => !r.alreadyPlaced)) {
        if (row.newNode && !newNodes.some((node) => node.name === row.node)) {
            newNodes.push({ name: row.node });
        }
        placements[row.functionId] = { family: row.node, label: row.label, hide: row.hide };
    }
    return {
        kind: 'commit',
        body: {
            stage_id: placement.stageId,
            base_revision: placement.baseRevision,
            new_nodes: newNodes,
            placements,
        },
    };
};

export const changePlacementRow = (
    placement: FilterPlacement,
    index: number,
    change: PlacementRowChange
): FilterPlacement => ({
    ...placement,
    rows: placement.rows.map((row, i) =>
        i === index && !row.alreadyPlaced ? { ...row, ...change } : row
    ),
});

/** The placement step's header and, above the rows, the packages that were skipped or need attention. */
export const stageSummary = (
    stage: FilterStage
): { packages: string[]; functionCount: number; notices: PlacementNotice[] } => {
    const notices: PlacementNotice[] = stage.skipped.map((skipped) => ({
        kind: 'skipped',
        package: skipped.identifier,
        reason: skipped.reason ?? '',
    }));
    for (const pkg of stage.packages) {
        for (const requirement of pkg.requires) {
            if (requirement.status !== 'satisfied') {
                notices.push({
                    kind: 'missing',
                    package: pkg.name,
                    requirement: requirement.requirement,
                });
            }
        }
        for (const error of pkg.errors) {
            notices.push({ kind: 'error', package: pkg.name, detail: error });
        }
        if (pkg.left_out.length > 0) {
            notices.push({ kind: 'leftOut', package: pkg.name, functions: pkg.left_out });
        }
    }
    return {
        packages: stage.packages.map((pkg) => pkg.name),
        functionCount: stage.packages.reduce((sum, pkg) => sum + pkg.functions.length, 0),
        notices,
    };
};

// ---- the job flow ----

const showError = (
    state: FilterLibraryState,
    error: FilterError,
    job: FilterJob | null
): FilterLibraryState => ({
    ...state,
    message: { type: 'error', error, retry: errorOffersRetry(error) ? job : null },
});

const placementOnLayout = (state: FilterLibraryState): FilterLibraryState => {
    const { layout, stage, placement } = state;
    if (!layout || !stage) return state;
    if (!placement) return { ...state, placement: makePlacement(stage, layout) };
    if (placement.rebase) {
        // the rows keep the user's choices; the refreshed layout is the base of the next try
        return {
            ...state,
            placement: { ...placement, baseRevision: layout.revision, rebase: false },
        };
    }
    return state;
};

const finish = (
    state: FilterLibraryState,
    job: FilterJob,
    finished: FilterFinished
): FilterLibraryState => {
    let next: FilterLibraryState = { ...state, running: null };
    if (filterJobRestartsWorker(finished.kind)) {
        // the worker started again (also after a failure): what it lists is loaded again
        next = {
            ...next,
            layoutStale: true,
            catalogStale: next.catalogStale || finished.kind !== 'setLayout',
        };
    }
    if (state.closePending) {
        if ((finished.kind === 'stage' || finished.kind === 'update') && finished.result.ok) {
            // a stage that ended before the cancel reached it is discarded before closing
            return { ...next, stage: finished.result.value, placement: null };
        }
        if (finished.kind === 'discard') {
            return { ...next, stage: null, placement: null, closed: true, closePending: false };
        }
        return { ...next, closed: true, closePending: false };
    }
    switch (finished.kind) {
        case 'catalog': {
            const { result } = finished;
            next = { ...next, catalogStale: false, catalogFailed: !result.ok };
            if (!result.ok) return showError(next, result.error, job);
            return { ...next, catalog: result.value };
        }
        case 'layout': {
            const { result } = finished;
            next = { ...next, layoutStale: false, layoutFailed: !result.ok };
            if (!result.ok) return showError(next, result.error, job);
            return placementOnLayout({ ...next, layout: result.value });
        }
        case 'stage':
        case 'update': {
            const { result } = finished;
            if (!result.ok) {
                if (result.error.code === 'cancelled') {
                    return {
                        ...next,
                        message: { type: 'notice', notice: { kind: 'cancelled' } },
                    };
                }
                return showError(next, result.error, job);
            }
            return placementOnLayout({ ...next, stage: result.value, placement: null });
        }
        case 'commit': {
            const { result } = finished;
            if (!result.ok) {
                next = showError(next, result.error, job);
                if (result.error.code === 'stale_layout' && next.placement) {
                    return { ...next, placement: { ...next.placement, rebase: true } };
                }
                return next;
            }
            return {
                ...next,
                stage: null,
                placement: null,
                message: {
                    type: 'notice',
                    notice: {
                        kind: 'installed',
                        packages: result.value.installed,
                        warnings: result.value.warnings,
                    },
                },
            };
        }
        case 'discard': {
            const { result } = finished;
            next = { ...next, stage: null, placement: null };
            return result.ok ? next : showError(next, result.error, job);
        }
        case 'remove': {
            const { result } = finished;
            if (!result.ok) return showError(next, result.error, job);
            return {
                ...next,
                message: {
                    type: 'notice',
                    notice: {
                        kind: 'removed',
                        packages: result.value.removed,
                        warnings: result.value.warnings,
                    },
                },
            };
        }
        case 'setLayout': {
            const { result } = finished;
            if (!result.ok) return showError(next, result.error, job);
            return {
                ...next,
                message: {
                    type: 'notice',
                    notice: { kind: 'saved', warnings: result.value.warnings },
                },
            };
        }
        case 'cancel': {
            const { result } = finished;
            return result.ok ? next : showError(next, result.error, job);
        }
        default:
            return assertNever(finished);
    }
};

export const filterLibraryReducer = (
    state: FilterLibraryState,
    action: FilterLibraryAction
): FilterLibraryState => {
    switch (action.type) {
        case 'start':
            return {
                ...state,
                running: { job: action.job, progress: 0, message: '', cancelling: false },
                message: action.user ? null : state.message,
            };
        case 'progress':
            if (!state.running) return state;
            return {
                ...state,
                running: { ...state.running, message: action.message, progress: action.progress },
            };
        case 'finish':
            if (!state.running) return state;
            return finish(state, state.running.job, action.finished);
        case 'cancelSent':
            if (!state.running) return state;
            return { ...state, running: { ...state.running, cancelling: true } };
        case 'cancelDone': {
            // an accepted cancel keeps "Cancelling..." until the job itself ends; an idle one
            // ({"cancelled": null}) is no error; a refused one is, and Cancel can be tried again
            if (action.result.ok) return state;
            const running = state.running && { ...state.running, cancelling: false };
            return showError({ ...state, running }, action.result.error, null);
        }
        case 'refused':
            return showError(state, action.error, null);
        case 'changeRow':
            if (!state.placement || state.running) return state;
            return {
                ...state,
                placement: changePlacementRow(state.placement, action.index, action.change),
            };
        case 'addFiles':
            return {
                ...state,
                addChosen: action.chosen,
                addRefused: action.refused,
                message:
                    action.refused.length > 0
                        ? {
                              type: 'notice',
                              notice: { kind: 'refused', files: action.refused },
                          }
                        : state.message,
            };
        case 'dismiss':
            return { ...state, message: null };
        case 'retryLoad':
            return { ...state, catalogFailed: false, layoutFailed: false, message: null };
        case 'close':
            if (state.closed || state.closePending) return state;
            if (state.running && filterJobRestartsWorker(state.running.job.kind)) {
                // a commit, removal or layout change restarts the worker: the window waits for it
                return state;
            }
            if (state.running && filterJobCancellable(state.running.job.kind)) {
                // closing during a download cancels it; the window closes once it has ended
                return { ...state, closePending: true };
            }
            if (!state.running && state.stage) {
                // a staged download is never left behind: Close discards it
                return { ...state, closePending: true };
            }
            return { ...state, closed: true };
        case 'reopen':
            // a new opening shows no old outcome; a failed load is tried again
            return {
                ...state,
                closed: false,
                closePending: false,
                catalogFailed: false,
                layoutFailed: false,
                message: null,
                addChosen: [],
                addRefused: [],
            };
        default:
            return assertNever(action);
    }
};

/**
 * The job the window starts by itself, or null: a pending close's discard; nothing until the
 * backend is ready; the catalog, then the layout; after a change, the layout and the catalog
 * again. A failed catalog waits for Retry.
 */
export const nextAutomaticJob = (
    state: FilterLibraryState,
    backendReady: boolean
): FilterJob | null => {
    if (state.running || state.closed) return null;
    if (state.closePending) {
        return state.stage ? makeDiscardJob(state.stage.stage_id) : null;
    }
    if (!backendReady) return null;
    if (state.layoutStale) return { kind: 'layout' };
    if (state.catalogStale) return { kind: 'catalog', refresh: false };
    if (!state.catalog) return state.catalogFailed ? null : { kind: 'catalog', refresh: false };
    if (!state.layout) return state.layoutFailed ? null : { kind: 'layout' };
    return null;
};

/** A pending close needs the running stage cancelled (sent once). */
export const closeNeedsCancel = (state: FilterLibraryState): boolean =>
    state.closePending &&
    state.running !== null &&
    filterJobCancellable(state.running.job.kind) &&
    !state.running.cancelling;

export const busyProps = (running: FilterRunningJob | null): FilterLibraryBusy | undefined => {
    if (!running) return undefined;
    const { kind } = running.job;
    return {
        job: kind,
        progress: filterJobReportsProgress(kind) ? running.progress : null,
        message: running.message,
        canCancel: filterJobCancellable(kind),
        cancelling: running.cancelling,
    };
};

// ---- the library ----

export interface RemoveOffer {
    offered: boolean;
    /** Installed packages that need it, by name: Remove is refused. */
    requiredBy: string[];
    /** By name: installed only for it, required by nothing else. */
    unusedDependencies: string[];
}

/** Remove is offered for what the library installed, with the unused dependencies that may go too. */
export const removeOffer = (
    identifier: string,
    status: FilterCatalogEntry['status'] | null,
    layout: FilterLayout | null
): RemoveOffer => {
    const none: RemoveOffer = { offered: false, requiredBy: [], unusedDependencies: [] };
    if (!layout || status === 'available' || status === 'unsupported' || status === 'provided') {
        return none;
    }
    const record = entryOf(layout.installed, identifier);
    if (!record) return none;
    const recordOf = (id: string) => entryOf(layout.installed, id);
    return {
        offered: true,
        requiredBy: record.required_by.flatMap((id) => {
            const other = recordOf(id);
            return other ? [other.name] : [];
        }),
        unusedDependencies: record.dependencies.flatMap((id) => {
            const dependency = recordOf(id);
            if (!dependency || dependency.requested) return [];
            const onlyThis = dependency.required_by.every(
                (user) => user === identifier || !recordOf(user)
            );
            return onlyThis ? [dependency.name] : [];
        }),
    };
};

/** Where an installed package's functions are placed (in layout order); empty when it is not installed. */
const packageNodes = (identifier: string, layout: FilterLayout | null): string[] => {
    const record = layout ? entryOf(layout.installed, identifier) : undefined;
    if (!layout || !record) return [];
    const nodes: string[] = [];
    for (const fn of record.functions) {
        // the effective place first; a function the scan does not know yet goes by the layout
        const node =
            layout.placements.find((place) => place.id === fn)?.node_name ??
            entryOf(layout.methods, fn)?.family ??
            ANY_FUNCTION;
        if (!nodes.includes(node)) nodes.push(node);
    }
    return nodes;
};

const isInstalledState = (status: FilterCatalogEntry['status']) =>
    status === 'installed' || status === 'provided' || status === 'modified';

export const libraryPackages = (
    catalog: FilterCatalog,
    layout: FilterLayout | null
): LibraryPackage[] => {
    const names = new Map(catalog.packages.map((entry) => [entry.identifier, entry.name]));
    return catalog.packages.map((entry) => {
        const nodes = packageNodes(entry.identifier, layout);
        const offer = removeOffer(entry.identifier, entry.status, layout);
        return {
            identifier: entry.identifier,
            name: entry.name,
            category: entry.category ?? '',
            description: entry.description ?? '',
            website: entry.website ?? '',
            state: entry.status,
            reason: entry.status === 'unsupported' ? entry.reason ?? '' : '',
            installedVersion: entry.installed_version ?? '',
            latestVersion: entry.latest_version ?? '',
            dependencies: entry.dependencies.map((id) => names.get(id) ?? id),
            nodes,
            suggestedNode:
                nodes.length === 0 && !isInstalledState(entry.status)
                    ? entry.suggested_node ?? ''
                    : '',
            removable: offer.offered,
            requiredBy: offer.requiredBy,
            unusedDependencies: offer.unusedDependencies,
        };
    });
};

// ---- manage ----

/** Every node of the layout (built-in, then the user's), Any Function, with their entry counts. */
export const manageNodes = (layout: FilterLayout): ManageNode[] => {
    const out: ManageNode[] = layout.nodes.map((node) => ({
        key: node.key,
        name: node.name,
        user: !node.builtin,
        entries: 0,
    }));
    if (!out.some((node) => node.name === ANY_FUNCTION)) {
        out.push({ key: '', name: ANY_FUNCTION, user: false, entries: 0 });
    }
    for (const place of layout.placements) {
        let node = out.find((n) => n.name === place.node_name);
        if (!node) {
            // a family the node list leaves out (User Functions) is listed after Any Function
            node = { key: place.node_key ?? '', name: place.node_name, user: false, entries: 0 };
            out.push(node);
        }
        node.entries += 1;
    }
    return out;
};

export const manageEntries = (layout: FilterLayout): ManageEntry[] =>
    layout.placements.map((place) => {
        const record = place.package ? entryOf(layout.installed, place.package) : undefined;
        if (!place.package || !record) {
            return {
                id: place.id,
                label: place.label,
                nodeName: place.node_name,
                hidden: place.hidden,
            };
        }
        const offer = removeOffer(place.package, null, layout);
        const packageId = place.package;
        return {
            id: place.id,
            label: place.label,
            nodeName: place.node_name,
            hidden: place.hidden,
            package: {
                id: packageId,
                name: record.name,
                otherEntries: layout.placements
                    .filter((other) => other.package === packageId && other.id !== place.id)
                    .map((other) => other.label)
                    .sort((a, b) => a.localeCompare(b, undefined, { sensitivity: 'base' })),
                requiredBy: offer.requiredBy,
                unusedDependencies: offer.unusedDependencies,
            },
        };
    });

// ---- layout edits (the Manage view saves each action at once) ----

/** The user's edit of a layout, sent as the layout POST; built from the layout the backend last sent. */
export interface LayoutEdit {
    baseRevision: number;
    reserved: string[];
    /** A new node has an empty key (the backend gives it one). */
    nodes: FilterNode[];
    methods: Map<string, FilterMethodPlace>;
    changed: string[];
}

export const startLayoutEdit = (layout: FilterLayout): LayoutEdit => ({
    baseRevision: layout.revision,
    reserved: layout.reserved,
    nodes: layout.nodes.map((node) => ({ ...node })),
    methods: new Map(Object.entries(layout.methods).map(([id, place]) => [id, { ...place }])),
    changed: [],
});

const editMethod = (edit: LayoutEdit, id: string): FilterMethodPlace => {
    if (!edit.changed.includes(id)) edit.changed.push(id);
    const place = edit.methods.get(id) ?? {};
    edit.methods.set(id, place);
    return place;
};

const nodeExists = (edit: LayoutEdit, name: string) =>
    name === ANY_FUNCTION || edit.nodes.some((node) => node.name === name);

const nameProblem = (edit: LayoutEdit, name: string, exceptKey?: string) => {
    const others = edit.nodes.filter((node) => exceptKey === undefined || node.key !== exceptKey);
    return checkNodeName(
        name,
        others.map((node) => ({ name: node.name, builtin: node.builtin })),
        edit.reserved
    );
};

/** False (and nothing changes) for an empty id or a node that does not exist. */
export const editMove = (edit: LayoutEdit, id: string, nodeName: string): boolean => {
    if (!id || !nodeExists(edit, nodeName)) return false;
    editMethod(edit, id).family = nodeName;
    return true;
};

/** An empty label goes back to the shipped one. */
export const editRename = (edit: LayoutEdit, id: string, label: string): boolean => {
    if (!id) return false;
    const place = editMethod(edit, id);
    if (label) place.label = label;
    else delete place.label;
    return true;
};

export const editHide = (edit: LayoutEdit, id: string, hidden: boolean): boolean => {
    if (!id) return false;
    editMethod(edit, id).hide = hidden;
    return true;
};

/** A new user node; false when its name is not free. */
export const editAddNode = (edit: LayoutEdit, name: string): boolean => {
    if (nameProblem(edit, name) !== undefined) return false;
    edit.nodes.push({ key: '', name, builtin: false });
    return true;
};

/** The node keeps its key and takes the name; the backend moves its methods along. */
export const editRenameNode = (edit: LayoutEdit, key: string, name: string): boolean => {
    const node = edit.nodes.find((n) => n.key === key);
    if (!node || node.builtin || nameProblem(edit, name, key) !== undefined) return false;
    node.name = name;
    return true;
};

/**
 * The node's methods leave it: back to where the app ships them, or, with `toAnyFunction`, the
 * methods of installed packages go to Any Function.
 */
export const editDeleteNode = (
    edit: LayoutEdit,
    layout: FilterLayout,
    key: string,
    toAnyFunction: boolean
): boolean => {
    const index = edit.nodes.findIndex((n) => n.key === key);
    if (!key || index < 0 || edit.nodes[index].builtin) return false;
    const { name } = edit.nodes[index];
    edit.nodes.splice(index, 1);
    const owners = new Map(layout.placements.map((place) => [place.id, place.package]));
    const inNode = [...edit.methods].filter(([, place]) => place.family === name);
    for (const [id] of inNode) {
        if (toAnyFunction && owners.get(id)) editMethod(edit, id).family = ANY_FUNCTION;
        else delete editMethod(edit, id).family;
    }
    return true;
};

export const makeSetLayoutJob = (edit: LayoutEdit): FilterJob => {
    const methods: FilterSetLayoutRequest['methods'] = {};
    for (const id of edit.changed) {
        const place = edit.methods.get(id) ?? {};
        methods[id] = {
            family: place.family ?? null,
            label: place.label ?? null,
            hide: place.hide ?? null,
        };
    }
    return {
        kind: 'setLayout',
        body: {
            base_revision: edit.baseRevision,
            nodes: edit.nodes
                .filter((node) => !node.builtin)
                .map((node) =>
                    node.key ? { key: node.key, name: node.name } : { name: node.name }
                ),
            methods,
        },
    };
};

// ---- Add file ----

/**
 * The file types the stage takes (install.py: _PLUGIN_SUFFIXES, ".py", _ARCHIVE_SUFFIXES). A
 * folder is one package too.
 */
export const FILTER_FILE_TYPES = {
    plugin: ['dll', 'so', 'dylib'],
    script: ['py'],
    archive: ['zip', '7z', 'rar'],
} as const;

const ACCEPTED: readonly string[] = [
    ...FILTER_FILE_TYPES.plugin,
    ...FILTER_FILE_TYPES.script,
    ...FILTER_FILE_TYPES.archive,
];

export const filterFileAccepted = (path: string): boolean => {
    const name = path.split(/[\\/]/).pop() ?? '';
    const dot = name.lastIndexOf('.');
    return dot > 0 && ACCEPTED.includes(name.slice(dot + 1).toLowerCase());
};

/** Favourites and Recent: identifiers kept in the settings' storage, as native keeps them. */
export const FAVOURITES_STORAGE_KEY = 'filterLibrary.favourites';
export const RECENT_STORAGE_KEY = 'filterLibrary.recent';
export const RECENT_LIMIT = 10;

export const toggleFavourite = (favourites: readonly string[], identifier: string): string[] =>
    favourites.includes(identifier)
        ? favourites.filter((id) => id !== identifier)
        : [...favourites, identifier];

export const pushRecent = (recent: readonly string[], identifier: string): string[] =>
    [identifier, ...recent.filter((id) => id !== identifier)].slice(0, RECENT_LIMIT);

// ---- the node search ----

/** How many catalog entries the node search offers to install. */
export const INSTALL_HITS = 8;

/**
 * The node search's "Available to install" rows: catalog entries that can be installed (not
 * installed, not the ones that cannot run) whose name, category or description holds every term
 * of a non-empty query, by name.
 */
export const filterInstallHits = (
    catalog: FilterCatalog | null,
    query: string,
    limit = INSTALL_HITS
): FilterCatalogEntry[] => {
    const terms = query.toLowerCase().split(' ').filter(Boolean);
    if (!catalog || terms.length === 0) return [];
    return catalog.packages
        .filter((entry) => {
            if (entry.status !== 'available') return false;
            const haystack = [entry.name, entry.category ?? '', entry.description ?? '']
                .join('\n')
                .toLowerCase();
            return terms.every((term) => haystack.includes(term));
        })
        .sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }))
        .slice(0, limit);
};

/** The function ids the open chain's VapourSynth nodes run: their Method input (id 1). */
export const chainFunctionIds = (nodes: readonly Pick<NodeData, 'schemaId' | 'inputData'>[]) =>
    nodes.flatMap((node) => {
        if (!node.schemaId.startsWith('chainner:vapoursynth:')) return [];
        const method = node.inputData[1 as InputId];
        return typeof method === 'string' ? [method] : [];
    });
