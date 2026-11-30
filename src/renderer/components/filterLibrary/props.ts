/**
 * The props of the Filter Library views. The views are presentational: everything they show comes in
 * through these props and everything the user does goes out through the callbacks. The shapes below are
 * the views' own; whoever renders them maps its state onto them.
 */

export type FilterLibraryViewId = 'library' | 'add' | 'manage';

// ---- Frame ----

/** A job in progress. While one runs, the window shows `message`, the progress bar and (if allowed) Cancel. */
export interface FilterLibraryBusy {
    /** The job's name; its text is `filterLibrary.job.<job>` (catalog, layout, stage, commit, discard, remove, update, setLayout). */
    job: string;
    /** 0 to 1; null when the job reports none (the bar then shows no value). */
    progress: number | null;
    /** The backend's progress message; may be empty. */
    message: string;
    /** Whether Cancel is offered (downloads and updates; not a commit). */
    canCancel: boolean;
    /** True while a cancel request is on its way: Cancel is disabled and the text reads `filterLibrary.job.cancel`. */
    cancelling: boolean;
}

/** The error band. */
export interface FilterLibraryError {
    /** The error code (`filterLibrary.errors.<code>` is its title; an unknown code shows `filterLibrary.errors.unknown`). */
    code: string;
    /** For `busy`: `run` (a chain is running) or `recovery` (an unfinished install); selects the title. */
    busyReason?: 'run' | 'recovery';
    /** The backend's own message, shown under the title; may be empty. */
    message: string;
    /** More detail (a path, a stderr tail); may be empty. */
    detail?: string;
    /** Whether Retry is offered. */
    retry: boolean;
}

export interface FilterLibraryFrameProps {
    isOpen: boolean;
    /** Escape, Close and the X. The frame ignores them while `closeDisabled` is set. */
    onClose: () => void;
    closeDisabled: boolean;
    view: FilterLibraryViewId;
    onViewChange: (view: FilterLibraryViewId) => void;
    /** The tabs are disabled while a job runs or the placement step is open. */
    tabsDisabled: boolean;
    busy?: FilterLibraryBusy;
    onCancelJob: () => void;
    /**
     * Files or folders dropped on the window, as paths. The window takes a drop only while no job runs and
     * the placement step is closed; the receiver checks the types and reports refused ones (`AddViewProps.refused`).
     */
    onDropPaths?: (paths: string[]) => void;
    error?: FilterLibraryError;
    onRetry: () => void;
    onDismissError: () => void;
    /** A finished job's outcome ("Installed: ...", "Saved ..."); already translated. */
    notice?: string;
    /** The notice band's look; `success` when left out. */
    noticeTone?: 'success' | 'info' | 'warning';
    /** The backend is not ready yet: the body shows `filterLibrary.backend.waiting` and `starting`. */
    backendWaiting: boolean;
}

// ---- Library ----

export type PackageKind = 'plugin' | 'script' | 'python';

/** `provided`: the app already includes it. `unsupported`: it cannot run here. */
export type PackageState =
    | 'available'
    | 'installed'
    | 'update'
    | 'provided'
    | 'unsupported'
    | 'modified';

export interface LibraryPackage {
    identifier: string;
    name: string;
    /** Not shown (the native window shows none); kept so existing mappings still compile. */
    kind?: PackageKind;
    /** Empty when the catalog has none. */
    category: string;
    description: string;
    website: string;
    state: PackageState;
    /** Why it cannot run (`filterLibrary.reasons.<reason>`); empty unless `state` is `unsupported`. */
    reason: string;
    installedVersion: string;
    latestVersion: string;
    /** The names of the packages it needs. */
    dependencies: string[];
    /** Installed: the nodes its functions are placed in. */
    nodes: string[];
    /** Not installed: the node its functions would go to; empty when none is suggested. */
    suggestedNode: string;
    /** Installed packages only: whether Remove is offered. */
    removable: boolean;
    /** Installed packages that need it, by name; Remove is refused while there are any. */
    requiredBy: string[];
    /** What only it needed, by name; offered as "also remove" in the confirmation. */
    unusedDependencies: string[];
}

export interface FilterLibraryViewProps {
    /** Null until the catalog has loaded. */
    packages: LibraryPackage[] | null;
    /** The catalog request failed: the details pane shows `filterLibrary.details.noCatalog`. */
    catalogFailed: boolean;
    favourites: string[];
    /** Identifiers, most recent first. */
    recent: string[];
    /** The selected package's identifier; empty for none. The view calls `onSelect` with the first listed card when the selection is not listed. */
    selected: string;
    onSelect: (identifier: string) => void;
    onInstall: (identifier: string) => void;
    onUpdate: (identifier: string) => void;
    onRemove: (identifier: string, removeUnusedDependencies: boolean) => void;
    onToggleFavourite: (identifier: string) => void;
    onOpenWebsite: (url: string) => void;
    /** True while a job runs: the actions are disabled. */
    disabled: boolean;
}

// ---- Add ----

export interface AddViewProps {
    onPickFile: () => void;
    onPickFolder: () => void;
    /** What the last choice was, shown below the buttons (paths). */
    chosen: string[];
    /** Items that were refused, shown with `filterLibrary.addFile.refused`. */
    refused: string[];
    disabled: boolean;
}

// ---- Placement ----

export interface PlacementRow {
    functionId: string;
    /** The package's name. */
    packageName: string;
    /** The target node's name; for a new node, the name typed so far. */
    node: string;
    newNode: boolean;
    label: string;
    hide: boolean;
    /** An update's function that is placed already: its row is disabled. */
    alreadyPlaced: boolean;
}

export interface PlacementNode {
    name: string;
    builtin: boolean;
}

export type PlacementNotice =
    | { kind: 'skipped'; package: string; reason: string }
    | { kind: 'error'; package: string; detail: string }
    | { kind: 'missing'; package: string; requirement: string }
    | { kind: 'leftOut'; package: string; functions: string[] };

export interface PlacementRowChange {
    node?: string;
    newNode?: boolean;
    label?: string;
    hide?: boolean;
}

export interface PlacementViewProps {
    packages: string[];
    functionCount: number;
    notices: PlacementNotice[];
    rows: PlacementRow[];
    /** The names of the nodes a function may go to (the layout's nodes and Any Function). */
    targets: string[];
    /** The layout's nodes, to check a new node's name against. */
    nodes: PlacementNode[];
    /** Names a new node may not take. */
    reservedNames: string[];
    /** A change of one row; only the fields given change. Choosing "New node..." sends `newNode: true, node: ''`. */
    onChangeRow: (index: number, change: PlacementRowChange) => void;
    onConfirm: () => void;
    /** Back: the staged download is discarded. */
    onBack: () => void;
    /** True while the commit runs. */
    disabled: boolean;
}

// ---- Manage ----

export interface ManagePackage {
    id: string;
    name: string;
    /** The package's other entries, by name. */
    otherEntries: string[];
    /** Installed packages that need it, by name; Remove filter is refused while there are any. */
    requiredBy: string[];
    unusedDependencies: string[];
}

export interface ManageEntry {
    id: string;
    /** The name in the node's Method list. */
    label: string;
    nodeName: string;
    hidden: boolean;
    /** Set for entries of an installed package. */
    package?: ManagePackage;
}

export interface ManageNode {
    key: string;
    name: string;
    /** The user's own node: it can be renamed and deleted. */
    user: boolean;
    entries: number;
}

export interface ManageViewProps {
    /** Null until the layout has loaded. */
    nodes: ManageNode[] | null;
    selectedNode: string;
    onSelectNode: (name: string) => void;
    /** Every entry of every node; the view lists the selected node's, or searches all of them. */
    entries: ManageEntry[];
    /** Function ids the open chain uses; an action that changes one warns first. */
    chainFunctionIds: string[];
    /** Names a new node may not take, and the layout's nodes: for checking names. */
    reservedNames: string[];
    layoutNodes: PlacementNode[];
    /** `newNode`: `node` is the name of a node to create. */
    onMoveEntry: (id: string, node: string, newNode: boolean) => void;
    onRenameEntry: (id: string, label: string) => void;
    onHideEntry: (id: string, hidden: boolean) => void;
    onRemoveFilter: (packageId: string, removeUnusedDependencies: boolean) => void;
    onCreateNode: (name: string) => void;
    onRenameNode: (key: string, name: string) => void;
    /** `installedToAnyFunction`: the entries of installed packages go to Any Function instead of back where the app ships them. */
    onDeleteNode: (key: string, installedToAnyFunction: boolean) => void;
    /** True while a job runs: every action is disabled. */
    disabled: boolean;
}

/** The whole window. One body is shown: the placement step when `placement` is set, else the current view. */
export interface FilterLibraryDialogProps {
    frame: FilterLibraryFrameProps;
    library: FilterLibraryViewProps;
    add: AddViewProps;
    manage: ManageViewProps;
    placement?: PlacementViewProps;
}
