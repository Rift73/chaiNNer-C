// The filter library's requests and replies: the routes under /vapoursynth/filters/ in
// backend/src/server_host.py, as recorded in backend/tests/data/filters_api.

/** The codes of install.CODES, then the ones the host adds. */
export type FilterBackendErrorCode =
    | 'download_failed'
    | 'hash_mismatch'
    | 'extract_failed'
    | 'load_failed'
    | 'unsupported'
    | 'already_provided'
    | 'name_taken'
    | 'stale_layout'
    | 'bad_layout'
    | 'busy'
    | 'in_use'
    | 'bad_record'
    // any request that carries an Origin header (HTTP 403)
    | 'forbidden';

/**
 * Every error a request can end in: the backend's codes, a cancelled stage or update (HTTP 200,
 * status "cancelled"), a code this interface does not know, a reply that does not parse or lacks a
 * field, and a request that did not complete.
 */
export type FilterErrorCode =
    | FilterBackendErrorCode
    | 'cancelled'
    | 'unknown'
    | 'bad_reply'
    | 'transport';

/**
 * The parsed error of a request, whatever ended it: the backend's error reply ({"status": "error",
 * code, message, detail}; HTTP 409 for busy, 403 for forbidden, else 400), a cancelled stage or
 * update (HTTP 200, status "cancelled"), or the interface's own.
 */
export interface FilterError {
    code: FilterErrorCode;
    /** The code as the backend sent it (differs from `code` only for 'unknown'). */
    codeText: string;
    message: string;
    detail: Record<string, unknown> | null;
    /** bad_reply: the offending key, as a path ("packages[2].status"). */
    key?: string;
    /** 0 when the request did not complete. */
    httpStatus: number;
}

export type FilterResult<T> = { ok: true; value: T } | { ok: false; error: FilterError };

// ---- catalog: GET /vapoursynth/filters/catalog[?refresh=1] ----

export type FilterPackageStatus =
    | 'available'
    | 'installed'
    | 'update'
    | 'provided'
    | 'unsupported'
    | 'modified';

export interface FilterCatalogEntry {
    identifier: string;
    name: string;
    type: string;
    category: string | null;
    description: string | null;
    website: string | null;
    device: string[];
    status: FilterPackageStatus;
    source: string;
    /** Why it cannot run or is skipped ("api3", "no_plugin", ...); null when none. */
    reason: string | null;
    /** A release the API table does not know. */
    unchecked: boolean;
    pypiname: string | null;
    installed_version: string | null;
    latest_version: string | null;
    dependencies: string[];
    /** The node its functions would go to; null when the backend names none. */
    suggested_node: string | null;
}

export interface FilterCatalog {
    fetched_at: string | null;
    target: string;
    packages: FilterCatalogEntry[];
    /** The catalog's entries the backend left out, each with its reason. */
    refused: string[];
}

// ---- layout: GET /vapoursynth/filters/layout ----

export interface FilterNode {
    key: string;
    name: string;
    builtin: boolean;
}

export interface FilterMethodPlace {
    family?: string;
    label?: string;
    hide?: boolean;
}

export interface FilterInstalledFile {
    path: string;
    sha256: string;
}

/**
 * An installed.json record (the layout reply's `installed`, by identifier), as parsed: a record
 * always has its name, version, functions and files; an older or a file-installed one may lack the
 * rest, which then reads as null, false or empty.
 */
export interface FilterInstalledPackage {
    name: string;
    version: string;
    functions: string[];
    files: FilterInstalledFile[];
    type: string | null;
    source: string | null;
    category: string | null;
    description: string | null;
    website: string | null;
    namespace: string | null;
    /** Installed because the user asked for it, not only as another package's dependency. */
    requested: boolean;
    dependencies: string[];
    required_by: string[];
}

export interface FilterProblem {
    code: string;
    message: string;
    /** The installed package it concerns; null for a problem of layout.toml itself. */
    package: string | null;
}

/** Where a function the scan knows is now. */
export interface FilterPlacementEntry {
    id: string;
    /** null for a family the layout has no key for. */
    node_key: string | null;
    node_name: string;
    label: string;
    hidden: boolean;
    source: 'layout' | 'builtin';
    /** The installed package that owns it; null for the app's own functions. */
    package: string | null;
}

export interface FilterLayout {
    revision: number;
    nodes: FilterNode[];
    /** Every name a new node may not take. */
    reserved: string[];
    methods: Record<string, FilterMethodPlace>;
    /** The installed packages' functions that are in no node. */
    unplaced: string[];
    installed: Record<string, FilterInstalledPackage>;
    placements: FilterPlacementEntry[];
    problems: FilterProblem[];
}

// ---- stage and update: POST /vapoursynth/filters/stage, /vapoursynth/filters/update ----

export interface FilterStageRequest {
    identifiers: string[];
    /** Absolute paths of the user's files, folders or archives. */
    files: string[];
}

export interface FilterUpdateRequest {
    identifiers: string[];
}

export interface FilterParam {
    name: string;
    annotation: string;
    default: string | null;
    kind: string;
}

export interface FilterFunction {
    id: string;
    signature: FilterParam[];
    returns: string;
    doc: string;
    suggested_node: string;
    suggested_label: string;
}

/** A wheel's requirement that pip does not install. */
export interface FilterRequirement {
    requirement: string;
    name: string;
    status: 'satisfied' | 'missing';
    /** The catalog package, null when none. */
    identifier: string | null;
}

export interface FilterStagedPackage {
    identifier: string;
    name: string;
    version: string;
    source: string;
    functions: FilterFunction[];
    left_out: string[];
    errors: string[];
    requires: FilterRequirement[];
}

export interface FilterSkipped {
    identifier: string;
    reason: string | null;
}

export interface FilterStage {
    stage_id: string;
    packages: FilterStagedPackage[];
    skipped: FilterSkipped[];
}

// ---- discard: POST /vapoursynth/filters/discard ----

export interface FilterDiscardRequest {
    stage_id: string;
}

export interface FilterDiscardReply {
    status: 'ok';
}

// ---- commit: POST /vapoursynth/filters/commit ----

export interface FilterCommitRequest {
    stage_id: string;
    base_revision: number;
    new_nodes: { name: string }[];
    placements: Record<string, FilterMethodPlace>;
}

export interface FilterCommitReply {
    status: 'ok';
    revision: number;
    installed: string[];
    warnings: string[];
}

// ---- remove: POST /vapoursynth/filters/remove ----

export interface FilterRemoveRequest {
    identifiers: string[];
    base_revision: number;
    remove_unused_dependencies: boolean;
}

export interface FilterRemoveReply {
    status: 'ok';
    removed: string[];
    revision: number;
    warnings: string[];
}

// ---- layout change: POST /vapoursynth/filters/layout ----

export interface FilterSetLayoutRequest {
    base_revision: number;
    /** Every user node; a new one has no key. */
    nodes: { key?: string; name: string }[];
    /** The named keys of the methods it names; a null value deletes a key. */
    methods: Record<
        string,
        { family?: string | null; label?: string | null; hide?: boolean | null }
    >;
}

export interface FilterSetLayoutReply {
    status: 'ok';
    revision: number;
    warnings: string[];
}

// ---- cancel: POST /vapoursynth/filters/cancel ----

export interface FilterCancelReply {
    status: 'ok';
    /** The job that was cancelled; null when nothing was running. */
    cancelled: 'stage' | 'update' | null;
}

// ---- the requests as one union (the main process sends them; the renderer names them) ----

export type FilterJob =
    | { kind: 'catalog'; refresh: boolean }
    | { kind: 'layout' }
    | { kind: 'stage'; body: FilterStageRequest }
    | { kind: 'update'; body: FilterUpdateRequest }
    | { kind: 'discard'; body: FilterDiscardRequest }
    | { kind: 'commit'; body: FilterCommitRequest }
    | { kind: 'remove'; body: FilterRemoveRequest }
    | { kind: 'setLayout'; body: FilterSetLayoutRequest }
    | { kind: 'cancel' };

export type FilterJobKind = FilterJob['kind'];

export interface FilterReplyByKind {
    catalog: FilterCatalog;
    layout: FilterLayout;
    stage: FilterStage;
    update: FilterStage;
    discard: FilterDiscardReply;
    commit: FilterCommitReply;
    remove: FilterRemoveReply;
    setLayout: FilterSetLayoutReply;
    cancel: FilterCancelReply;
}
