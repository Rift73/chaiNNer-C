import { assertNever } from '../util';
import {
    FilterCancelReply,
    FilterCatalog,
    FilterCatalogEntry,
    FilterCommitReply,
    FilterDiscardReply,
    FilterError,
    FilterErrorCode,
    FilterFunction,
    FilterInstalledPackage,
    FilterJob,
    FilterJobKind,
    FilterLayout,
    FilterMethodPlace,
    FilterPackageStatus,
    FilterPlacementEntry,
    FilterRemoveReply,
    FilterReplyByKind,
    FilterRequirement,
    FilterResult,
    FilterSetLayoutReply,
    FilterStage,
    FilterStagedPackage,
} from './types';

/** What the main process hands back for a request: the HTTP status and the body as text, or why it did not complete. */
export type FilterTransportReply = { status: number; body: string } | { failure: string };

export interface FilterEndpoint {
    method: 'GET' | 'POST';
    path: string;
}

export const filterJobEndpoint = (job: FilterJob): FilterEndpoint => {
    switch (job.kind) {
        case 'catalog':
            return {
                method: 'GET',
                path: `/vapoursynth/filters/catalog?refresh=${job.refresh ? '1' : '0'}`,
            };
        case 'layout':
            return { method: 'GET', path: '/vapoursynth/filters/layout' };
        case 'stage':
            return { method: 'POST', path: '/vapoursynth/filters/stage' };
        case 'update':
            return { method: 'POST', path: '/vapoursynth/filters/update' };
        case 'discard':
            return { method: 'POST', path: '/vapoursynth/filters/discard' };
        case 'commit':
            return { method: 'POST', path: '/vapoursynth/filters/commit' };
        case 'remove':
            return { method: 'POST', path: '/vapoursynth/filters/remove' };
        case 'setLayout':
            return { method: 'POST', path: '/vapoursynth/filters/layout' };
        case 'cancel':
            return { method: 'POST', path: '/vapoursynth/filters/cancel' };
        default:
            return assertNever(job);
    }
};

/** The JSON body of a POST; undefined for a GET. */
export const filterJobBody = (job: FilterJob): unknown => {
    switch (job.kind) {
        case 'catalog':
        case 'layout':
            return undefined;
        case 'cancel':
            return {};
        default:
            return job.body;
    }
};

/** Commit, remove and a layout change restart the worker: the node list changes. */
export const filterJobRestartsWorker = (kind: FilterJobKind): boolean =>
    kind === 'commit' || kind === 'remove' || kind === 'setLayout';

/** The jobs whose progress the backend reports (package-install-status events). */
export const filterJobReportsProgress = (kind: FilterJobKind): boolean =>
    kind === 'stage' || kind === 'update' || kind === 'commit' || kind === 'remove';

/** A stage or update can be cancelled; the others change installed files or are quick. */
export const filterJobCancellable = (kind: FilterJobKind): boolean =>
    kind === 'stage' || kind === 'update';

const BACKEND_CODES: ReadonlySet<string> = new Set<FilterErrorCode>([
    'download_failed',
    'hash_mismatch',
    'extract_failed',
    'load_failed',
    'unsupported',
    'already_provided',
    'name_taken',
    'stale_layout',
    'bad_layout',
    'busy',
    'in_use',
    'bad_record',
    'forbidden',
    'cancelled',
]);

const isErrorCode = (code: string): code is FilterErrorCode => BACKEND_CODES.has(code);

export const badReplyError = (key: string, message: string, httpStatus: number): FilterError => ({
    code: 'bad_reply',
    codeText: 'bad_reply',
    message,
    detail: null,
    key,
    httpStatus,
});

export const transportError = (message: string): FilterError => ({
    code: 'transport',
    codeText: 'transport',
    message,
    detail: null,
    httpStatus: 0,
});

class BadReply extends Error {
    readonly key: string;

    constructor(key: string, message: string) {
        super(message);
        this.key = key;
    }
}

type Json = Record<string, unknown>;

const join = (path: string, key: string | number): string => {
    if (typeof key === 'number') return `${path}[${key}]`;
    return path ? `${path}.${key}` : key;
};

const object = (value: unknown, path: string): Json => {
    if (typeof value !== 'object' || value === null || Array.isArray(value)) {
        throw new BadReply(path, `${path || 'The reply'} is not an object`);
    }
    return value as Json;
};

const field = (o: Json, key: string, path: string): unknown => {
    if (!(key in o)) throw new BadReply(join(path, key), `${join(path, key)} is missing`);
    return o[key];
};

const text = (o: Json, key: string, path: string): string => {
    const value = field(o, key, path);
    if (typeof value !== 'string') {
        throw new BadReply(join(path, key), `${join(path, key)} is not a string`);
    }
    return value;
};

const nullableText = (o: Json, key: string, path: string): string | null => {
    const value = field(o, key, path);
    if (value !== null && typeof value !== 'string') {
        throw new BadReply(join(path, key), `${join(path, key)} is not a string or null`);
    }
    return value;
};

const flag = (o: Json, key: string, path: string): boolean => {
    const value = field(o, key, path);
    if (typeof value !== 'boolean') {
        throw new BadReply(join(path, key), `${join(path, key)} is not true or false`);
    }
    return value;
};

const whole = (o: Json, key: string, path: string): number => {
    const value = field(o, key, path);
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
        throw new BadReply(join(path, key), `${join(path, key)} is not a whole number`);
    }
    return value;
};

const list = <T>(
    o: Json,
    key: string,
    path: string,
    item: (value: unknown, path: string) => T
): T[] => {
    const value = field(o, key, path);
    if (!Array.isArray(value)) {
        throw new BadReply(join(path, key), `${join(path, key)} is not a list`);
    }
    return value.map((v, i) => item(v, join(join(path, key), i)));
};

const textItem = (value: unknown, path: string): string => {
    if (typeof value !== 'string') throw new BadReply(path, `${path} is not a string`);
    return value;
};

const textList = (o: Json, key: string, path: string): string[] => list(o, key, path, textItem);

const STATUSES: readonly FilterPackageStatus[] = [
    'available',
    'installed',
    'update',
    'provided',
    'unsupported',
    'modified',
];

const readCatalogEntry = (value: unknown, path: string): FilterCatalogEntry => {
    const o = object(value, path);
    const status = text(o, 'status', path);
    if (!(STATUSES as readonly string[]).includes(status)) {
        throw new BadReply(join(path, 'status'), `${join(path, 'status')} is not a known status`);
    }
    return {
        identifier: text(o, 'identifier', path),
        name: text(o, 'name', path),
        type: text(o, 'type', path),
        category: nullableText(o, 'category', path),
        description: nullableText(o, 'description', path),
        website: nullableText(o, 'website', path),
        device: textList(o, 'device', path),
        status: status as FilterPackageStatus,
        source: text(o, 'source', path),
        reason: nullableText(o, 'reason', path),
        unchecked: flag(o, 'unchecked', path),
        pypiname: nullableText(o, 'pypiname', path),
        installed_version: nullableText(o, 'installed_version', path),
        latest_version: nullableText(o, 'latest_version', path),
        dependencies: textList(o, 'dependencies', path),
        suggested_node: nullableText(o, 'suggested_node', path),
    };
};

const readCatalog = (root: Json): FilterCatalog => ({
    fetched_at: nullableText(root, 'fetched_at', ''),
    target: text(root, 'target', ''),
    packages: list(root, 'packages', '', readCatalogEntry),
    refused: textList(root, 'refused', ''),
});

const readFunction = (value: unknown, path: string): FilterFunction => {
    const o = object(value, path);
    return {
        id: text(o, 'id', path),
        signature: list(o, 'signature', path, (v, p) => {
            const param = object(v, p);
            return {
                name: text(param, 'name', p),
                annotation: text(param, 'annotation', p),
                default: nullableText(param, 'default', p),
                kind: text(param, 'kind', p),
            };
        }),
        returns: text(o, 'returns', path),
        doc: text(o, 'doc', path),
        suggested_node: text(o, 'suggested_node', path),
        suggested_label: text(o, 'suggested_label', path),
    };
};

const readRequirement = (value: unknown, path: string): FilterRequirement => {
    const o = object(value, path);
    const status = text(o, 'status', path);
    if (status !== 'satisfied' && status !== 'missing') {
        throw new BadReply(join(path, 'status'), `${join(path, 'status')} is not a known status`);
    }
    return {
        requirement: text(o, 'requirement', path),
        name: text(o, 'name', path),
        status,
        identifier: nullableText(o, 'identifier', path),
    };
};

const readStagedPackage = (value: unknown, path: string): FilterStagedPackage => {
    const o = object(value, path);
    return {
        identifier: text(o, 'identifier', path),
        name: text(o, 'name', path),
        version: text(o, 'version', path),
        source: text(o, 'source', path),
        functions: list(o, 'functions', path, readFunction),
        left_out: textList(o, 'left_out', path),
        errors: textList(o, 'errors', path),
        requires: list(o, 'requires', path, readRequirement),
    };
};

const readStage = (root: Json): FilterStage => ({
    stage_id: text(root, 'stage_id', ''),
    packages: list(root, 'packages', '', readStagedPackage),
    skipped: list(root, 'skipped', '', (v, p) => {
        const o = object(v, p);
        return { identifier: text(o, 'identifier', p), reason: nullableText(o, 'reason', p) };
    }),
});

const readMethodPlace = (value: unknown, path: string): FilterMethodPlace => {
    const o = object(value, path);
    const place: FilterMethodPlace = {};
    if ('family' in o) place.family = text(o, 'family', path);
    if ('label' in o) place.label = text(o, 'label', path);
    if ('hide' in o) place.hide = flag(o, 'hide', path);
    return place;
};

const readInstalled = (value: unknown, path: string): FilterInstalledPackage => {
    const o = object(value, path);
    const optionalText = (key: string) => (key in o ? nullableText(o, key, path) : null);
    return {
        name: text(o, 'name', path),
        version: text(o, 'version', path),
        functions: textList(o, 'functions', path),
        files: list(o, 'files', path, (v, p) => {
            const file = object(v, p);
            return { path: text(file, 'path', p), sha256: text(file, 'sha256', p) };
        }),
        type: optionalText('type'),
        source: optionalText('source'),
        category: optionalText('category'),
        description: optionalText('description'),
        website: optionalText('website'),
        namespace: optionalText('namespace'),
        requested: 'requested' in o ? flag(o, 'requested', path) : false,
        dependencies: 'dependencies' in o ? textList(o, 'dependencies', path) : [],
        required_by: 'required_by' in o ? textList(o, 'required_by', path) : [],
    };
};

const readPlacement = (value: unknown, path: string): FilterPlacementEntry => {
    const o = object(value, path);
    const source = text(o, 'source', path);
    if (source !== 'layout' && source !== 'builtin') {
        throw new BadReply(join(path, 'source'), `${join(path, 'source')} is not a known source`);
    }
    return {
        id: text(o, 'id', path),
        node_key: nullableText(o, 'node_key', path),
        node_name: text(o, 'node_name', path),
        label: text(o, 'label', path),
        hidden: flag(o, 'hidden', path),
        source,
        package: nullableText(o, 'package', path),
    };
};

const readRecord = <T>(
    o: Json,
    key: string,
    path: string,
    item: (value: unknown, path: string) => T
): Record<string, T> => {
    const table = object(field(o, key, path), join(path, key));
    return Object.fromEntries(
        Object.entries(table).map(([k, v]) => [k, item(v, join(join(path, key), k))])
    );
};

const readLayout = (root: Json): FilterLayout => ({
    revision: whole(root, 'revision', ''),
    nodes: list(root, 'nodes', '', (v, p) => {
        const o = object(v, p);
        return { key: text(o, 'key', p), name: text(o, 'name', p), builtin: flag(o, 'builtin', p) };
    }),
    reserved: textList(root, 'reserved', ''),
    methods: readRecord(root, 'methods', '', readMethodPlace),
    unplaced: textList(root, 'unplaced', ''),
    installed: readRecord(root, 'installed', '', readInstalled),
    placements: list(root, 'placements', '', readPlacement),
    problems: list(root, 'problems', '', (v, p) => {
        const o = object(v, p);
        return {
            code: text(o, 'code', p),
            message: text(o, 'message', p),
            package: nullableText(o, 'package', p),
        };
    }),
});

const readOk = (root: Json): void => {
    if (text(root, 'status', '') !== 'ok') throw new BadReply('status', 'status is not "ok"');
};

const READERS: { [K in FilterJobKind]: (root: Json) => FilterReplyByKind[K] } = {
    catalog: readCatalog,
    layout: readLayout,
    stage: readStage,
    update: readStage,
    discard: (root): FilterDiscardReply => {
        readOk(root);
        return { status: 'ok' };
    },
    commit: (root): FilterCommitReply => {
        readOk(root);
        return {
            status: 'ok',
            revision: whole(root, 'revision', ''),
            installed: textList(root, 'installed', ''),
            warnings: textList(root, 'warnings', ''),
        };
    },
    remove: (root): FilterRemoveReply => {
        readOk(root);
        return {
            status: 'ok',
            removed: textList(root, 'removed', ''),
            revision: whole(root, 'revision', ''),
            warnings: textList(root, 'warnings', ''),
        };
    },
    setLayout: (root): FilterSetLayoutReply => {
        readOk(root);
        return {
            status: 'ok',
            revision: whole(root, 'revision', ''),
            warnings: textList(root, 'warnings', ''),
        };
    },
    cancel: (root): FilterCancelReply => {
        readOk(root);
        const cancelled = nullableText(root, 'cancelled', '');
        if (cancelled !== null && cancelled !== 'stage' && cancelled !== 'update') {
            throw new BadReply('cancelled', 'cancelled is not stage, update or null');
        }
        return { status: 'ok', cancelled };
    },
};

const readError = (root: Json, httpStatus: number): FilterError => {
    const codeText = text(root, 'code', '');
    const message = text(root, 'message', '');
    const detail = field(root, 'detail', '');
    return {
        code: isErrorCode(codeText) ? codeText : 'unknown',
        codeText,
        message,
        detail:
            typeof detail === 'object' && detail !== null && !Array.isArray(detail)
                ? (detail as Record<string, unknown>)
                : null,
        httpStatus,
    };
};

/**
 * The reply of a completed request: the value by kind, or the error (an error reply, a cancelled
 * stage or update, or a reply that is not JSON or lacks a field).
 */
export const parseFilterReply = <K extends FilterJobKind>(
    kind: K,
    httpStatus: number,
    body: string
): FilterResult<FilterReplyByKind[K]> => {
    let parsed: unknown;
    try {
        parsed = JSON.parse(body);
    } catch (error) {
        return {
            ok: false,
            error: badReplyError(
                '',
                `The reply is not JSON (HTTP ${httpStatus}): ${String(error)}`,
                httpStatus
            ),
        };
    }
    try {
        const root = object(parsed, '');
        const { status } = root;
        const errorReply = status === 'error' || status === 'cancelled';
        if (errorReply) return { ok: false, error: readError(root, httpStatus) };
        if (httpStatus !== 200) {
            throw new BadReply('status', `The reply of HTTP ${httpStatus} is not an error.`);
        }
        return { ok: true, value: READERS[kind](root) };
    } catch (error) {
        if (error instanceof BadReply) {
            return { ok: false, error: badReplyError(error.key, error.message, httpStatus) };
        }
        throw error;
    }
};

/** The main process's answer as a result: a failed transport becomes the transport error. */
export const filterReplyResult = <K extends FilterJobKind>(
    kind: K,
    reply: FilterTransportReply
): FilterResult<FilterReplyByKind[K]> => {
    if ('failure' in reply) {
        return { ok: false, error: transportError(reply.failure) };
    }
    return parseFilterReply(kind, reply.status, reply.body);
};

// ---- request builders ----

export const makeStageJob = (identifiers: string[], files: string[]): FilterJob => ({
    kind: 'stage',
    body: { identifiers, files },
});

export const makeUpdateJob = (identifiers: string[]): FilterJob => ({
    kind: 'update',
    body: { identifiers },
});

export const makeDiscardJob = (stageId: string): FilterJob => ({
    kind: 'discard',
    body: { stage_id: stageId },
});

export const makeRemoveJob = (
    identifiers: string[],
    baseRevision: number,
    removeUnusedDependencies: boolean
): FilterJob => ({
    kind: 'remove',
    body: {
        identifiers,
        base_revision: baseRevision,
        remove_unused_dependencies: removeUnusedDependencies,
    },
});
