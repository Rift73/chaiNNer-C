import { PlacementNode, PlacementRow } from './props';

export type NameProblem = 'needsName' | 'reserved' | 'taken';

/** Lower case, every run of characters other than a-z and 0-9 one "_", trimmed. */
export const nodeSlug = (name: string) =>
    name
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')
        .replace(/^_+|_+$/g, '');

/** Whether `name` can be the name of a new node beside `nodes`; `exceptName` is a node being renamed. */
export const checkNodeName = (
    name: string,
    nodes: readonly PlacementNode[],
    reservedNames: readonly string[],
    exceptName?: string
): NameProblem | undefined => {
    const slug = nodeSlug(name);
    if (slug === '') {
        return 'needsName';
    }
    if (reservedNames.some((reserved) => nodeSlug(reserved) === slug)) {
        return 'reserved';
    }
    const clash = nodes.find((node) => node.name !== exceptName && nodeSlug(node.name) === slug);
    if (clash) {
        return clash.builtin ? 'reserved' : 'taken';
    }
    return undefined;
};

/**
 * The problem of each row (undefined for none). A new node's name is checked as above; two rows may name the
 * same new node only with the same spelling.
 */
export const validatePlacement = (
    rows: readonly PlacementRow[],
    nodes: readonly PlacementNode[],
    reservedNames: readonly string[]
): (NameProblem | undefined)[] => {
    const newNames = new Map<string, string>();
    return rows.map((row) => {
        if (row.alreadyPlaced || !row.newNode) {
            return undefined;
        }
        const problem = checkNodeName(row.node, nodes, reservedNames);
        if (problem) {
            return problem;
        }
        const slug = nodeSlug(row.node);
        const first = newNames.get(slug);
        if (first === undefined) {
            newNames.set(slug, row.node);
            return undefined;
        }
        return first === row.node ? undefined : 'taken';
    });
};
