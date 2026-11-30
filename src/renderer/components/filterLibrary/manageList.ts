import { ManageEntry } from './props';

const compareNames = (a: string, b: string) =>
    a.localeCompare(b, undefined, { sensitivity: 'base' });

/** The entries of one node by name, or, with a query, the matching entries of every node by node then name. */
export const manageEntries = (
    entries: readonly ManageEntry[],
    nodeName: string,
    query: string
): ManageEntry[] => {
    const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
    return entries
        .filter((entry) => {
            if (terms.length === 0) {
                return entry.nodeName === nodeName;
            }
            const haystack = `${entry.label}\n${entry.id}`.toLowerCase();
            return terms.every((term) => haystack.includes(term));
        })
        .sort((a, b) => compareNames(a.nodeName, b.nodeName) || compareNames(a.label, b.label));
};

/** The ids among `ids` that the open chain uses. */
export const functionsInChain = (ids: readonly string[], used: readonly string[]) =>
    ids.filter((id) => used.includes(id));
