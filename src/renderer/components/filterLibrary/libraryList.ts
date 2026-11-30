import { LibraryPackage } from './props';

export type Shelf =
    | { kind: 'all' | 'installed' | 'favourites' | 'recent' }
    | { kind: 'category'; category: string };

export interface ShelfRow {
    shelf: Shelf;
    count: number;
}

/** 0: updates, 1: installed or included, 2: to install, 3: cannot run. */
const sectionOf = (pkg: LibraryPackage): number => {
    switch (pkg.state) {
        case 'update':
            return 0;
        case 'installed':
        case 'modified':
        case 'provided':
            return 1;
        case 'unsupported':
            return 3;
        default:
            return 2;
    }
};

const compareNames = (a: string, b: string) =>
    a.localeCompare(b, undefined, { sensitivity: 'base' });

/** Every word of `query` occurs in the name, the category or the description. */
export const searchPackages = (packages: readonly LibraryPackage[], query: string) => {
    const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
    return packages.filter((pkg) => {
        const haystack = `${pkg.name}\n${pkg.category}\n${pkg.description}`.toLowerCase();
        return terms.every((term) => haystack.includes(term));
    });
};

const onShelf = (
    pkg: LibraryPackage,
    shelf: Shelf,
    favourites: readonly string[],
    recent: readonly string[]
) => {
    switch (shelf.kind) {
        case 'all':
            return true;
        case 'installed':
            return sectionOf(pkg) <= 1;
        case 'favourites':
            return favourites.includes(pkg.identifier);
        case 'recent':
            return recent.includes(pkg.identifier);
        default:
            return pkg.category === shelf.category;
    }
};

/** The shelves of the left column: All, Installed, Favourites, Recent, then the categories by name. */
export const shelfRows = (
    packages: readonly LibraryPackage[],
    favourites: readonly string[],
    recent: readonly string[]
): ShelfRow[] => {
    const countOf = (shelf: Shelf) =>
        packages.filter((pkg) => onShelf(pkg, shelf, favourites, recent)).length;
    const fixed: Shelf[] = [
        { kind: 'all' },
        { kind: 'installed' },
        { kind: 'favourites' },
        { kind: 'recent' },
    ];
    const categories = [...new Set(packages.map((pkg) => pkg.category))].sort(compareNames);
    const categoryShelves: Shelf[] = categories.map((category) => ({
        kind: 'category',
        category,
    }));
    return [...fixed, ...categoryShelves].map((shelf) => ({ shelf, count: countOf(shelf) }));
};

/**
 * The cards of a shelf that match the search. Recent keeps its order (most recent first); every other shelf
 * lists updates, installed, to install, then the ones that cannot run, each by name.
 */
export const libraryCards = (
    packages: readonly LibraryPackage[],
    query: string,
    shelf: Shelf,
    favourites: readonly string[],
    recent: readonly string[]
): LibraryPackage[] => {
    const hits = searchPackages(packages, query).filter((pkg) =>
        onShelf(pkg, shelf, favourites, recent)
    );
    if (shelf.kind === 'recent') {
        return recent.flatMap((id) => hits.filter((pkg) => pkg.identifier === id));
    }
    return hits.sort((a, b) => sectionOf(a) - sectionOf(b) || compareNames(a.name, b.name));
};

/** The selection after the list changed: it stays when still listed, else the first card (empty for none). */
export const selectionAfter = (cards: readonly LibraryPackage[], selected: string) => {
    if (cards.some((pkg) => pkg.identifier === selected)) {
        return selected;
    }
    return cards[0]?.identifier ?? '';
};

export const shelvesEqual = (a: Shelf, b: Shelf) =>
    a.kind === b.kind &&
    (a.kind !== 'category' || (b.kind === 'category' && a.category === b.category));
