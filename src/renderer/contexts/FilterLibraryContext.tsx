import { useDisclosure } from '@chakra-ui/react';
import { memo, useCallback, useState } from 'react';
import { createContext } from 'use-context-selector';
import { FilterCatalog } from '../../common/filters/types';
import { noop } from '../../common/util';
import { FilterLibraryModal } from '../components/FilterLibraryModal';
import { useIpcRendererListener } from '../hooks/useIpcRendererListener';
import { useMemoObject } from '../hooks/useMemo';

export interface FilterLibraryContextValue {
    /** Opens the Filter Library; `identifier`: a catalog entry to select. */
    openFilterLibrary: (identifier?: string) => void;
    /** The catalog the window loaded last; null until it has loaded once (the node search's rows). */
    catalog: FilterCatalog | null;
}

export const FilterLibraryContext = createContext<Readonly<FilterLibraryContextValue>>({
    openFilterLibrary: noop,
    catalog: null,
});

export const FilterLibraryProvider = memo(({ children }: React.PropsWithChildren<unknown>) => {
    const { isOpen, onOpen, onClose } = useDisclosure();
    const [initialSelection, setInitialSelection] = useState('');
    const [catalog, setCatalog] = useState<FilterCatalog | null>(null);

    const openFilterLibrary = useCallback(
        (identifier?: string) => {
            setInitialSelection(identifier ?? '');
            onOpen();
        },
        [onOpen]
    );

    // the File menu's entry
    useIpcRendererListener(
        'open-filter-library',
        useCallback(() => openFilterLibrary(), [openFilterLibrary])
    );

    const value = useMemoObject<FilterLibraryContextValue>({ openFilterLibrary, catalog });

    return (
        <FilterLibraryContext.Provider value={value}>
            {children}
            <FilterLibraryModal
                initialSelection={initialSelection}
                isOpen={isOpen}
                onCatalog={setCatalog}
                onClose={onClose}
            />
        </FilterLibraryContext.Provider>
    );
});
