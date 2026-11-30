import { IconButton, Tooltip } from '@chakra-ui/react';
import { memo } from 'react';
import { useTranslation } from 'react-i18next';
import { MdFilterList } from 'react-icons/md';
import { useContext } from 'use-context-selector';
import { FilterLibraryContext } from '../contexts/FilterLibraryContext';

export const FilterLibraryButton = memo(() => {
    const { t } = useTranslation();
    const { openFilterLibrary } = useContext(FilterLibraryContext);
    return (
        <Tooltip
            closeOnClick
            closeOnMouseDown
            borderRadius={8}
            label={t('filterLibrary.title', 'Filter Library')}
            px={2}
            py={1}
        >
            <IconButton
                aria-label={t('filterLibrary.title', 'Filter Library')}
                icon={<MdFilterList />}
                size="md"
                variant="outline"
                onClick={() => openFilterLibrary()}
            >
                {t('filterLibrary.title', 'Filter Library')}
            </IconButton>
        </Tooltip>
    );
});
