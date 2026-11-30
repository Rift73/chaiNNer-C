import {
    Badge,
    Box,
    Button,
    Checkbox,
    Divider,
    Flex,
    HStack,
    Input,
    Text,
    VStack,
} from '@chakra-ui/react';
import { KeyboardEvent, memo, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
    Shelf,
    ShelfRow,
    libraryCards,
    selectionAfter,
    shelfRows,
    shelvesEqual,
} from './libraryList';
import { FilterLibraryViewProps, LibraryPackage } from './props';
import { reasonText, stateText } from './texts';

const badgeColor = (state: LibraryPackage['state']) => {
    switch (state) {
        case 'update':
            return 'blue';
        case 'available':
        case 'unsupported':
            return 'gray';
        default:
            return 'green';
    }
};

const cardId = (identifier: string) => `filter-library-card-${identifier}`;

const ShelfList = memo(
    ({
        rows,
        shelf,
        onChange,
    }: {
        rows: readonly ShelfRow[];
        shelf: Shelf;
        onChange: (shelf: Shelf) => void;
    }) => {
        const { t } = useTranslation();
        const nameOf = (s: Shelf) => {
            switch (s.kind) {
                case 'all':
                    return t('filterLibrary.shelves.all', 'All');
                case 'installed':
                    return t('filterLibrary.shelves.installed', 'Installed');
                case 'favourites':
                    return t('filterLibrary.shelves.favourites', 'Favourites');
                case 'recent':
                    return t('filterLibrary.shelves.recent', 'Recent');
                default:
                    return s.category || t('filterLibrary.shelves.uncategorised', 'Other');
            }
        };
        return (
            <VStack
                align="stretch"
                as="nav"
                flexShrink={0}
                overflowY="auto"
                spacing={0}
                w="190px"
            >
                {rows.map((row, index) => (
                    <Box
                        key={
                            row.shelf.kind === 'category'
                                ? `c:${row.shelf.category}`
                                : row.shelf.kind
                        }
                    >
                        {index === 4 && <Divider my={1} />}
                        <Button
                            aria-current={shelvesEqual(row.shelf, shelf) ? 'true' : undefined}
                            display="flex"
                            fontWeight="normal"
                            isActive={shelvesEqual(row.shelf, shelf)}
                            justifyContent="space-between"
                            size="sm"
                            variant="ghost"
                            w="full"
                            onClick={() => onChange(row.shelf)}
                        >
                            <Text noOfLines={1}>{nameOf(row.shelf)}</Text>
                            <Text
                                flexShrink={0}
                                fontSize="xs"
                                opacity={0.7}
                            >
                                {row.count}
                            </Text>
                        </Button>
                    </Box>
                ))}
            </VStack>
        );
    }
);

const Card = memo(
    ({
        pkg,
        selected,
        favourite,
        onSelect,
        onAct,
    }: {
        pkg: LibraryPackage;
        selected: boolean;
        favourite: boolean;
        onSelect: () => void;
        onAct: () => void;
    }) => {
        const { t } = useTranslation();
        const description =
            pkg.state === 'update'
                ? t(
                      'filterLibrary.card.versions',
                      '{{installed}} installed, {{latest}} available',
                      {
                          installed: pkg.installedVersion,
                          latest: pkg.latestVersion,
                      }
                  )
                : pkg.description;
        return (
            <Box
                aria-selected={selected}
                bg={selected ? 'whiteAlpha.200' : undefined}
                borderRadius="md"
                borderWidth={1}
                cursor="pointer"
                id={cardId(pkg.identifier)}
                opacity={pkg.state === 'unsupported' ? 0.55 : 1}
                px={3}
                py={2}
                role="option"
                sx={{ borderColor: selected ? 'blue.400' : 'transparent' }}
                onClick={onSelect}
                onDoubleClick={onAct}
            >
                <HStack justify="space-between">
                    <Text
                        fontWeight="bold"
                        noOfLines={1}
                    >
                        {favourite ? '★ ' : ''}
                        {pkg.name}
                    </Text>
                    <Badge
                        colorScheme={badgeColor(pkg.state)}
                        flexShrink={0}
                    >
                        {stateText(t, pkg.state)}
                    </Badge>
                </HStack>
                <Text
                    fontSize="sm"
                    noOfLines={2}
                    opacity={0.8}
                >
                    {pkg.state === 'unsupported' ? reasonText(t, pkg.reason) : description}
                </Text>
            </Box>
        );
    }
);

interface DetailsProps {
    pkg: LibraryPackage;
    favourite: boolean;
    disabled: boolean;
    onInstall: () => void;
    onUpdate: () => void;
    onRemove: (removeUnusedDependencies: boolean) => void;
    onToggleFavourite: () => void;
    onOpenWebsite: () => void;
}

const Field = memo(({ label, children }: { label: string; children: string }) => (
    <Box>
        <Text
            fontSize="xs"
            fontWeight="bold"
            opacity={0.7}
            textTransform="uppercase"
        >
            {label}
        </Text>
        <Text overflowWrap="anywhere">{children}</Text>
    </Box>
));

const Details = memo(
    ({
        pkg,
        favourite,
        disabled,
        onInstall,
        onUpdate,
        onRemove,
        onToggleFavourite,
        onOpenWebsite,
    }: DetailsProps) => {
        const { t } = useTranslation();
        const [confirming, setConfirming] = useState(false);
        const [alsoDependencies, setAlsoDependencies] = useState(true);

        const version =
            pkg.state === 'update'
                ? `${pkg.installedVersion} → ${pkg.latestVersion}`
                : pkg.installedVersion || pkg.latestVersion;

        let goesTo: string;
        if (pkg.nodes.length > 0) {
            goesTo = pkg.nodes.join(', ');
        } else if (pkg.suggestedNode) {
            goesTo = t(
                'filterLibrary.details.goesToSuggested',
                '{{node}} (suggested; you choose after the download)',
                { node: pkg.suggestedNode }
            );
        } else {
            goesTo = t(
                'filterLibrary.details.goesToLater',
                'You choose the node after the download.'
            );
        }

        const blocked = pkg.requiredBy.length > 0;

        return (
            <VStack
                align="stretch"
                flex={1}
                minH={0}
                spacing={3}
            >
                <Box
                    flex={1}
                    minH={0}
                    overflowY="auto"
                >
                    <VStack
                        align="stretch"
                        spacing={3}
                    >
                        <Text
                            fontSize="lg"
                            fontWeight="bold"
                            overflowWrap="anywhere"
                        >
                            {pkg.name}
                        </Text>
                        {pkg.description && <Text overflowWrap="anywhere">{pkg.description}</Text>}
                        <Field label={t('filterLibrary.details.version', 'Version')}>
                            {version}
                        </Field>
                        <Field label={t('filterLibrary.details.category', 'Category')}>
                            {pkg.category || t('filterLibrary.shelves.uncategorised', 'Other')}
                        </Field>
                        <Field label={t('filterLibrary.details.needs', 'Needs')}>
                            {pkg.dependencies.length > 0
                                ? pkg.dependencies.join(', ')
                                : t('filterLibrary.details.needsNothing', 'Nothing else')}
                        </Field>
                        <Field label={t('filterLibrary.details.goesTo', 'Goes to')}>{goesTo}</Field>
                        {pkg.state === 'unsupported' && (
                            <Field label={t('filterLibrary.card.cannotRun', 'Cannot run')}>
                                {reasonText(t, pkg.reason)}
                            </Field>
                        )}
                        {blocked && (
                            <Box>
                                <Text fontWeight="bold">
                                    {t('filterLibrary.remove.neededBy', 'Cannot be removed')}
                                </Text>
                                <Text>
                                    {t(
                                        'filterLibrary.remove.neededByText',
                                        '{{packages}} need it. Remove those first.',
                                        { packages: pkg.requiredBy.join(', ') }
                                    )}
                                </Text>
                            </Box>
                        )}
                    </VStack>
                </Box>
                {confirming && (
                    <VStack
                        align="stretch"
                        borderRadius="md"
                        borderWidth={1}
                        p={3}
                        spacing={2}
                    >
                        <Text>
                            {t(
                                'filterLibrary.remove.question',
                                "Remove {{packages}}? Its nodes' functions go, and a chain that uses them shows them as missing.",
                                {
                                    packages:
                                        alsoDependencies && pkg.unusedDependencies.length > 0
                                            ? [pkg.name, ...pkg.unusedDependencies].join(', ')
                                            : pkg.name,
                                }
                            )}
                        </Text>
                        {pkg.unusedDependencies.length > 0 && (
                            <Checkbox
                                isChecked={alsoDependencies}
                                onChange={(e) => setAlsoDependencies(e.target.checked)}
                            >
                                {t(
                                    'filterLibrary.remove.unusedDependencies',
                                    'Also remove what only it needed: {{packages}}',
                                    { packages: pkg.unusedDependencies.join(', ') }
                                )}
                            </Checkbox>
                        )}
                        <HStack>
                            <Button
                                colorScheme="red"
                                isDisabled={disabled}
                                size="sm"
                                onClick={() => {
                                    setConfirming(false);
                                    onRemove(alsoDependencies && pkg.unusedDependencies.length > 0);
                                }}
                            >
                                {t('filterLibrary.remove.confirm', 'Remove')}
                            </Button>
                            <Button
                                size="sm"
                                onClick={() => setConfirming(false)}
                            >
                                {t('common.cancel', 'Cancel')}
                            </Button>
                        </HStack>
                    </VStack>
                )}
                <HStack
                    flexWrap="wrap"
                    justify="space-between"
                >
                    <Checkbox
                        isChecked={favourite}
                        onChange={onToggleFavourite}
                    >
                        {t('filterLibrary.details.favourite', 'Favourite')}
                    </Checkbox>
                    {!confirming && (
                        <Button
                            isDisabled={!pkg.website}
                            size="sm"
                            variant="ghost"
                            onClick={onOpenWebsite}
                        >
                            {t('filterLibrary.details.website', 'Open website')}
                        </Button>
                    )}
                </HStack>
                <HStack>
                    {!confirming && (
                        <Button
                            colorScheme="blue"
                            isDisabled={
                                disabled || (pkg.state !== 'available' && pkg.state !== 'update')
                            }
                            onClick={pkg.state === 'update' ? onUpdate : onInstall}
                        >
                            {stateText(t, pkg.state)}
                        </Button>
                    )}
                    {pkg.removable && !confirming && (
                        <Button
                            isDisabled={disabled || blocked}
                            onClick={() => setConfirming(true)}
                        >
                            {t('filterLibrary.remove.button', 'Remove')}
                        </Button>
                    )}
                </HStack>
            </VStack>
        );
    }
);

export const LibraryView = memo(
    ({
        props: {
            packages,
            catalogFailed,
            favourites,
            recent,
            selected,
            onSelect,
            onInstall,
            onUpdate,
            onRemove,
            onToggleFavourite,
            onOpenWebsite,
            disabled,
        },
    }: {
        props: FilterLibraryViewProps;
    }) => {
        const { t } = useTranslation();
        const [query, setQuery] = useState('');
        const [shelf, setShelf] = useState<Shelf>({ kind: 'all' });

        const rows = useMemo(
            () => shelfRows(packages ?? [], favourites, recent),
            [packages, favourites, recent]
        );
        const cards = useMemo(
            () => libraryCards(packages ?? [], query, shelf, favourites, recent),
            [packages, query, shelf, favourites, recent]
        );

        // The selection stays while listed; else it moves to the first card
        const wanted = selectionAfter(cards, selected);
        useEffect(() => {
            if (wanted !== selected) {
                onSelect(wanted);
            }
        }, [wanted, selected, onSelect]);

        const selectedPackage = cards.find((pkg) => pkg.identifier === selected);

        const listRef = useRef<HTMLDivElement>(null);
        useEffect(() => {
            const element = listRef.current?.querySelector(`[id="${cardId(selected)}"]`);
            element?.scrollIntoView({ block: 'nearest' });
        }, [selected]);

        const act = (pkg: LibraryPackage) => {
            if (disabled) {
                return;
            }
            if (pkg.state === 'available') {
                onInstall(pkg.identifier);
            } else if (pkg.state === 'update') {
                onUpdate(pkg.identifier);
            }
        };

        const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
            const index = cards.findIndex((pkg) => pkg.identifier === selected);
            if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
                event.preventDefault();
                const next = index + (event.key === 'ArrowDown' ? 1 : -1);
                if (next >= 0 && next < cards.length) {
                    onSelect(cards[next].identifier);
                }
            } else if (event.key === 'Enter' && selectedPackage) {
                event.preventDefault();
                act(selectedPackage);
            }
        };

        let message: string | undefined;
        if (packages === null) {
            message = catalogFailed
                ? t('filterLibrary.details.noCatalog', 'The catalog could not be loaded.')
                : t('filterLibrary.details.loading', 'The catalog is loading.');
        } else if (cards.length === 0) {
            message = t('filterLibrary.details.none', 'No filter matches.');
        }

        return (
            <VStack
                align="stretch"
                flex={1}
                minH={0}
                spacing={3}
            >
                <Input
                    autoFocus
                    aria-label={t(
                        'filterLibrary.search',
                        'Search by name, category or what it does'
                    )}
                    placeholder={t(
                        'filterLibrary.search',
                        'Search by name, category or what it does'
                    )}
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                />
                <Flex
                    flex={1}
                    gap={3}
                    minH={0}
                >
                    <ShelfList
                        rows={rows}
                        shelf={shelf}
                        onChange={setShelf}
                    />
                    <Box
                        aria-activedescendant={selected ? cardId(selected) : undefined}
                        flex={1}
                        minW={0}
                        overflowY="auto"
                        ref={listRef}
                        role="listbox"
                        tabIndex={0}
                        onKeyDown={onKeyDown}
                    >
                        {message ? (
                            <Text p={3}>{message}</Text>
                        ) : (
                            cards.map((pkg) => (
                                <Card
                                    favourite={favourites.includes(pkg.identifier)}
                                    key={pkg.identifier}
                                    pkg={pkg}
                                    selected={pkg.identifier === selected}
                                    onAct={() => act(pkg)}
                                    onSelect={() => onSelect(pkg.identifier)}
                                />
                            ))
                        )}
                    </Box>
                    <Flex
                        flex={1}
                        minH={0}
                        minW={0}
                    >
                        {selectedPackage && (
                            <Details
                                disabled={disabled}
                                favourite={favourites.includes(selectedPackage.identifier)}
                                key={selectedPackage.identifier}
                                pkg={selectedPackage}
                                onInstall={() => onInstall(selectedPackage.identifier)}
                                onOpenWebsite={() => onOpenWebsite(selectedPackage.website)}
                                onRemove={(also) => onRemove(selectedPackage.identifier, also)}
                                onToggleFavourite={() =>
                                    onToggleFavourite(selectedPackage.identifier)
                                }
                                onUpdate={() => onUpdate(selectedPackage.identifier)}
                            />
                        )}
                    </Flex>
                </Flex>
            </VStack>
        );
    }
);
