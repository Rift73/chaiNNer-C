import {
    Box,
    Button,
    Checkbox,
    Flex,
    HStack,
    Input,
    Menu,
    MenuButton,
    MenuItem,
    MenuList,
    Text,
    VStack,
} from '@chakra-ui/react';
import { FormEvent, KeyboardEvent, memo, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { functionsInChain, manageEntries } from './manageList';
import { checkNodeName } from './nodeName';
import { ManageEntry, ManageViewProps } from './props';
import { nameProblemText } from './texts';

type Panel =
    | { kind: 'renameEntry'; id: string; text: string }
    | { kind: 'moveToNew'; id: string; text: string }
    | { kind: 'createNode'; text: string }
    | { kind: 'renameNode'; key: string; text: string }
    | { kind: 'move'; id: string; node: string; name: string }
    | { kind: 'hide'; id: string; name: string }
    | { kind: 'removeFilter'; entry: ManageEntry; alsoDependencies: boolean }
    | { kind: 'deleteNode'; key: string; name: string; entries: ManageEntry[] };

const EntryRow = memo(
    ({
        entry,
        showNode,
        disabled,
        targets,
        onMove,
        onMoveToNew,
        onRename,
        onHide,
        onRemove,
    }: {
        entry: ManageEntry;
        showNode: boolean;
        disabled: boolean;
        targets: readonly string[];
        onMove: (entry: ManageEntry, node: string) => void;
        onMoveToNew: (entry: ManageEntry) => void;
        onRename: (entry: ManageEntry) => void;
        onHide: (entry: ManageEntry) => void;
        onRemove: (entry: ManageEntry) => void;
    }) => {
        const { t } = useTranslation();
        return (
            <Flex
                align="center"
                borderBottomWidth={1}
                gap={2}
                opacity={entry.hidden ? 0.55 : 1}
                py={2}
            >
                <Box
                    flex={1}
                    minW={0}
                >
                    <Text overflowWrap="anywhere">
                        {entry.label}
                        {entry.hidden && ` (${t('filterLibrary.manage.hidden', 'hidden')})`}
                        {showNode && ` · ${entry.nodeName}`}
                    </Text>
                    <Text
                        fontFamily="monospace"
                        fontSize="xs"
                        opacity={0.8}
                        overflowWrap="anywhere"
                    >
                        {entry.id}
                        {entry.package &&
                            ` — ${t('filterLibrary.manage.fromPackage', 'from {{package}}', {
                                package: entry.package.name,
                            })}`}
                    </Text>
                </Box>
                <HStack
                    flexShrink={0}
                    spacing={1}
                >
                    <Menu isLazy>
                        <MenuButton
                            as={Button}
                            isDisabled={disabled}
                            size="sm"
                        >
                            {t('filterLibrary.manage.moveTo', 'Move to...')}
                        </MenuButton>
                        <MenuList
                            maxH="320px"
                            overflowY="auto"
                        >
                            {targets
                                .filter((name) => name !== entry.nodeName)
                                .map((name) => (
                                    <MenuItem
                                        key={name}
                                        onClick={() => onMove(entry, name)}
                                    >
                                        {name}
                                    </MenuItem>
                                ))}
                            <MenuItem onClick={() => onMoveToNew(entry)}>
                                {t('filterLibrary.place.newNode', 'New node...')}
                            </MenuItem>
                        </MenuList>
                    </Menu>
                    <Button
                        isDisabled={disabled}
                        size="sm"
                        onClick={() => onRename(entry)}
                    >
                        {t('filterLibrary.manage.renameEntry', 'Rename entry')}
                    </Button>
                    <Button
                        isDisabled={disabled}
                        size="sm"
                        onClick={() => onHide(entry)}
                    >
                        {entry.hidden
                            ? t('filterLibrary.manage.show', 'Show')
                            : t('filterLibrary.manage.hide', 'Hide')}
                    </Button>
                    {entry.package && (
                        <Button
                            isDisabled={disabled}
                            size="sm"
                            onClick={() => onRemove(entry)}
                        >
                            {t('filterLibrary.manage.removeFilter', 'Remove filter')}
                        </Button>
                    )}
                </HStack>
            </Flex>
        );
    }
);

const NamePanel = memo(
    ({
        label,
        text,
        problem,
        submitText,
        disabled,
        onChange,
        onSubmit,
        onCancel,
    }: {
        label: string;
        text: string;
        problem?: string;
        submitText: string;
        disabled: boolean;
        onChange: (text: string) => void;
        onSubmit: () => void;
        onCancel: () => void;
    }) => {
        const { t } = useTranslation();
        const submit = (event: FormEvent) => {
            event.preventDefault();
            if (!disabled && !problem) {
                onSubmit();
            }
        };
        const cancelOnEscape = (event: KeyboardEvent) => {
            if (event.key === 'Escape') {
                event.stopPropagation();
                onCancel();
            }
        };
        return (
            <VStack
                align="stretch"
                as="form"
                borderRadius="md"
                borderWidth={1}
                p={3}
                spacing={2}
                onKeyDown={cancelOnEscape}
                onSubmit={submit}
            >
                <Text>{label}</Text>
                <Input
                    autoFocus
                    aria-invalid={problem ? true : undefined}
                    value={text}
                    onChange={(e) => onChange(e.target.value)}
                />
                {problem && (
                    <Text
                        color="red.300"
                        fontSize="sm"
                    >
                        {problem}
                    </Text>
                )}
                <HStack>
                    <Button
                        colorScheme="blue"
                        isDisabled={disabled || Boolean(problem)}
                        size="sm"
                        type="submit"
                    >
                        {submitText}
                    </Button>
                    <Button
                        size="sm"
                        onClick={onCancel}
                    >
                        {t('common.cancel', 'Cancel')}
                    </Button>
                </HStack>
            </VStack>
        );
    }
);

export const ManageView = memo(
    ({
        props: {
            nodes,
            selectedNode,
            onSelectNode,
            entries,
            chainFunctionIds,
            reservedNames,
            layoutNodes,
            onMoveEntry,
            onRenameEntry,
            onHideEntry,
            onRemoveFilter,
            onCreateNode,
            onRenameNode,
            onDeleteNode,
            disabled,
        },
    }: {
        props: ManageViewProps;
    }) => {
        const { t } = useTranslation();
        const [query, setQuery] = useState('');
        const [panel, setPanel] = useState<Panel | undefined>(undefined);

        const listed = useMemo(
            () => manageEntries(entries, selectedNode, query),
            [entries, selectedNode, query]
        );
        const targets = useMemo(() => (nodes ?? []).map((node) => node.name), [nodes]);

        // The selected node goes away (deleted, renamed) or none is chosen yet: the first one is selected
        const firstNode = nodes?.[0]?.name;
        const selectedListed = nodes?.some((node) => node.name === selectedNode) ?? true;
        useEffect(() => {
            if (!selectedListed && firstNode !== undefined) {
                onSelectNode(firstNode);
            }
        }, [selectedListed, firstNode, onSelectNode]);
        const current = nodes?.find((node) => node.name === selectedNode);
        const searching = query.trim() !== '';

        const closePanel = () => setPanel(undefined);

        const chainNote = (ids: readonly string[]) => {
            const used = functionsInChain(ids, chainFunctionIds);
            return used.length > 0
                ? t(
                      'filterLibrary.manage.chainUses',
                      'The open chain uses {{functions}}: check those nodes after saving.',
                      { functions: used.join(', ') }
                  )
                : undefined;
        };

        const move = (entry: ManageEntry, node: string) => {
            if (functionsInChain([entry.id], chainFunctionIds).length > 0) {
                setPanel({ kind: 'move', id: entry.id, node, name: entry.label });
            } else {
                onMoveEntry(entry.id, node, false);
            }
        };
        const hide = (entry: ManageEntry) => {
            if (!entry.hidden && functionsInChain([entry.id], chainFunctionIds).length > 0) {
                setPanel({ kind: 'hide', id: entry.id, name: entry.label });
            } else {
                onHideEntry(entry.id, !entry.hidden);
            }
        };
        const removeFilter = (entry: ManageEntry) => {
            setPanel({ kind: 'removeFilter', entry, alsoDependencies: true });
        };

        const nameProblem = (text: string, exceptName?: string) => {
            const problem = checkNodeName(text, layoutNodes, reservedNames, exceptName);
            return problem ? nameProblemText(t, problem) : undefined;
        };

        let panelView;
        if (panel?.kind === 'renameEntry') {
            const { id } = panel;
            panelView = (
                <NamePanel
                    disabled={disabled}
                    label={t(
                        'filterLibrary.manage.renameEntryName',
                        "Name in the node's Method list (empty: the default):"
                    )}
                    submitText={t('filterLibrary.manage.rename', 'Rename')}
                    text={panel.text}
                    onCancel={closePanel}
                    onChange={(text) => setPanel({ ...panel, text })}
                    onSubmit={() => {
                        closePanel();
                        onRenameEntry(id, panel.text.trim());
                    }}
                />
            );
        } else if (panel?.kind === 'moveToNew') {
            const { id } = panel;
            panelView = (
                <NamePanel
                    disabled={disabled}
                    label={t('filterLibrary.manage.newNodeName', 'Name of the new node:')}
                    problem={nameProblem(panel.text)}
                    submitText={t('filterLibrary.manage.create', 'Create')}
                    text={panel.text}
                    onCancel={closePanel}
                    onChange={(text) => setPanel({ ...panel, text })}
                    onSubmit={() => {
                        closePanel();
                        onMoveEntry(id, panel.text.trim(), true);
                    }}
                />
            );
        } else if (panel?.kind === 'createNode') {
            panelView = (
                <NamePanel
                    disabled={disabled}
                    label={t('filterLibrary.manage.newNodeName', 'Name of the new node:')}
                    problem={nameProblem(panel.text)}
                    submitText={t('filterLibrary.manage.create', 'Create')}
                    text={panel.text}
                    onCancel={closePanel}
                    onChange={(text) => setPanel({ ...panel, text })}
                    onSubmit={() => {
                        closePanel();
                        onCreateNode(panel.text.trim());
                    }}
                />
            );
        } else if (panel?.kind === 'renameNode') {
            const { key } = panel;
            panelView = (
                <NamePanel
                    disabled={disabled}
                    label={t('filterLibrary.manage.renameNodeName', 'New name of the node:')}
                    problem={nameProblem(panel.text, selectedNode)}
                    submitText={t('filterLibrary.manage.rename', 'Rename')}
                    text={panel.text}
                    onCancel={closePanel}
                    onChange={(text) => setPanel({ ...panel, text })}
                    onSubmit={() => {
                        closePanel();
                        onRenameNode(key, panel.text.trim());
                    }}
                />
            );
        } else if (panel) {
            let question: string;
            let note: string | undefined;
            let buttons;
            const confirmButton = (text: string, action: () => void) => (
                <Button
                    colorScheme="blue"
                    isDisabled={disabled}
                    size="sm"
                    onClick={() => {
                        closePanel();
                        action();
                    }}
                >
                    {text}
                </Button>
            );
            const continueText = t('filterLibrary.manage.continue', 'Continue');
            if (panel.kind === 'move') {
                const { id, node } = panel;
                question = t(
                    'filterLibrary.manage.confirmMove',
                    'The open chain uses {{name}}. After the move its node no longer offers it.',
                    { name: panel.name }
                );
                buttons = confirmButton(continueText, () => onMoveEntry(id, node, false));
            } else if (panel.kind === 'hide') {
                const { id } = panel;
                question = t(
                    'filterLibrary.manage.confirmHide',
                    "The open chain uses {{name}}. Hidden, it no longer shows in the node's Method list.",
                    { name: panel.name }
                );
                buttons = confirmButton(continueText, () => onHideEntry(id, true));
            } else if (panel.kind === 'removeFilter') {
                const pkg = panel.entry.package;
                const others = pkg?.otherEntries ?? [];
                const unused = pkg?.unusedDependencies ?? [];
                const also = panel.alsoDependencies && unused.length > 0;
                question =
                    others.length > 0
                        ? t(
                              'filterLibrary.manage.confirmRemoveOthers',
                              'Remove the filter package {{name}}? These entries go with it: {{others}}.',
                              { name: pkg?.name ?? '', others: others.join(', ') }
                          )
                        : t(
                              'filterLibrary.manage.confirmRemove',
                              'Remove the filter package {{name}}?',
                              {
                                  name: pkg?.name ?? '',
                              }
                          );
                note = chainNote(entries.filter((e) => e.package?.id === pkg?.id).map((e) => e.id));
                const packageId = pkg?.id ?? '';
                buttons = (
                    <>
                        {unused.length > 0 && (
                            <Checkbox
                                isChecked={panel.alsoDependencies}
                                onChange={(e) =>
                                    setPanel({ ...panel, alsoDependencies: e.target.checked })
                                }
                            >
                                {t(
                                    'filterLibrary.remove.unusedDependencies',
                                    'Also remove what only it needed: {{packages}}',
                                    { packages: unused.join(', ') }
                                )}
                            </Checkbox>
                        )}
                        {confirmButton(t('filterLibrary.remove.confirm', 'Remove'), () =>
                            onRemoveFilter(packageId, also)
                        )}
                    </>
                );
            } else {
                const { key } = panel;
                const names = panel.entries.map((e) => e.label);
                const hasInstalled = panel.entries.some((e) => e.package);
                question =
                    names.length > 0
                        ? t(
                              'filterLibrary.manage.confirmDeleteEntries',
                              'Delete the node {{name}}? Its entries ({{others}}) go back to the nodes chaiNNer-C ships them in.',
                              { name: panel.name, others: names.join(', ') }
                          )
                        : t('filterLibrary.manage.confirmDelete', 'Delete the node {{name}}?', {
                              name: panel.name,
                          });
                note = chainNote(panel.entries.map((e) => e.id));
                buttons = (
                    <>
                        {confirmButton(t('filterLibrary.manage.deleteNode', 'Delete node'), () =>
                            onDeleteNode(key, false)
                        )}
                        {hasInstalled &&
                            confirmButton(
                                t('filterLibrary.manage.toAnyFunction', 'Filters to Any Function'),
                                () => onDeleteNode(key, true)
                            )}
                    </>
                );
            }
            panelView = (
                <VStack
                    align="stretch"
                    borderRadius="md"
                    borderWidth={1}
                    p={3}
                    spacing={2}
                    onKeyDown={(event) => {
                        if (event.key === 'Escape') {
                            event.stopPropagation();
                            closePanel();
                        }
                    }}
                >
                    <Text>{question}</Text>
                    {note && <Text fontWeight="bold">{note}</Text>}
                    <HStack
                        flexWrap="wrap"
                        spacing={2}
                    >
                        {buttons}
                        <Button
                            size="sm"
                            onClick={closePanel}
                        >
                            {t('common.cancel', 'Cancel')}
                        </Button>
                    </HStack>
                </VStack>
            );
        }

        if (nodes === null) {
            return <Text>{t('filterLibrary.manage.loading', 'The node layout is loading.')}</Text>;
        }

        return (
            <Flex
                flex={1}
                gap={3}
                minH={0}
            >
                <VStack
                    align="stretch"
                    flexShrink={0}
                    spacing={0}
                    w="230px"
                >
                    <VStack
                        align="stretch"
                        as="nav"
                        flex={1}
                        minH={0}
                        overflowY="auto"
                        spacing={0}
                    >
                        {nodes.map((node) => (
                            <Button
                                aria-current={node.name === selectedNode ? 'true' : undefined}
                                display="flex"
                                fontWeight="normal"
                                isActive={node.name === selectedNode}
                                justifyContent="space-between"
                                key={node.key || node.name}
                                size="sm"
                                variant="ghost"
                                onClick={() => {
                                    setQuery('');
                                    closePanel();
                                    onSelectNode(node.name);
                                }}
                            >
                                <Text noOfLines={1}>
                                    {node.name}
                                    {node.user && ` · ${t('filterLibrary.manage.yours', 'yours')}`}
                                </Text>
                                <Text
                                    flexShrink={0}
                                    fontSize="xs"
                                    opacity={0.7}
                                >
                                    {node.entries}
                                </Text>
                            </Button>
                        ))}
                    </VStack>
                    <Button
                        isDisabled={disabled}
                        mt={2}
                        size="sm"
                        onClick={() => setPanel({ kind: 'createNode', text: '' })}
                    >
                        + {t('filterLibrary.manage.newNode', 'New node')}
                    </Button>
                </VStack>
                <VStack
                    align="stretch"
                    flex={1}
                    minH={0}
                    minW={0}
                    spacing={2}
                >
                    <HStack>
                        <Input
                            aria-label={t(
                                'filterLibrary.manage.search',
                                'Search entries by name or function id'
                            )}
                            placeholder={t(
                                'filterLibrary.manage.search',
                                'Search entries by name or function id'
                            )}
                            value={query}
                            onChange={(e) => setQuery(e.target.value)}
                        />
                        {current?.user && !searching && (
                            <>
                                <Button
                                    flexShrink={0}
                                    isDisabled={disabled}
                                    size="sm"
                                    onClick={() =>
                                        setPanel({
                                            kind: 'renameNode',
                                            key: current.key,
                                            text: current.name,
                                        })
                                    }
                                >
                                    {t('filterLibrary.manage.renameNode', 'Rename node')}
                                </Button>
                                <Button
                                    flexShrink={0}
                                    isDisabled={disabled}
                                    size="sm"
                                    onClick={() => {
                                        const mine = entries.filter(
                                            (entry) => entry.nodeName === current.name
                                        );
                                        setPanel({
                                            kind: 'deleteNode',
                                            key: current.key,
                                            name: current.name,
                                            entries: mine,
                                        });
                                    }}
                                >
                                    {t('filterLibrary.manage.deleteNode', 'Delete node')}
                                </Button>
                            </>
                        )}
                    </HStack>
                    {panelView}
                    <Box
                        flex={1}
                        minH={0}
                        overflowY="auto"
                    >
                        {searching && (
                            <Text
                                fontSize="sm"
                                fontWeight="bold"
                                opacity={0.7}
                            >
                                {t('filterLibrary.manage.searchResults', 'Entries that match')}
                            </Text>
                        )}
                        {listed.map((entry) => (
                            <EntryRow
                                disabled={disabled}
                                entry={entry}
                                key={entry.id}
                                showNode={searching}
                                targets={targets}
                                onHide={hide}
                                onMove={move}
                                onMoveToNew={(e) =>
                                    setPanel({ kind: 'moveToNew', id: e.id, text: '' })
                                }
                                onRemove={removeFilter}
                                onRename={(e) =>
                                    setPanel({ kind: 'renameEntry', id: e.id, text: e.label })
                                }
                            />
                        ))}
                    </Box>
                </VStack>
            </Flex>
        );
    }
);
