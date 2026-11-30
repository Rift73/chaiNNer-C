import {
    Box,
    Button,
    Checkbox,
    FormControl,
    FormErrorMessage,
    HStack,
    Input,
    Select,
    Text,
    VStack,
} from '@chakra-ui/react';
import { FormEvent, memo, useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { NameProblem, validatePlacement } from './nodeName';
import { PlacementNotice, PlacementRow, PlacementRowChange, PlacementViewProps } from './props';
import { nameProblemText, reasonText } from './texts';

// A value no node can have: a node's name is never empty
const NEW_NODE = '';

const NoticeLine = memo(({ notice }: { notice: PlacementNotice }) => {
    const { t } = useTranslation();
    let text: string;
    switch (notice.kind) {
        case 'skipped':
            text = reasonText(t, notice.reason);
            break;
        case 'error':
            text = `${t('filterLibrary.stage.error', 'Needs attention')}: ${notice.detail}`;
            break;
        case 'missing':
            text = t(
                'filterLibrary.stage.missingRequirement',
                'Needs {{requirement}}, which is not installed',
                {
                    requirement: notice.requirement,
                }
            );
            break;
        default:
            text = `${t(
                'filterLibrary.stage.leftOut',
                'Functions that return no clip are left out'
            )}: ${notice.functions.join(', ')}`;
            break;
    }
    return (
        <Text overflowWrap="anywhere">
            <b>{notice.package}</b> {text}
        </Text>
    );
});

const Row = memo(
    ({
        row,
        index,
        problem,
        targets,
        onChange,
    }: {
        row: PlacementRow;
        index: number;
        problem: NameProblem | undefined;
        targets: readonly string[];
        onChange: (index: number, change: PlacementRowChange) => void;
    }) => {
        const { t } = useTranslation();
        const choices =
            row.newNode || targets.includes(row.node) ? targets : [row.node, ...targets];
        return (
            <VStack
                align="stretch"
                borderBottomWidth={1}
                py={2}
                spacing={1}
            >
                <Text
                    fontFamily="monospace"
                    fontSize="sm"
                    overflowWrap="anywhere"
                >
                    {row.functionId}
                </Text>
                <HStack
                    align="flex-start"
                    flexWrap="wrap"
                    spacing={2}
                >
                    <Select
                        aria-label={row.functionId}
                        flex="1 1 12rem"
                        isDisabled={row.alreadyPlaced}
                        value={row.newNode ? NEW_NODE : row.node}
                        w="auto"
                        onChange={(e) =>
                            e.target.value === NEW_NODE
                                ? onChange(index, { newNode: true, node: '' })
                                : onChange(index, { newNode: false, node: e.target.value })
                        }
                    >
                        {choices.map((name) => (
                            <option
                                key={name}
                                value={name}
                            >
                                {name}
                            </option>
                        ))}
                        <option value={NEW_NODE}>
                            {t('filterLibrary.place.newNode', 'New node...')}
                        </option>
                    </Select>
                    {row.newNode && !row.alreadyPlaced && (
                        <FormControl
                            flex="1 1 12rem"
                            isInvalid={problem !== undefined}
                        >
                            <Input
                                aria-label={t(
                                    'filterLibrary.place.newNodeName',
                                    'Name of the new node'
                                )}
                                placeholder={t(
                                    'filterLibrary.place.newNodeName',
                                    'Name of the new node'
                                )}
                                value={row.node}
                                onChange={(e) => onChange(index, { node: e.target.value })}
                            />
                            {problem && (
                                <FormErrorMessage>{nameProblemText(t, problem)}</FormErrorMessage>
                            )}
                        </FormControl>
                    )}
                    <Input
                        aria-label={row.functionId}
                        flex="1 1 12rem"
                        isDisabled={row.alreadyPlaced}
                        value={row.label}
                        w="auto"
                        onChange={(e) => onChange(index, { label: e.target.value })}
                    />
                    <Checkbox
                        alignSelf="center"
                        isChecked={row.hide}
                        isDisabled={row.alreadyPlaced}
                        onChange={(e) => onChange(index, { hide: e.target.checked })}
                    >
                        {t('filterLibrary.place.hide', 'Hide')}
                    </Checkbox>
                </HStack>
                {row.alreadyPlaced && (
                    <Text
                        fontSize="sm"
                        opacity={0.8}
                    >
                        {t(
                            'filterLibrary.place.keepsPlace',
                            'Already placed: it keeps its node, name and visibility.'
                        )}
                    </Text>
                )}
            </VStack>
        );
    }
);

export const PlacementView = memo(
    ({
        props: {
            packages,
            functionCount,
            notices,
            rows,
            targets,
            nodes,
            reservedNames,
            onChangeRow,
            onConfirm,
            onBack,
            disabled,
        },
    }: {
        props: PlacementViewProps;
    }) => {
        const { t } = useTranslation();
        const problems = useMemo(
            () => validatePlacement(rows, nodes, reservedNames),
            [rows, nodes, reservedNames]
        );
        const canConfirm = !disabled && problems.every((p) => p === undefined);

        const submit = (event: FormEvent) => {
            event.preventDefault();
            if (canConfirm) {
                onConfirm();
            }
        };

        return (
            <VStack
                align="stretch"
                as="form"
                flex={1}
                minH={0}
                spacing={3}
                onSubmit={submit}
            >
                <Box>
                    <Text
                        fontSize="lg"
                        fontWeight="bold"
                    >
                        {t('filterLibrary.place.title', 'Where should it go?')}
                    </Text>
                    <Text>
                        {t(
                            'filterLibrary.place.summary',
                            '{{packages}}: {{count}} functions found',
                            {
                                packages: packages.join(', '),
                                count: functionCount,
                            }
                        )}
                    </Text>
                </Box>
                {notices.length > 0 && (
                    <VStack
                        align="stretch"
                        spacing={1}
                    >
                        {notices.map((notice) => (
                            <NoticeLine
                                key={`${notice.kind}:${notice.package}`}
                                notice={notice}
                            />
                        ))}
                    </VStack>
                )}
                <Box
                    flex={1}
                    minH={0}
                    overflowY="auto"
                >
                    {rows.map((row, index) => (
                        <Row
                            index={index}
                            key={`${row.packageName}:${row.functionId}`}
                            problem={problems[index]}
                            row={row}
                            targets={targets}
                            onChange={onChangeRow}
                        />
                    ))}
                </Box>
                <HStack justify="flex-end">
                    <Button
                        isDisabled={disabled}
                        onClick={onBack}
                    >
                        {t('common.cancel', 'Cancel')}
                    </Button>
                    <Button
                        colorScheme="blue"
                        isDisabled={!canConfirm}
                        type="submit"
                    >
                        {t('filterLibrary.place.install', 'Install')}
                    </Button>
                </HStack>
            </VStack>
        );
    }
);
