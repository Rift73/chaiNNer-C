import {
    Alert,
    AlertDescription,
    AlertIcon,
    AlertTitle,
    Box,
    Button,
    CloseButton,
    Flex,
    HStack,
    Modal,
    ModalBody,
    ModalCloseButton,
    ModalContent,
    ModalFooter,
    ModalHeader,
    ModalOverlay,
    Progress,
    Tab,
    TabList,
    Tabs,
    Text,
    VStack,
} from '@chakra-ui/react';
import { memo } from 'react';
import { useTranslation } from 'react-i18next';
import { noop } from '../../../common/util';
import { getFilePath } from '../../helpers/dataTransfer';
import { AddView } from './AddView';
import { LibraryView } from './LibraryView';
import { ManageView } from './ManageView';
import { PlacementView } from './PlacementView';
import { FilterLibraryDialogProps, FilterLibraryFrameProps, FilterLibraryViewId } from './props';
import { errorTitle, jobText } from './texts';

const VIEWS: readonly FilterLibraryViewId[] = ['library', 'add', 'manage'];

const ErrorBand = memo(
    ({
        error,
        onRetry,
        onDismiss,
    }: Pick<FilterLibraryFrameProps, 'error'> & {
        onRetry: () => void;
        onDismiss: () => void;
    }) => {
        const { t } = useTranslation();
        if (!error) {
            return null;
        }
        return (
            <Alert
                alignItems="flex-start"
                role="alert"
                status="error"
            >
                <AlertIcon />
                <Box
                    flex={1}
                    minW={0}
                >
                    <AlertTitle>{errorTitle(t, error)}</AlertTitle>
                    {error.message && (
                        <AlertDescription
                            display="block"
                            overflowWrap="anywhere"
                        >
                            {error.message}
                        </AlertDescription>
                    )}
                    {error.detail && (
                        <AlertDescription
                            display="block"
                            fontSize="sm"
                            opacity={0.8}
                            overflowWrap="anywhere"
                        >
                            {error.detail}
                        </AlertDescription>
                    )}
                    {error.retry && (
                        <Button
                            mt={2}
                            size="sm"
                            onClick={onRetry}
                        >
                            {t('filterLibrary.retry', 'Retry')}
                        </Button>
                    )}
                </Box>
                <CloseButton onClick={onDismiss} />
            </Alert>
        );
    }
);

const BusyFooter = memo(
    ({
        busy,
        onCancel,
    }: {
        busy: NonNullable<FilterLibraryFrameProps['busy']>;
        onCancel: () => void;
    }) => {
        const { t } = useTranslation();
        const percent = busy.progress === null ? null : Math.round(busy.progress * 100);
        const text = busy.cancelling ? jobText(t, 'cancel') : jobText(t, busy.job);
        return (
            <VStack
                align="stretch"
                spacing={2}
                w="full"
            >
                <HStack
                    justify="space-between"
                    spacing={4}
                >
                    <Text
                        flex={1}
                        minW={0}
                        noOfLines={2}
                    >
                        {[
                            percent === null || percent === 0 ? undefined : `${percent}%`,
                            busy.message || text,
                        ]
                            .filter(Boolean)
                            .join(' — ')}
                    </Text>
                    {busy.canCancel && (
                        <Button
                            isDisabled={busy.cancelling}
                            onClick={onCancel}
                        >
                            {t('common.cancel', 'Cancel')}
                        </Button>
                    )}
                </HStack>
                {percent !== null && (
                    <Progress
                        size="xs"
                        value={percent}
                    />
                )}
            </VStack>
        );
    }
);

export const FilterLibraryDialog = memo(
    ({ frame, library, add, manage, placement }: FilterLibraryDialogProps) => {
        const { t } = useTranslation();
        const {
            isOpen,
            onClose,
            closeDisabled,
            view,
            onViewChange,
            tabsDisabled,
            busy,
            error,
            notice,
            backendWaiting,
        } = frame;

        const viewNames: Record<FilterLibraryViewId, string> = {
            library: t('filterLibrary.views.library', 'Library'),
            add: t('filterLibrary.views.addFile', 'Add file'),
            manage: t('filterLibrary.views.manage', 'Manage'),
        };

        const acceptsDrop =
            !busy && !placement && !backendWaiting && frame.onDropPaths !== undefined;

        let body;
        if (backendWaiting) {
            body = (
                <VStack
                    justify="center"
                    spacing={1}
                    w="full"
                >
                    <Text fontWeight="bold">
                        {t('filterLibrary.backend.waiting', 'Waiting for the backend...')}
                    </Text>
                    <Text>
                        {t(
                            'filterLibrary.backend.starting',
                            'The backend is starting. The catalog loads when it is ready.'
                        )}
                    </Text>
                </VStack>
            );
        } else if (placement) {
            body = <PlacementView props={placement} />;
        } else if (view === 'library') {
            body = <LibraryView props={library} />;
        } else if (view === 'add') {
            body = <AddView props={add} />;
        } else {
            body = <ManageView props={manage} />;
        }

        return (
            <Modal
                isCentered
                closeOnEsc={!closeDisabled}
                closeOnOverlayClick={!closeDisabled}
                isOpen={isOpen}
                returnFocusOnClose={false}
                size="xl"
                onClose={closeDisabled ? noop : onClose}
            >
                <ModalOverlay />
                <ModalContent
                    bgColor="var(--chain-editor-bg)"
                    h="min(100% - 7.5rem, 720px)"
                    maxW="unset"
                    my={0}
                    w="min(100% - 2rem, 1000px)"
                    onDragOver={(event) => {
                        if (acceptsDrop && event.dataTransfer.types.includes('Files')) {
                            event.preventDefault();
                        }
                    }}
                    onDrop={(event) => {
                        if (acceptsDrop && event.dataTransfer.files.length > 0) {
                            event.preventDefault();
                            frame.onDropPaths?.(Array.from(event.dataTransfer.files, getFilePath));
                        }
                    }}
                >
                    <ModalHeader>{t('filterLibrary.title', 'Filter Library')}</ModalHeader>
                    <ModalCloseButton isDisabled={closeDisabled} />
                    <ModalBody
                        display="flex"
                        flexDirection="column"
                        gap={3}
                        minH={0}
                        overflow="hidden"
                    >
                        <Tabs
                            isFitted
                            index={VIEWS.indexOf(view)}
                            onChange={(index) => onViewChange(VIEWS[index])}
                        >
                            <TabList>
                                {VIEWS.map((id) => (
                                    <Tab
                                        isDisabled={tabsDisabled}
                                        key={id}
                                    >
                                        {viewNames[id]}
                                    </Tab>
                                ))}
                            </TabList>
                        </Tabs>
                        <ErrorBand
                            error={error}
                            onDismiss={frame.onDismissError}
                            onRetry={frame.onRetry}
                        />
                        {notice && !error && (
                            <Alert
                                role="status"
                                status={frame.noticeTone ?? 'success'}
                            >
                                <AlertIcon />
                                <AlertDescription>{notice}</AlertDescription>
                            </Alert>
                        )}
                        <Flex
                            flex={1}
                            minH={0}
                            overflow="hidden"
                        >
                            {body}
                        </Flex>
                    </ModalBody>
                    <ModalFooter gap={3}>
                        {busy && (
                            <BusyFooter
                                busy={busy}
                                onCancel={frame.onCancelJob}
                            />
                        )}
                        <Button
                            colorScheme="blue"
                            flexShrink={0}
                            isDisabled={closeDisabled}
                            onClick={onClose}
                        >
                            {t('common.close', 'Close')}
                        </Button>
                    </ModalFooter>
                </ModalContent>
            </Modal>
        );
    }
);
