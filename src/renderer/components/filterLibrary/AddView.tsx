import { Button, HStack, Text, VStack } from '@chakra-ui/react';
import { memo } from 'react';
import { useTranslation } from 'react-i18next';
import { AddViewProps } from './props';

export const AddView = memo(
    ({
        props: { onPickFile, onPickFolder, chosen, refused, disabled },
    }: {
        props: AddViewProps;
    }) => {
        const { t } = useTranslation();
        return (
            <VStack
                align="stretch"
                flex={1}
                overflowY="auto"
                spacing={4}
            >
                <Text>
                    {t(
                        'filterLibrary.addFile.explain',
                        'Add a VapourSynth plugin (.dll), a Python script (.py), an archive (.zip, .7z, .rar) or a folder of your own as one package: choose it, or drop it on this window. It is checked and test-loaded first; then you choose where its functions go, as for an install from the library.'
                    )}
                </Text>
                <HStack>
                    <Button
                        colorScheme="blue"
                        isDisabled={disabled}
                        onClick={onPickFile}
                    >
                        {t('filterLibrary.addFile.pick', 'Choose a file...')}
                    </Button>
                    <Button
                        isDisabled={disabled}
                        onClick={onPickFolder}
                    >
                        {t('filterLibrary.addFile.pickFolder', 'Add folder...')}
                    </Button>
                </HStack>
                {chosen.length > 0 && (
                    <VStack
                        align="stretch"
                        spacing={0}
                    >
                        {chosen.map((path) => (
                            <Text
                                fontFamily="monospace"
                                fontSize="sm"
                                key={path}
                                overflowWrap="anywhere"
                            >
                                {path}
                            </Text>
                        ))}
                    </VStack>
                )}
                {refused.length > 0 && (
                    <Text
                        color="red.300"
                        overflowWrap="anywhere"
                        role="alert"
                    >
                        {t(
                            'filterLibrary.addFile.refused',
                            'Not a plugin (.dll), a script (.py), an archive or a folder: {{files}}',
                            { files: refused.join(', ') }
                        )}
                    </Text>
                )}
            </VStack>
        );
    }
);
