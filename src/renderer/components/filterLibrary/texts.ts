import { TFunction } from 'i18next';
import { NameProblem } from './nodeName';
import { FilterLibraryError, LibraryPackage } from './props';

export const nameProblemText = (t: TFunction, problem: NameProblem): string => {
    switch (problem) {
        case 'needsName':
            return t('filterLibrary.place.needsName', 'Enter a name with a letter or a digit.');
        case 'reserved':
            return t('filterLibrary.place.reserved', 'A built-in node has this name.');
        default:
            return t('filterLibrary.place.taken', 'Another node has this name.');
    }
};

export const errorTitle = (t: TFunction, error: FilterLibraryError): string => {
    if (error.code === 'busy' && error.busyReason === 'run') {
        return t(
            'filterLibrary.errors.busy_run',
            'A chain is running. Stop it or wait until it ends, then try again.'
        );
    }
    if (error.code === 'busy' && error.busyReason === 'recovery') {
        return t(
            'filterLibrary.errors.busy_recovery',
            'An unfinished install is being undone. Start chaiNNer-C again to finish it.'
        );
    }
    switch (error.code) {
        case 'already_provided':
            return t(
                'filterLibrary.errors.already_provided',
                'chaiNNer-C already provides this plugin.'
            );
        case 'bad_layout':
            return t('filterLibrary.errors.bad_layout', 'The node layout file cannot be read.');
        case 'bad_record':
            return t(
                'filterLibrary.errors.bad_record',
                'The record of installed filters is damaged.'
            );
        case 'bad_reply':
            return t('filterLibrary.errors.bad_reply', "The backend's reply could not be read.");
        case 'busy':
            return t(
                'filterLibrary.errors.busy',
                'Another filter library job is running. Wait for it to end.'
            );
        case 'cancelled':
            return t('filterLibrary.errors.cancelled', 'The install was cancelled.');
        case 'download_failed':
            return t('filterLibrary.errors.download_failed', 'The download failed.');
        case 'extract_failed':
            return t('filterLibrary.errors.extract_failed', 'The download could not be unpacked.');
        case 'forbidden':
            return t(
                'filterLibrary.errors.forbidden',
                'The filter library refused the request: it did not come from chaiNNer-C.'
            );
        case 'hash_mismatch':
            return t(
                'filterLibrary.errors.hash_mismatch',
                "The download does not match the catalog's checksum, so it was not installed."
            );
        case 'in_use':
            return t(
                'filterLibrary.errors.in_use',
                'A file is in use by another program. Close the previews and try again.'
            );
        case 'load_failed':
            return t('filterLibrary.errors.load_failed', 'VapourSynth could not load the plugin.');
        case 'name_taken':
            return t('filterLibrary.errors.name_taken', 'A node of that name exists already.');
        case 'notReady':
            return t(
                'filterLibrary.errors.notReady',
                'The backend is not ready, or another job is running.'
            );
        case 'stale_layout':
            return t(
                'filterLibrary.errors.stale_layout',
                'The node layout changed in the meantime. Open the library again and repeat the step.'
            );
        case 'transport':
            return t('filterLibrary.errors.transport', 'The backend could not be reached.');
        case 'unsupported':
            return t(
                'filterLibrary.errors.unsupported',
                'This package cannot run with this VapourSynth.'
            );
        default:
            return t('filterLibrary.errors.unknown', 'The backend reported an error.');
    }
};

/** Why a package cannot run or was skipped. */
export const reasonText = (t: TFunction, reason: string): string => {
    switch (reason) {
        case 'api3':
            return t('filterLibrary.reasons.api3', 'Built for an older VapourSynth');
        case 'api_too_new':
            return t('filterLibrary.reasons.api_too_new', 'Built for a newer VapourSynth');
        case 'crashed':
            return t('filterLibrary.reasons.crashed', 'It crashed while loading');
        case 'no_build':
            return t('filterLibrary.reasons.no_build', 'No build for this system');
        case 'no_plugin':
            return t('filterLibrary.reasons.no_plugin', 'Holds no plugin');
        case 'not_a_plugin':
            return t('filterLibrary.reasons.not_a_plugin', 'Not a VapourSynth plugin');
        case 'provided':
            return t('filterLibrary.reasons.provided', 'Already provided by chaiNNer-C');
        case 'timeout':
            return t('filterLibrary.reasons.timeout', 'Loading it took too long');
        case '':
            return t('filterLibrary.reasons.unknown', 'Cannot run with this VapourSynth');
        default:
            return t('filterLibrary.reasons.other', 'Cannot run here ({{reason}})', { reason });
    }
};

export const jobText = (t: TFunction, job: string): string => {
    switch (job) {
        case 'catalog':
            return t('filterLibrary.job.catalog', 'Loading the catalog...');
        case 'layout':
            return t('filterLibrary.job.layout', 'Loading the node layout...');
        case 'stage':
            return t('filterLibrary.job.stage', 'Downloading, checking and test-loading...');
        case 'update':
            return t(
                'filterLibrary.job.update',
                'Downloading, checking and test-loading the update...'
            );
        case 'commit':
            return t('filterLibrary.job.commit', 'Installing; the node list reloads...');
        case 'discard':
            return t('filterLibrary.job.discard', 'Discarding the download...');
        case 'cancel':
            return t('filterLibrary.job.cancel', 'Cancelling...');
        case 'remove':
            return t('filterLibrary.job.remove', 'Removing...');
        default:
            return t('filterLibrary.job.setLayout', 'Saving the node layout...');
    }
};

/** The mark or button text of a card by its state. */
export const stateText = (t: TFunction, state: LibraryPackage['state']): string => {
    switch (state) {
        case 'installed':
            return t('filterLibrary.card.installed', 'Installed');
        case 'modified':
            return t('filterLibrary.card.modified', 'Installed (changed)');
        case 'provided':
            return t('filterLibrary.card.provided', 'Included');
        case 'update':
            return t('filterLibrary.card.update', 'Update');
        case 'unsupported':
            return t('filterLibrary.card.cannotRun', 'Cannot run');
        default:
            return t('filterLibrary.card.install', 'Install');
    }
};
