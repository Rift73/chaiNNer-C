import axios from 'axios';
import { FilterTransportReply, filterJobBody, filterJobEndpoint } from '../common/filters/api';
import { FilterJob } from '../common/filters/types';
import { log } from '../common/log';

/**
 * Sends a filter library request to the backend. The renderer cannot: a browser request carries an
 * Origin header, which the filter routes refuse (server_host.py, no_web_origin); one made here
 * carries none. The reply is handed back as text with its HTTP status (error replies included) and
 * read in the renderer; a request that did not complete becomes its failure's message.
 */
export const sendFilterJob = async (url: string, job: FilterJob): Promise<FilterTransportReply> => {
    try {
        const { method, path } = filterJobEndpoint(job);
        const body = filterJobBody(job);
        const response = await axios.request<string>({
            method,
            url: `${url}${path}`,
            data: body,
            headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
            responseType: 'text',
            // the body is read as text: a reply that is not JSON is reported as such
            transformResponse: [(data: string) => data],
            // every HTTP status is a reply: 400, 403 and 409 carry the error's code
            validateStatus: () => true,
        });
        return { status: response.status, body: response.data };
    } catch (error) {
        log.error(`The filter library request ${job.kind} failed:`, error);
        return { failure: error instanceof Error ? error.message : String(error) };
    }
};
