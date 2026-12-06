import { solve } from './solver.js';
self.onmessage = async ({ data }) => {
    if (data.type !== 'start')
        return;
    try {
        await solve(data.config, {
            resume: data.resume,
            update: message => self.postMessage(message)
        });
    }
    catch (error) {
        self.postMessage({ type: 'error', message: error?.stack || String(error) });
    }
};
