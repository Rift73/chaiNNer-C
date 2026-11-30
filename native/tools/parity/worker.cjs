'use strict';
const { Worker } = require('node:worker_threads');

// Large generated filter-family conditions use a deeper stack than the default Node thread.
const [entry, ...args] = process.argv.slice(2);
const worker = new Worker(entry, { argv: args, resourceLimits: { stackSizeMb: 64 } });
worker.on('error', (error) => {
    console.error(error);
    process.exitCode = 1;
});
worker.on('exit', (code) => {
    if (code !== 0) process.exitCode = code;
});
