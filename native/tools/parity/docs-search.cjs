'use strict';
const { args, fs, src } = require('./reference.cjs');
const MiniSearch = require('minisearch');
const { CategoryMap } = require(src('common/CategoryMap.ts'));
const { SchemaMap } = require(src('common/SchemaMap.ts'));
const { sortNodes } = require(src('common/nodes/sort.ts'));
const docs = 'renderer/components/NodeDocumentation';
const { createSearchIndex, search } = require(src(docs, 'NodeDocumentationModal.tsx'));
const { ordered } = require(src(docs, 'NodesList.tsx'));

const catalog = JSON.parse(fs.readFileSync(args.catalog, 'utf8'));
const categories = new CategoryMap(catalog.categories);
const schemas = new SchemaMap(sortNodes(catalog.nodes, categories));
const index = createSearchIndex(schemas.schemata, categories);
const tokenize = MiniSearch.getDefault('tokenize');
const words = new Set();
const queries = new Set(['', ' ', '\t', '\u00a0', '—', 'guided', 'IMAGE', 'échelle', 'σ', 'İ', '日本語', '映像', '🎬', '色　画像', '画像・色', 'image—size', 'image\tload', 'load load']);
for (const name of [...catalog.nodes.map(n => n.name), ...catalog.categories.flatMap(c => c.groups.map(g => g.name))]) {
    queries.add(name);
    const parts = tokenize(name).filter(Boolean);
    for (const word of parts) words.add(word.toLowerCase());
    for (let i = 1; i < parts.length; ++i) queries.add(parts[i - 1] + ' ' + parts[i]);
}
for (const word of words) {
    queries.add(word);
    for (let n = 2; n <= Math.min(5, word.length); ++n) queries.add(word.slice(0, n));
    if (word.length < 3) continue;
    for (const i of new Set([0, Math.floor(word.length / 2), word.length - 1])) {
        queries.add(word.slice(0, i) + word.slice(i + 1));
        queries.add(word.slice(0, i) + 'x' + word.slice(i));
        queries.add(word.slice(0, i) + 'z' + word.slice(i + 1));
    }
}
// Include combinations across fields as well as adjacent words in node names.
for (const word of words) for (const suffix of ['image', 'color', 'model', 'load', 'size', 'video']) {
    queries.add(word + ' ' + suffix);
}
const all = [...queries];
if (all.length < 3000) throw new Error('Documentation search corpus has fewer than 3,000 distinct queries.');
const selected = args.quick === 'true' ? [...all.slice(0, 18), ...all.filter((_, i) => i % 47 === 0)] : all;
fs.writeFileSync(args.queries, JSON.stringify(selected));
const stream = fs.openSync(args.out, 'w');
try {
    for (const query of selected) {
        const { searchScores } = search(index, query);
        fs.writeSync(stream, JSON.stringify(ordered(schemas, categories, searchScores)) + '\n');
    }
} finally {
    fs.closeSync(stream);
}
