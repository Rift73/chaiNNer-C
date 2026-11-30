'use strict';
const { args, fs, src } = require('./reference.cjs');
const { parseFunctionDefinitions } = require(src('common', 'nodes', 'parseFunctionDefinitions.ts'));
const { TypeState } = require(src('common', 'nodes', 'TypeState.ts'));
const { SchemaMap } = require(src('common', 'SchemaMap.ts'));

const catalog = JSON.parse(fs.readFileSync(args.catalog, 'utf8'));
const definitions = parseFunctionDefinitions(catalog.nodes);
const schemaMap = new SchemaMap(catalog.nodes);
const ID = '00000000-0000-4000-8000-000000000001';
const outputOf = (schemaId, inputs) => {
    const inputData = { ...schemaMap.getDefaultInput(schemaId), ...inputs };
    const state = TypeState.create(new Map([[ID, { id: ID, data: { id: ID, schemaId, inputData } }]]), [], new Map(), new Map(), definitions);
    const instance = state.functions.get(ID);
    const type = instance.outputs.get(0);
    const error = instance.outputErrors[0];
    if (error || !type || type.type === 'never') return 'never';
    if (type.underlying === 'number' && type.type === 'literal') return type.value;
    return null;
};
const rows = [];
const add = (schemaId, inputs) => {
    const value = outputOf(schemaId, inputs);
    if (value === null) return;
    const expected = typeof value === 'number' && !Number.isFinite(value) ? String(value) : value;
    rows.push({ schemaId, inputs, expected });
};

const operands = [0, 1, -1, 2, 3, -3, 0.1, 0.2, 0.3, 0.7, 1.5, -2.5, 2.5, 10, 100, 0.001, 7, -7, 3.3, -0.5, 1e6, 0.05, 12.34, -0.1];
const pairs = [];
for (let i = 0; i < operands.length && pairs.length < 70; i += 1) {
    for (let j = 0; j < operands.length && pairs.length < 70; j += 3) pairs.push([operands[i], operands[(i + j) % operands.length]]);
}
pairs.unshift([3, 0.1], [0.1, 3], [-7, 3], [7, -3], [-7.5, 2], [2, 10], [2, 0.5], [-8, 1 / 3], [0, -1]);
for (const op of ['add', 'sub', 'mul', 'div', 'pow', 'log', 'max', 'min', 'mod', 'percent']) {
    for (const [a, b] of pairs) {
        add('chainner:utility:math', { 0: a, 1: op, 2: b });
    }
}
const xs = [0, 0.5, 1, 1.5, 2.5, -2.5, 3.7, -3.7, 10, 99.99, 0.3, 1e-9, 1234.5678, -0.5, 7, 63, 64, 65, 0.15, 2.675];
const ms = [1, 0.1, 0.25, 3, 7.5];
const ps = [2, 10, 1.5];
for (const operation of ['Round down', 'Round up', 'Round']) {
    for (const x of xs) {
        add('chainner:utility:math_round', { 0: x, 1: operation, 2: 'Integer' });
        for (const m of ms) {
            add('chainner:utility:math_round', { 0: x, 1: operation, 2: 'Multiple of...', 3: m });
        }
        for (const p of ps) {
            add('chainner:utility:math_round', { 0: x, 1: operation, 2: 'Power of...', 4: p });
        }
    }
}
fs.writeFileSync(args.out, JSON.stringify(rows));
console.log(`rows=${rows.length}`);
