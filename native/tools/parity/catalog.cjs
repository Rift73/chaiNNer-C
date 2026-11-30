'use strict';
const { args, fs, path, nodeModules, src } = require('./reference.cjs');
const { parseFunctionDefinitions } = require(src('common', 'nodes', 'parseFunctionDefinitions.ts'));
const { PassthroughMap } = require(src('common', 'PassthroughMap.ts'));
const { TypeState } = require(src('common', 'nodes', 'TypeState.ts'));
const { testForInputCondition } = require(src('common', 'nodes', 'condition.ts'));
const { checkNodeValidity } = require(src('common', 'nodes', 'checkNodeValidity.ts'));
const { SchemaMap } = require(src('common', 'SchemaMap.ts'));
const { SchemaInputsMap } = require(src('common', 'SchemaInputsMap.ts'));
const { getInputValue, findLastIndex } = require(src('common', 'util.ts'));
const { withoutNull } = require(src('common', 'types', 'util.ts'));
const { getTypeText, getSequenceTags } = require(src('renderer', 'components', 'TypeTag.tsx'));
const { getUnavailableMask } = require(src('renderer', 'helpers', 'dropDownItems.ts'));

const catalog = JSON.parse(fs.readFileSync(args.catalog, 'utf8').replace(/^﻿/, ''));
const schemata = catalog.nodes;
const definitions = parseFunctionDefinitions(schemata);
const passthrough = PassthroughMap.create(definitions);
const schemaMap = new SchemaMap(schemata);
const schemaInputs = new SchemaInputsMap(schemata);
const NODE_ID = '00000000-0000-4000-8000-000000000001';

const typeStateFor = (schemaId, inputData) => {
    const nodes = new Map([[NODE_ID, { id: NODE_ID, data: { id: NODE_ID, schemaId, inputData } }]]);
    return TypeState.create(nodes, [], new Map(), new Map(), definitions, passthrough);
};

const someInput = (item, fn) => (item.kind !== 'group' ? fn(item) : item.inputs.some((i) => someInput(i, fn)));

// The renderer's groups (src/renderer/components/groups) for one unconnected node.
const visibleInputs = (schema, items, inputData, test) => {
    const visible = [];
    const buttons = [];
    // Note renders a single editor or Markdown body with its mode in the header.
    if (schema.schemaId === 'chainner:utility:note') return { visible, buttons };
    const walk = (list) => {
        for (const item of list) {
            if (item.kind !== 'group') {
                visible.push(item.id);
                continue;
            }
            const { group } = item;
            if (group.kind === 'conditional') {
                if (test(group.options.condition)) walk(item.inputs);
                // unconnected: a false condition shows nothing
                continue;
            }
            if (group.kind === 'optional-list') {
                const uncovered =
                    findLastIndex(item.inputs, (it) => someInput(it, (input) => getInputValue(input.id, inputData) !== undefined)) + 1;
                walk(item.inputs.slice(0, uncovered));
                if (uncovered < item.inputs.length) buttons.push(group.id);
                continue;
            }
            walk(item.inputs);
        }
    };
    walk(items);
    return { visible, buttons };
};

const tagsOf = (type, sequenceType) => {
    if (!type) return null;
    const tags = getTypeText(withoutNull(type));
    if (sequenceType) tags.push(...getSequenceTags(sequenceType));
    return tags.map((t) => t.value);
};

const result = { nodes: {} };
for (const schema of schemata) {
    const entry = {};
    const items = schemaInputs.get(schema.schemaId);
    const defaults = schemaMap.getDefaultInput(schema.schemaId);
    for (const key of Object.keys(defaults)) if (defaults[key] === undefined) delete defaults[key];
    const evaluate = (inputData) => {
        const state = typeStateFor(schema.schemaId, inputData);
        const instance = state.functions.get(NODE_ID);
        const test = testForInputCondition(inputData, schema, (id) => instance?.inputs.get(id), () => false, () => undefined);
        const { visible, buttons } = visibleInputs(schema, items, inputData, test);
        const validity = checkNodeValidity({ schema, inputData, connectedInputs: new Set(), functionInstance: instance, chainLineage: undefined, nodeId: NODE_ID });
        const outputs = schema.outputs.map((o) => [o.id, tagsOf(instance?.outputs.get(o.id), instance?.outputSequence.get(o.id))]);
        const error = state.evaluationErrors.get(NODE_ID);
        const unavailable = {};
        for (const input of schema.inputs) {
            if (input.kind !== 'dropdown') continue;
            const mask = getUnavailableMask(input.options, test);
            if (mask.includes('1')) unavailable[input.id] = mask;
        }
        return { visible, buttons, unavailable, validity: validity.isValid ? 'valid' : validity.reason, outputs, evaluationError: error ? String(error.message ?? error) : undefined };
    };
    const base = evaluate(defaults);
    entry.base = base;
    if (args.defaults) {
        result.nodes[schema.schemaId] = entry;
        continue;
    }
    entry.variants = [];
    for (const input of schema.inputs) {
        if (input.kind !== 'dropdown') continue;
        for (const option of input.options) {
            if (option.value === defaults[input.id]) continue;
            const v = evaluate({ ...defaults, [input.id]: option.value });
            entry.variants.push({ input: input.id, value: option.value, visible: v.visible, buttons: v.buttons, unavailable: v.unavailable, validity: v.validity, outputs: v.outputs });
        }
    }
    // Two dropdowns changed together, the first 300 combinations in schema order.
    entry.pairs = [];
    const dropdowns = schema.inputs.filter((i) => i.kind === 'dropdown');
    outer: for (let i = 0; i < dropdowns.length; i += 1) {
        for (let j = i + 1; j < dropdowns.length; j += 1) {
            for (const x of dropdowns[i].options) {
                for (const y of dropdowns[j].options) {
                    if (entry.pairs.length >= 300) break outer;
                    const v = evaluate({ ...defaults, [dropdowns[i].id]: x.value, [dropdowns[j].id]: y.value });
                    entry.pairs.push({ key: `${dropdowns[i].id}=${JSON.stringify(x.value)},${dropdowns[j].id}=${JSON.stringify(y.value)}`, visible: v.visible, buttons: v.buttons, unavailable: v.unavailable, validity: v.validity, outputs: v.outputs });
                }
            }
        }
    }
    result.nodes[schema.schemaId] = entry;
}
// (c), (d), (e) with a connection: each source's output to every input with a handle of every node.
if (args.sources) {
    const { evaluate } = require(path.join(nodeModules, '@chainner', 'navi'));
    const { fromJson } = require(src('common', 'types', 'json.ts'));
    const { getChainnerScope } = require(src('common', 'types', 'chainner-scope.ts'));
    const { ChainLineage } = require(src('common', 'nodes', 'lineage.ts'));
    const { canConnect } = require(src('renderer', 'helpers', 'canConnect.ts'));
    const SOURCE_ID = '00000000-0000-4000-8000-000000000002';
    const sources = JSON.parse(fs.readFileSync(args.sources, 'utf8'));
    result.connections = {};
    for (const source of sources) {
        const sourceNode = { id: SOURCE_ID, data: { id: SOURCE_ID, schemaId: source.schemaId, inputData: { ...schemaMap.getDefaultInput(source.schemaId), ...source.inputs } } };
        const narrowing = new Map();
        if (source.types) {
            narrowing.set(SOURCE_ID, new Map(Object.entries(source.types).map(([k, v]) => [Number(k), evaluate(fromJson(v), getChainnerScope())])));
        }
        const cases = {};
        for (const schema of schemata) {
            const items = schemaInputs.get(schema.schemaId);
            const defaults = schemaMap.getDefaultInput(schema.schemaId);
            for (const key of Object.keys(defaults)) if (defaults[key] === undefined) delete defaults[key];
            const target = { id: NODE_ID, data: { id: NODE_ID, schemaId: schema.schemaId, inputData: defaults } };
            const nodes = new Map([[SOURCE_ID, sourceNode], [NODE_ID, target]]);
            const before = TypeState.create(nodes, [], narrowing, new Map(), definitions, passthrough);
            const lineageBefore = ChainLineage.create(schemaMap, [...nodes.values()], []);
            for (const input of schema.inputs) {
                if (!input.hasHandle) continue;
                const key = `${schema.schemaId}#${input.id}`;
                const check = canConnect({ nodeId: SOURCE_ID, outputId: source.output }, { nodeId: NODE_ID, inputId: input.id }, before, lineageBefore);
                if (!check.isValid) {
                    cases[key] = { accepted: false, reason: check.reason };
                    continue;
                }
                const edge = { id: 'e', source: SOURCE_ID, target: NODE_ID, sourceHandle: `${SOURCE_ID}-${source.output}`, targetHandle: `${NODE_ID}-${input.id}`, data: {} };
                const state = TypeState.create(nodes, [edge], narrowing, new Map(), definitions, passthrough);
                const lineage = ChainLineage.create(schemaMap, [...nodes.values()], [edge]);
                const instance = state.functions.get(NODE_ID);
                const connected = new Set([input.id]);
                const test = testForInputCondition(defaults, schema, (id) => instance?.inputs.get(id), (id) => connected.has(id),
                    (id) => lineage.getIteratingSchemaId({ nodeId: NODE_ID, inputId: id }));
                // connected inputs of a false conditional group stay shown (ConditionalGroup)
                const shownIds = [];
                const walk = (list) => {
                    for (const item of list) {
                        if (item.kind !== 'group') { shownIds.push(item.id); continue; }
                        const { group } = item;
                        if (group.kind === 'conditional') {
                            if (test(group.options.condition)) walk(item.inputs);
                            else walk(item.inputs.filter((it) => someInput(it, (i) => connected.has(i.id))));
                            continue;
                        }
                        if (group.kind === 'optional-list') {
                            const uncovered = findLastIndex(item.inputs, (it) => someInput(it, (i) => getInputValue(i.id, defaults) !== undefined || connected.has(i.id))) + 1;
                            walk(item.inputs.slice(0, uncovered));
                            continue;
                        }
                        walk(item.inputs);
                    }
                };
                walk(items);
                const validity = checkNodeValidity({ schema, inputData: defaults, connectedInputs: connected, functionInstance: instance, chainLineage: lineage, nodeId: NODE_ID });
                cases[key] = {
                    accepted: true,
                    visible: shownIds,
                    validity: validity.isValid ? 'valid' : validity.reason,
                    outputs: schema.outputs.map((o) => [o.id, tagsOf(instance?.outputs.get(o.id), instance?.outputSequence.get(o.id))]),
                };
            }
        }
        result.connections[source.name] = cases;
    }
}
// Two sources: the first into one input, then the second offered to another input of the same node.
if (args.pairs) {
    const { ChainLineage } = require(src('common', 'nodes', 'lineage.ts'));
    const { canConnect } = require(src('renderer', 'helpers', 'canConnect.ts'));
    const FIRST = '00000000-0000-4000-8000-000000000002';
    const SECOND = '00000000-0000-4000-8000-000000000003';
    const pairs = JSON.parse(fs.readFileSync(args.pairs, 'utf8'));
    result.pairs = {};
    const make = (id, spec) => ({ id, data: { id, schemaId: spec.schemaId, inputData: { ...schemaMap.getDefaultInput(spec.schemaId), ...spec.inputs } } });
    const edgeOf = (source, output, input) => ({ id: `${source}-${input}`, source, target: NODE_ID, sourceHandle: `${source}-${output}`, targetHandle: `${NODE_ID}-${input}`, data: {} });
    for (const pair of pairs) {
        const cases = {};
        for (const schema of schemata) {
            const handles = schema.inputs.filter((i) => i.hasHandle).slice(0, 6);
            if (handles.length < 2) continue;
            const defaults = schemaMap.getDefaultInput(schema.schemaId);
            for (const key of Object.keys(defaults)) if (defaults[key] === undefined) delete defaults[key];
            const nodes = new Map([[FIRST, make(FIRST, pair.first)], [SECOND, make(SECOND, pair.second)],
                [NODE_ID, { id: NODE_ID, data: { id: NODE_ID, schemaId: schema.schemaId, inputData: defaults } }]]);
            const list = [...nodes.values()];
            const empty = TypeState.create(nodes, [], new Map(), new Map(), definitions, passthrough);
            for (const a of handles) {
                if (!canConnect({ nodeId: FIRST, outputId: pair.first.output }, { nodeId: NODE_ID, inputId: a.id }, empty, ChainLineage.create(schemaMap, list, [])).isValid) continue;
                const e1 = edgeOf(FIRST, pair.first.output, a.id);
                const s1 = TypeState.create(nodes, [e1], new Map(), new Map(), definitions, passthrough);
                const l1 = ChainLineage.create(schemaMap, list, [e1]);
                for (const b of handles) {
                    if (b.id === a.id) continue;
                    const key = `${schema.schemaId}#${a.id}+${b.id}`;
                    const check = canConnect({ nodeId: SECOND, outputId: pair.second.output }, { nodeId: NODE_ID, inputId: b.id }, s1, l1);
                    if (!check.isValid) {
                        cases[key] = { accepted: false, reason: check.reason };
                        continue;
                    }
                    const edges = [e1, edgeOf(SECOND, pair.second.output, b.id)];
                    const state = TypeState.create(nodes, edges, new Map(), new Map(), definitions, passthrough);
                    const lineage = ChainLineage.create(schemaMap, list, edges);
                    const validity = checkNodeValidity({ schema, inputData: defaults, connectedInputs: new Set([a.id, b.id]), functionInstance: state.functions.get(NODE_ID), chainLineage: lineage, nodeId: NODE_ID });
                    cases[key] = { accepted: true, validity: validity.isValid ? 'valid' : validity.reason };
                }
            }
        }
        result.pairs[pair.name] = cases;
    }
}
fs.writeFileSync(args.out, JSON.stringify(result));
console.log(`nodes=${Object.keys(result.nodes).length} errors=${Object.values(result.nodes).filter((n) => n.error).length}`);
