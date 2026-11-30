'use strict';
const { args, fs, path, nodeModules, src } = require('./reference.cjs');
const { parseFunctionDefinitions } = require(src('common', 'nodes', 'parseFunctionDefinitions.ts'));
const { PassthroughMap } = require(src('common', 'PassthroughMap.ts'));
const { TypeState } = require(src('common', 'nodes', 'TypeState.ts'));
const { SchemaMap } = require(src('common', 'SchemaMap.ts'));
const { ChainLineage } = require(src('common', 'nodes', 'lineage.ts'));
const { checkNodeValidity } = require(src('common', 'nodes', 'checkNodeValidity.ts'));
const { testForInputCondition } = require(src('common', 'nodes', 'condition.ts'));
const { getGroupStacks } = require(src('common', 'nodes', 'groupStacks.ts'));
const { canConnect } = require(src('renderer', 'helpers', 'canConnect.ts'));
const { evaluate } = require(path.join(nodeModules, '@chainner', 'navi'));
const { fromJson } = require(src('common', 'types', 'json.ts'));
const { getChainnerScope } = require(src('common', 'types', 'chainner-scope.ts'));

const catalog = JSON.parse(fs.readFileSync(args.catalog, 'utf8'));
const schemata = catalog.nodes;
const definitions = parseFunctionDefinitions(schemata);
const passthrough = PassthroughMap.create(definitions);
const schemaMap = new SchemaMap(schemata);
const uuid = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
const TARGET = uuid(999);

const defaults = (schemaId) => {
    const d = schemaMap.getDefaultInput(schemaId);
    for (const k of Object.keys(d)) if (d[k] === undefined) delete d[k];
    return d;
};
// A chain: nodes [{schemaId, inputs, types}], edges [{from, output, to, input}], final {node, output}.
const build = (chain, extra, previous) => {
    const nodes = new Map();
    const narrowing = new Map();
    chain.nodes.forEach((n, i) => {
        nodes.set(uuid(i + 1), { id: uuid(i + 1), data: { id: uuid(i + 1), schemaId: n.schemaId, inputData: { ...defaults(n.schemaId), ...n.inputs } } });
        if (n.types) narrowing.set(uuid(i + 1), new Map(Object.entries(n.types).map(([k, v]) => [Number(k), evaluate(fromJson(v), getChainnerScope())])));
    });
    if (extra) nodes.set(TARGET, { id: TARGET, data: { id: TARGET, schemaId: extra, inputData: defaults(extra) } });
    const edges = chain.edges.map((e) => ({ id: `e${e.from}-${e.to}`, source: uuid(e.from + 1), target: uuid(e.to + 1), sourceHandle: `${uuid(e.from + 1)}-${e.output}`, targetHandle: `${uuid(e.to + 1)}-${e.input}`, data: {} }));
    const state = TypeState.create(nodes, edges, narrowing, new Map(), definitions, passthrough, previous);
    const lineage = ChainLineage.create(schemaMap, [...nodes.values()], edges);
    return { nodes, edges, state, lineage };
};
const validity = (built, index) => {
    const id = uuid(index + 1);
    const node = built.nodes.get(id);
    const schema = schemaMap.get(node.data.schemaId);
    const connected = new Set(built.edges.filter((e) => e.target === id).map((e) => Number(e.targetHandle.slice(37))));
    const v = checkNodeValidity({ schema, inputData: node.data.inputData, connectedInputs: connected, functionInstance: built.state.functions.get(id), chainLineage: built.lineage, nodeId: id });
    return v.isValid ? 'valid' : v.reason;
};

const accepts = (built, from, output, to, input) =>
    canConnect({ nodeId: uuid(from + 1), outputId: output }, { nodeId: to, inputId: input }, built.state, built.lineage).isValid;

if (args.samples) {
    const results = JSON.parse(fs.readFileSync(args.samples, 'utf8')).map((sample) => {
        const built = build(sample);
        if (sample.runNode !== undefined) {
            const schema = schemaMap.get(sample.nodes[sample.runNode].schemaId);
            return { nodeName: schema.name, reason: validity(built, sample.runNode) };
        }
        if (sample.proposed) {
            const { from, output, to, input } = sample.proposed;
            const result = canConnect(
                { nodeId: uuid(from + 1), outputId: output },
                { nodeId: uuid(to + 1), inputId: input },
                built.state,
                built.lineage
            );
            return { allowed: result.isValid, reason: result.isValid ? '' : result.reason };
        }
        if (sample.visibleInput) {
            const { node: index, input } = sample.visibleInput;
            const id = uuid(index + 1);
            const { schemaId, inputData } = built.nodes.get(id).data;
            const schema = schemaMap.get(schemaId);
            const instance = built.state.functions.get(id);
            const connected = (inputId) => built.state.edges.isInputConnected(id, inputId);
            const test = testForInputCondition(
                inputData, schema, (inputId) => instance.inputs.get(inputId), connected,
                () => undefined
            );
            const conditions = getGroupStacks(schema).inputConditions.get(input);
            if (!conditions?.length) throw new Error("The visibility probe needs a conditional input.");
            return { visible: connected(input) || conditions.every(test) };
        }
        if (sample.edits) {
            let previous = built.state;
            return sample.edits.map(edit => {
                sample.nodes[edit.node].inputs[edit.input] = edit.value;
                const next = build(sample, undefined, previous).state;
                const observed = sample.nodes.map((_, i) => {
                    const instance = next.functions.get(uuid(i + 1));
                    return [instance.outputs.get(0).getTypeId(), instance === previous.functions.get(uuid(i + 1))];
                });
                previous = next;
                return observed;
            });
        }
        const last = sample.nodes.length - 1;
        const type = built.state.functions.get(uuid(last + 1)).outputs.get(0);
        const result = { validity: validity(built, last) };
        if (type?.underlying === 'string' && type.type === 'literal') result.text = type.value;
        else if (type?.type === 'string') result.anyText = true;
        return result;
    });
    fs.writeFileSync(args.out, JSON.stringify(results));
    return;
}

let chains;
if (args.replay) {
    chains = JSON.parse(fs.readFileSync(args.chains, 'utf8'));
} else {
    // Generate: a source, then nodes taking the previous node's first connectable output, links the reference accepts.
    const sources = args.sources.split(',').flatMap((f) => JSON.parse(fs.readFileSync(f, 'utf8')));
    const middles = schemata.filter((s) => s.kind === 'regularNode' && !s.hasSideEffects && s.outputs.some((o) => o.hasHandle)
        && s.inputs.some((i) => i.hasHandle) && s.schemaId !== 'chainner:vapoursynth:any_function');
    chains = [];
    let limit = 0;
    const perSource = Math.ceil(Number(args.limit ?? 600) / sources.length);
    const extend = (chain, depth) => {
        if (chains.length >= limit) return;
        const last = chain.nodes.length - 1;
        const out = chain.final.output;
        let tried = 0;
        for (let k = 0; k < middles.length && chains.length < limit; k += 1) {
            const schema = middles[(k * 7 + chain.nodes.length * 13 + chains.length) % middles.length];
            const probe = build(chain, schema.schemaId);
            const input = schema.inputs.find((i) => i.hasHandle && accepts(probe, last, out, TARGET, i.id));
            if (!input) continue;
            const output = schema.outputs.find((o) => o.hasHandle && !schema.inputs.some((i) => i.fused?.outputId === o.id));
            if (!output) continue;
            const next = {
                nodes: [...chain.nodes, { schemaId: schema.schemaId, inputs: {} }],
                edges: [...chain.edges, { from: last, output: out, to: last + 1, input: input.id }],
                final: { node: last + 1, output: output.id },
            };
            if (next.nodes.length >= 3) chains.push(next);
            if (next.nodes.length < 4 && depth < 3) extend(next, depth + 1);
            tried += 1;
            if (tried >= (next.nodes.length === 2 ? 6 : 3)) return;
        }
    };
    for (const s of sources) {
        limit = chains.length + perSource;
        extend({ nodes: [{ schemaId: s.schemaId, inputs: s.inputs ?? {}, types: s.types }], edges: [], final: { node: 0, output: s.output } }, 1);
    }
    fs.writeFileSync(args.chains, JSON.stringify(chains));
}

const result = [];
for (const chain of chains) {
    const plain = build(chain);
    const entry = { validity: chain.nodes.map((_, i) => validity(plain, i)), offers: {} };
    for (const schema of schemata) {
        if (!schema.inputs.some((i) => i.hasHandle)) continue;
        const built = build(chain, schema.schemaId);
        for (const input of schema.inputs) {
            if (!input.hasHandle) continue;
            entry.offers[`${schema.schemaId}#${input.id}`] = accepts(built, chain.final.node, chain.final.output, TARGET, input.id) ? 1 : 0;
        }
    }
    result.push(entry);
}
fs.writeFileSync(args.out, JSON.stringify(result));
console.log(`chains=${chains.length}`);
