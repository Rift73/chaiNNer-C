'use strict';
const { args, fs, src } = require('./reference.cjs');
const { parseFunctionDefinitions } = require(src('common', 'nodes', 'parseFunctionDefinitions.ts'));

const image = { schemaId: 'test:image', name: 'Image', kind: 'regularNode', hasSideEffects: true,
    inputs: [], outputs: [{ id: 0, label: 'Image', kind: 'generic', type: 'Image', hasHandle: true }],
    groupLayout: [], iteratorInputs: [], iteratorOutputs: [] };
const cycle = { ...image, schemaId: 'test:cycle', name: 'Cycle', hasSideEffects: false, outputs: [],
    inputs: [0, 1].map(id => ({ id, label: id === 0 ? 'A' : 'B', kind: 'generic', optional: false,
        hasHandle: true, followsInputs: true, type: 'match Input' + (1 - id) + ' { Image => Image, _ => VideoClip }' })),
    groupLayout: [0, 1] };
const cases = [[image], [image, cycle]].map(nodes => {
    let accepted = true;
    try {
        parseFunctionDefinitions(nodes);
    } catch (error) {
        if (!String(error).includes('cyclic dependency')) throw error;
        accepted = false;
    }
    return { catalog: { nodes, categories: [], categoriesMissingNodes: [], complete: true }, accepted };
});
const data = JSON.stringify(cases);
fs.writeFileSync(args.out, args.header ? 'R"json(' + data + ')json"\n' : data);
