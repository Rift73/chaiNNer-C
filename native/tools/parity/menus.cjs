'use strict';
const { args, fs, src } = require('./reference.cjs');
const { evaluate } = require('@chainner/navi');
const { CategoryMap } = require(src('common/CategoryMap.ts'));
const { SchemaMap } = require(src('common/SchemaMap.ts'));
const { sortNodes } = require(src('common/nodes/sort.ts'));
const { parseFunctionDefinitions } = require(src('common/nodes/parseFunctionDefinitions.ts'));
const { TypeState } = require(src('common/nodes/TypeState.ts'));
const { ChainLineage } = require(src('common/nodes/lineage.ts'));
const { PassthroughMap } = require(src('common/PassthroughMap.ts'));
const { getChainnerScope } = require(src('common/types/chainner-scope.ts'));
const { fromJson } = require(src('common/types/json.ts'));
const { createMatcher } = require(src('renderer/components/PaneNodeSearchMenu.tsx'));
const { getConnectionEnd } = require(src('renderer/hooks/usePaneNodeSearchMenu.tsx'));

const catalog = JSON.parse(fs.readFileSync(args.catalog, 'utf8'));
const categories = new CategoryMap(catalog.categories);
const schemas = new SchemaMap(sortNodes(catalog.nodes, categories));
const definitions = parseFunctionDefinitions(schemas.schemata);
const passthrough = PassthroughMap.create(definitions);
const id = '00000000-0000-4000-8000-000000000001';

function menu(drag) {
    const node = { id, type: schemas.get(drag.schemaId).kind, position: { x: 0, y: 0 },
        data: { id, schemaId: drag.schemaId, inputData: { ...schemas.getDefaultInput(drag.schemaId), ...drag.inputs } } };
    const types = Object.entries(drag.types || {}).map(([port, type]) => [Number(port), evaluate(fromJson(type), getChainnerScope())]);
    const state = TypeState.create(new Map([[id, node]]), [], new Map([[id, new Map(types)]]), new Map(), definitions, passthrough);
    const lineage = new ChainLineage(schemas, [node], []);
    const start = drag.direction === 'input' ? { type: 'target', nodeId: id, inputId: drag.port }
        : { type: 'source', nodeId: id, outputId: drag.port };
    const offers = [];
    const suggested = new Set();
    for (const schema of schemas.schemata) {
        if (schema.deprecated) continue;
        const end = getConnectionEnd(start, schema, state, lineage, definitions);
        if (!end) continue;
        offers.push(schema);
        const port = end.type === 'target' ? schema.outputs.find(o => o.id === end.output)
            : schema.inputs.find(i => i.id === end.input);
        if (port.suggest) suggested.add(schema.schemaId);
    }

    const result = createMatcher(offers, categories, new Set(), suggested, new Map())('');
    const pick = result.bestMatch ?? result.flatGroups[0];
    const rows = [];
    let selected;
    for (const group of result.groups) {
        rows.push('#' + group.name);
        for (const item of group.items) {
            if (item === pick && selected === undefined) selected = rows.length;
            rows.push(item.schema.schemaId);
        }
    }
    return { name: drag.name, rows, selected };
}

const drags = JSON.parse(fs.readFileSync(args.drags, 'utf8')).map(menu);
fs.writeFileSync(args.out, JSON.stringify(drags));
