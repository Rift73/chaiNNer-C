'use strict';
const { args, fs, src } = require('./reference.cjs');
const n = require('@chainner/navi');
const { fromJson } = require(src('common', 'types', 'json.ts'));
const { parseFunctionDefinitions } = require(src('common', 'nodes', 'parseFunctionDefinitions.ts'));
const { FunctionInstance } = require(src('common', 'types', 'function.ts'));
const { SchemaMap } = require(src('common', 'SchemaMap.ts'));
const { getChainnerScope } = require(src('common', 'types', 'chainner-scope.ts'));
const { nullType } = require(src('common', 'types', 'util.ts'));
const nodes = JSON.parse(fs.readFileSync(args.catalog, 'utf8')).nodes;
const definitions = parseFunctionDefinitions(nodes);
const schemas = new SchemaMap(nodes);
const rows = [];
const ids = map => Object.fromEntries([...map].map(([key, value]) => [key, value.getTypeId()]));
const project = f => ({
    inputs: ids(f.inputs), expectations: ids(f.inputExpectations), outputs: ids(f.outputs),
    inputSequence: ids(f.inputSequence), outputSequence: ids(f.outputSequence),
    inputErrors: f.inputErrors.map(e => [e.inputId, e.inputType.getTypeId(), e.assignedType.getTypeId()]),
    outputErrors: f.outputErrors.map(e => [e.outputId, e.message ?? null]),
});
const evalExpr = (expr, scope) => n.evaluate(fromJson(expr), scope);
for (const node of nodes) {
    const schemaId = node.schemaId;
    const f = definitions.get(schemaId);
    rows.push({ schemaId, kind: 'declared', expected: project(f.defaultInstance) });
    const preset = schemas.getDefaultInput(schemaId);
    const add = (values, assigned = {}, narrow = {}, iter = {}) => {
        const map = o => new Map(Object.entries(o).map(([id, expr]) => [Number(id), evalExpr(expr, f.scope)]));
        const i = FunctionInstance.fromPartialInputs(f, id => {
            if (Object.hasOwn(assigned, id)) return evalExpr(assigned[id], f.scope);
            if (values[id] !== undefined) return f.inputDataAdapters.get(id)?.(values[id]);
            return f.inputNullable.has(id) ? nullType : undefined;
        }, map(narrow), map(iter));
        rows.push({ schemaId, kind: 'instance', values, assigned, narrow, iter, expected: project(i) });
    };
    add(preset);
    for (const inp of node.inputs) {
        if (inp.kind === 'dropdown') {
            const option = inp.options.find(o => o.value !== preset[inp.id]);
            if (option) add({ ...preset, [inp.id]: option.value });
        }
    }
    const input = node.inputs.find(i => i.hasHandle);
    if (input) add(preset, { [input.id]: 'Image { width: 64, height: 32, channels: 3 }' });
    if (node.outputs.length) add(preset, {}, { [node.outputs[0].id]: 'uint' });
    if (node.iteratorOutputs.length) add(preset, {}, {}, { [node.iteratorOutputs[0].id]: 'Sequence { length: 7 }' });
}
const scope = getChainnerScope();
const expressions = [];
const addExpr = (expression, group) => expressions.push({ expression, group, expected: evalExpr(expression, scope).getTypeId() });
for (const text of ['""', '"abc"', '"a😀"', 'string']) {
    for (const width of [0, 1, 4, 9]) {
        for (const pad of ['" "', '"ab"', '"😀"', 'string']) {
            for (const name of ['padStart', 'padEnd', 'padCenter'])
                addExpr(name + '(' + [text, width, pad].join(',') + ')');
        }
    }
}
for (const text of ['""', '"42"', '"-ff"', '"0x10"', '"１２"', '"-٢٣"', '"abc"', 'string']) {
    for (const base of [2, 10, 16, 36]) addExpr('parseInt(' + text + ', ' + base + ')');
}
for (const path of ['C:/a/b.png', 'C:/a/../b/a.b.txt', '//server/share/a.txt', 'some/relative/sub.ext', 'C:/', '.hidden']) {
    for (const levels of [0, 1, 3]) addExpr('getParentDirectory(' + JSON.stringify(path) + ', ' + levels + ')');
    addExpr('splitFilePath(' + JSON.stringify(path) + ')');
}
for (const expr of ['formatPattern("{1}", "a", "b")', 'formatPattern("{99}", "a")',
    'formatPattern("{{ok}}")', 'formatPattern("{", "x")', 'formatPattern(string, "x")',
    'regexFind(string, string, string)', 'regexReplace(string, string, string, uint)',
    'goIntoDirectory("C:/base", "child/path")', 'goIntoDirectory("C:/base", "../child")',
    'parseColorJson("{\\"kind\\":\\"rgb\\",\\"values\\":[1,0,0]}")', 'parseColorJson("invalid")']) addExpr(expr);
// Use the shipped engine for literals, error payloads, missing captures and empty matches.
for (const [text, pattern, replacement] of [
    ['ab', '(a)(b)', '{2}-{1}'], ['b', '(a)?(b)', '{1}'], ['b', '(a)?(b)', '{2}'],
    ['b', '(?P<first>a)?(?P<last>b)', '{last}'], ['b', '(?P<first>a)?(?P<last>b)', '{first}'],
    ['b', '(?P<last>b)', '{unknown}'], ['x', 'z', '{0}'], ['x', '(', '{0}'],
    ['x', 'x', '{'], ['x', 'x', '{{'], ['😀aé', '(😀|é)', '[{0}]'],
    ['\uFEFFx😀x', 'x', '-'], ['😀abc', '', '<{0}>'], ['', '', '{0}'], ['x', 'x', ''],
]) {
    const parameters = [text, pattern, replacement].map(value => JSON.stringify(value)).join(', ');
    addExpr('regexFind(' + parameters + ')');
    for (const count of [0, 1, 'inf']) addExpr('regexReplace(' + parameters + ', ' + count + ')');
}
// Boundaries are checked in both directions and at the endpoints of Unicode strings.
const boundaryCall = (name, values) => addExpr(name + '(' + values.map(value => JSON.stringify(value)).join(', ') +
    (name === 'regexReplace' ? ', inf' : '') + ')', 'regex-boundary');
for (const token of ['\\b{start}', '\\b{end}', '\\b{start-half}', '\\b{end-half}', '\\<', '\\>']) {
    for (const text of ['!aé 2b', '😀', '']) {
        boundaryCall('regexFind', [text, token, '[{0}]']);
        boundaryCall('regexReplace', [text, token, '|']);
    }
    boundaryCall('regexReplace', ['é_a 😀', '(?-u:' + token + ')', '|']);
    boundaryCall('regexFind', ['!ab', '(a' + token + 'b|ab)', '{1}']);
}
for (const [text, pattern] of [
    ['a b', '\\b{2}'], ['!ab', '\\b{x}a'], ['!ab', '\\b{start'], ['ab', '\\b{}'],
    ['a\r\nb\nc', '(?mR:^)'], ['a\r\nb\nc', '(?mR:$)'], ['é12', '(?-u:\\B)'],
    ['ab', '(?x:\\b{ start }a)'],
]) boundaryCall('regexReplace', [text, pattern, '|']);
fs.writeFileSync(args.out, JSON.stringify({ rows, expressions }));
