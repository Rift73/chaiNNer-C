'use strict';
const { args, fs, src } = require('./reference.cjs');
const n = require('@chainner/navi');
const { fromJson } = require(src('common', 'types', 'json.ts'));
const definitions = `
    struct Point { x: number, y: number }
    struct Pixel { point: Point, color: string }
    enum Mode { Fast, Fine }
    def twice(x: number): number { x + x }
    let origin = Point { x: 0, y: 0 };
`;
const builder = new n.ScopeBuilder('vectors', n.globalScope);
for (const def of n.parseDefinitions(new n.SourceDocument(definitions, 'vectors'))) builder.add(def);
const scope = builder.createScope();
const evaluate = (expression) => n.evaluate(fromJson(expression), scope);
const rows = [];
const add = (op, operands, fn, acceptError = false) => {
    let expected;
    try {
        const result = fn();
        expected = typeof result === 'boolean' ? result : result.getTypeId();
    } catch (error) {
        if (!acceptError || !error.details?.type) throw new Error(op + ' ' + JSON.stringify(operands), { cause: error });
        expected = { error: error.details.type };
    }
    rows.push({ op, operands, expected });
};
const expr = (value, invalid = false) => add('eval', [value], () => evaluate(value), invalid);
const numbers = ['never', 'number', 'nan', '-inf', 'inf', '-2', '-1', '-0', '0', '0.5', '1', '2', '9',
    'int', 'uint', 'int(-3..2)', 'int(0..1)', 'int(2..5)', 'int(10..)', 'nonInt(..)', 'nonInt(-3..1)',
    'nonInt(0..5)', '-1.5..2', '0!..1', '0..1', '0..!1', '0!..!1',
    '0!..!3', '..0', '0..', '..', '0 | 2 | nan', 'int(-3..0) | nonInt(0..3)'];
const text = ['string', '""', '"a"', '"ab"', '"😀"', '"a" | "c"', 'invStrSet("" | "a")', 'invStrSet("a" | "b")'];
const objects = ['any', 'anyStruct', 'true', 'false', 'bool', 'Point', 'origin', 'Point { x: 1 }',
    'Point { y: int(0..1) }', 'Pixel { point: origin, color: "red" }', 'Mode', 'Mode::Fast',
    'notStructs(Point | true)', 'Point | string', 'int | string | false'];
const types = [...numbers, ...text, ...objects];
const cached = new Map(types.map(s => [s, evaluate(s)]));
for (const [left, a] of cached) {
    expr(left);
    for (const [right, b] of cached) {
        for (const [op, fn] of [['union', n.union], ['intersect', n.intersect], ['without', n.without], ['subset', n.isSubsetOf]])
            add(op, [left, right], () => fn(a, b));
    }
}
const numeric = ['0', '-1', '2', '-2.5', '2.5', 'nan', 'inf', '-inf', 'int(-2..3)', 'nonInt(0..2)',
    '-2!..2', 'int', 'number', '0 | inf'];
for (const a of numeric) {
    for (const fn of ['abs', 'floor', 'ceil', 'round', 'number::neg', 'number::rec'])
        expr(fn + '(' + a + ')');
    for (const b of numeric) {
        for (const fn of ['number::add', 'number::sub', 'number::mul', 'number::div', 'number::mod',
                          'number::lte', 'number::lt', 'min', 'max']) expr(fn + '(' + a + ', ' + b + ')');
    }
    // Integral exponents with binary-exact finite results keep this row independent of libm tolerance.
    for (const b of ['-2', '0', '1', '2', '3']) expr('number::pow(' + a + ', ' + b + ')');
}
for (const s of text) {
    expr('string::len(' + s + ')');
    for (const b of text) {
        expr('string::concat(' + s + ', ' + b + ')');
        expr('string::indexOf(' + s + ', ' + b + ')');
        expr('string::replace(' + s + ', ' + b + ', "😀", int(0..2))');
    }
    for (const k of ['0', '1', '2', 'int(0..4)', 'uint']) {
        expr('string::repeat(' + s + ', ' + k + ')');
        expr('string::slice(' + s + ', -1, ' + k + ')');
    }
}
for (const s of ['number::parseInt("1f", 16)', 'number::parseInt("-3", 10)', 'toString(2 | 4)',
    'number::sin(0)', 'number::cos(0)', 'number::exp(0)', 'number::log(1)', 'number::sin(..)',
    'number::cos(int)', 'number::exp(-inf)', 'number::log(-1)', 'number::pow(4, 0.5)',
    'string::slice("a😀bc", -3, 2)', 'string::replace("😀a", "", "-", inf)', 'bool::or(false, bool)',
    'bool::and()', 'any::eq(Point, origin)', 'any::eq(nan, nan)', 'twice(2)', 'if true { 3 } else { 4 }',
    'match (Point | string) { Point as p => p.x, _ => 0 }', 'Point { ...origin, y: 3 }.y',
    'Pixel { point: Point { x: 8 } }.point.x', 'let x = 3; def f(t: number) { t + x } f(4)']) expr(s);
for (const e of ['Point.z', 'UnboundName', 'Point { x: "s" }', 'twice("s")',
    'match bool { true => 1 }', 'twice()', 'Point { bad: 2 }']) expr(e, true);
for (const e of [false, true, { type: 'numeric-literal', value: 'NaN' }, { type: 'string-literal', value: '\n😀' },
    { type: 'named', name: 'Point', fields: { x: { type: 'interval', min: '-inf', max: 2 }, y: 0 } },
    { type: 'field-access', of: 'origin', field: 'x' }, { type: 'function-call', name: 'twice', args: [2] },
    { type: 'union', items: [true, 42] }, { type: 'intersection', items: ['number', 42] },
    { type: 'match', of: [1, '"s"'], arms: [{ pattern: 'number', binding: 'x', to: 'x' }, { pattern: 'any', to: false }] }]) expr(e);
fs.writeFileSync(args.out, JSON.stringify({ definitions, rows }));
