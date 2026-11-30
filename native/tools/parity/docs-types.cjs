'use strict';
const { args, fs, src } = require('./reference.cjs');
const Module = require('node:module');
const path = require('node:path');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const { DOMParser } = require('@xmldom/xmldom');
const i18n = require('i18next').createInstance();
const reactI18n = require('react-i18next');
const { SchemaMap } = require(src('common/SchemaMap.ts'));
const { parseFunctionDefinitions } = require(src('common/nodes/parseFunctionDefinitions.ts'));

const schemas = JSON.parse(fs.readFileSync(args.catalog, 'utf8')).nodes;
const schemata = new SchemaMap(schemas);
const definitions = parseFunctionDefinitions(schemas);
const wrapper = tag => ({ children }) => React.createElement(tag, null, children);
const passthrough = ({ children }) => children;
const views = 'renderer/components/NodeDocumentation/';
const mocks = new Map([
    ['@chakra-ui/react', {
        Box: 'div', Center: 'div', Code: wrapper('code'), Divider: 'hr', Flex: 'div', HStack: 'div',
        Heading: 'h2', ListItem: wrapper('li'), Tooltip: passthrough, UnorderedList: wrapper('ul'), VStack: 'div',
        Text: ({ as, children, fontWeight, fontSize }) => {
            if (as === 'i') return null; // The "Condition:" prefix belongs to the page, outside the model's runs.
            return React.createElement(fontWeight === '600' ? 'strong' : fontSize === 'md' ? 'p' : 'span', null, children);
        },
    }],
    ['i18next', i18n],
    ['react-i18next', { Trans: reactI18n.Trans, useTranslation: () => ({ t: i18n.t.bind(i18n) }) }],
    ['use-context-selector', { useContext: () => ({ schemata }) }],
    ['../../contexts/BackendContext', {}],
    ['../../helpers/accentColors', {}],
    ['../../hooks/useTypeColor', { useTypeColor: () => [] }],
    ['../CustomIcons', { IconFactory: 'i' }],
    ['../Markdown', { Markdown: 'div' }],
    ['../TypeTag', { TypeTag: wrapper('kbd') }],
    ['./HighlightContainer', { NoHighlighting: passthrough, SupportHighlighting: passthrough }],
    ['./SchemaLink', { SchemaLink: 'a' }],
    ['./NodeExample', { NodeExample: 'div' }],
]);

// Run the page's JSX, including its visibility checks and translated sentences. Only the visual hosts are replaced.
function loadView(file, expose = '') {
    const filename = src(file + '.tsx');
    const mod = new Module(filename, module);
    mod.filename = filename;
    mod.paths = Module._nodeModulePaths(path.dirname(filename));
    const originalRequire = mod.require.bind(mod);
    mod.require = id => mocks.has(id) ? mocks.get(id) : originalRequire(id);
    const source = fs.readFileSync(filename, 'utf8') + '\n' + expose;
    const js = ts.transpileModule(source, { fileName: filename, compilerOptions: {
        module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true,
    } });
    mod._compile(js.outputText, filename);
    return mod.exports;
}

const visit = (element, callback) => React.Children.forEach(element, child => {
    if (React.isValidElement(child)) {
        callback(child);
        visit(child.props.children, callback);
    }
});

function conditionLines(element) {
    const xml = '<root>' + renderToStaticMarkup(element) + '</root>';
    const document = new DOMParser().parseFromString(xml, 'application/xml');
    const kinds = { strong: 'name', kbd: 'option', code: 'type' };
    return Array.from(document.getElementsByTagName('p'), line => {
        let depth = 0;
        for (let parent = line.parentNode; parent; parent = parent.parentNode)
            if (parent.nodeName === 'li') ++depth;
        const runs = [];
        for (const child of Array.from(line.childNodes)) {
            const kind = child.nodeType === 3 ? 'text' : kinds[child.nodeName];
            if (!kind) throw new Error('Unknown condition run: ' + child.nodeName);
            const value = child.textContent;
            if (kind === 'text' && runs.at(-1)?.[0] === 'text') runs.at(-1)[1] += value;
            else runs.push([kind, value]);
        }
        return [depth, runs];
    });
}

async function main() {
    await i18n.use(reactI18n.initReactI18next).init({
        lng: 'en', fallbackLng: false, interpolation: { escapeValue: false },
        resources: { en: { translation: require(src('common/locales/en/translation.json')) } },
    });
    mocks.set('../TransElement', loadView('renderer/components/TransElement'));
    const dropdownView = loadView(views + 'DropDownOptions');
    mocks.set('./DropDownOptions', dropdownView);
    const conditionView = loadView(views + 'ConditionExplanation');
    mocks.set('./ConditionExplanation', conditionView);
    const { SingleNodeInfo, InputOutputItem, TypeView } =
        loadView(views + 'NodeDocs', 'export { SingleNodeInfo, InputOutputItem, TypeView };');
    const types = {}, conditions = {};
    for (const schema of schemas) {
        const key = (kind, id) => schema.schemaId + '/' + kind + '/' + id;
        for (const input of schema.inputs) types[key('input', input.id)] = ['unlisted'];
        for (const output of schema.outputs) types[key('output', output.id)] = ['unlisted'];
        const page = SingleNodeInfo.type({ schema, functionDefinition: definitions.get(schema.schemaId), accentColor: '' });
        visit(page, item => {
            if (item.type !== InputOutputItem) return;
            const port = key(item.props.kind, item.props.item.id);
            let presentation;
            visit(InputOutputItem.type(item.props), child => {
                if (child.type === TypeView) {
                    const code = TypeView.type(child.props).props.children;
                    if (code.type !== mocks.get('@chakra-ui/react').Code || typeof code.props.children !== 'string')
                        throw new Error('Missing documentation type at ' + port);
                    presentation = ['type', code.props.children];
                } else if (child.type === dropdownView.DropDownOptions) {
                    presentation = ['options'];
                } else if (child.type === conditionView.ConditionExplanation) {
                    conditions[port] = conditionLines(child);
                }
            });
            if (!presentation) throw new Error('Missing documentation presentation at ' + port);
            types[port] = presentation;
        });
    }
    fs.writeFileSync(args.out, JSON.stringify({ types, conditions }));
}

void main();
