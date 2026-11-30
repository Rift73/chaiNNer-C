'use strict';
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const root = path.resolve(__dirname, '../../..');
const nodeModules = path.resolve(path.dirname(require.resolve('typescript', { paths: [root] })), '../..');
module.paths.unshift(nodeModules);
process.env.NODE_PATH = nodeModules;
Module._initPaths();

const ts = require('typescript');
const regexPath = path.join(root, 'src', 'common', 'rust-regex.ts').toLowerCase();
const typeTagPath = path.join(root, 'src', 'renderer', 'components', 'TypeTag.tsx').toLowerCase();
const menuPath = path.join(root, 'src', 'renderer', 'components', 'PaneNodeSearchMenu.tsx').toLowerCase();
const endPath = path.join(root, 'src', 'renderer', 'hooks', 'usePaneNodeSearchMenu.tsx').toLowerCase();
function between(source, from, to) {
    const start = source.indexOf(from);
    const end = source.indexOf(to, start + from.length);
    if (start < 0 || end < 0) throw new Error(`Missing reference section ${from} through ${to}`);
    return source.slice(start, end);
}
require.extensions['.ts'] = (mod, filename) => {
    if (path.resolve(filename).toLowerCase() === regexPath) {
        const { RRegex } = require(path.join(nodeModules, 'rregex', 'lib', 'commonjs.cjs'));
        mod.exports = { isRegexLoaded: () => true, regexLoaded: Promise.resolve(), RRegex };
        return;
    }
    let source = fs.readFileSync(filename, 'utf8');
    if (filename.endsWith('NodeDocumentationModal.tsx')) {
        source = "import MiniSearch from 'minisearch';\n"
            + between(source, 'const createSearchIndex =', 'const NodeDocumentationModal =')
            + '\nfunction search(searchIndex, searchQuery) {\n'
            + between(source, 'if (!searchQuery.trim())', '}, [searchIndex, searchQuery]')
            + '\n}\nexport { createSearchIndex, search };';
    } else if (filename.endsWith('NodesList.tsx')) {
        const grouping = between(source, 'const filteredSchema =', 'const selectedElement =');
        const order = between(source, 'const categoryNodesByScore =', 'return (');
        source = "import { groupBy } from '../../../common/util';\n"
            + 'const useMemo = f => f();\nexport function ordered(schemata, categories, searchScores) {\n'
            + grouping + '\nreturn sortedCategories.flatMap(category => {\n'
            + 'const categoryNodes = byCategories.get(category.id); if (!categoryNodes?.length) return [];\n'
            + order + '\nreturn [[category.id, categoryNodesByScore.map(n => [n.schemaId, searchScores?.get(n.schemaId) ?? 1])]];\n});\n}';
    }
    if (path.resolve(filename).toLowerCase() === typeTagPath) {
        // The pure part of the file (getTypeText, getSequenceTags), without React.
        const start = source.indexOf('const getColorMode');
        const end = source.indexOf('export interface TypeTagProps');
        const imports = source.slice(0, source.indexOf("import { Tag, Tooltip"));
        source = `${imports}
import { explain } from '../../common/types/explain';
import { getFields, isColor, isDirectory, isFalse, isImage, isTrue, withoutNull } from '../../common/types/util';
import { assertNever } from '../../common/util';
${source.slice(start, end)}
export { getTypeText, getSequenceTags };`;
    }
    if (path.resolve(filename).toLowerCase() === endPath) {
        source = "import { getFirstPossibleInput, getFirstPossibleOutput } from '../../common/nodes/connectedInputs';\n"
            + "import { assertNever } from '../../common/util';\n"
            + between(source, 'const getConnectionEnd =', 'interface UsePaneNodeSearchMenuValue')
            + '\nexport { getConnectionEnd };';
    } else if (path.resolve(filename).toLowerCase() === menuPath) {
        const body = between(source, 'type GroupItem =', 'interface MenuProps');
        const icon = between(body, 'const renderGroupIcon', '\n};') + '\n};';
        source = "import { assertNever, cacheLast, groupBy } from '../../common/util';\n"
            + "import { getBestMatch, getMatchingNodes } from '../helpers/nodeSearchFuncs';\n"
            + "const i18n = { t: (_key: string, fallback: string) => fallback };\n"
            + body.replace(icon, '') + '\nexport { createMatcher };';
    }
    const out = ts.transpileModule(source, {
        fileName: filename,
        compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true, resolveJsonModule: true, jsx: ts.JsxEmit.React },
    });
    mod._compile(out.outputText, filename);
};
require.extensions['.tsx'] = require.extensions['.ts'];

const src = (...p) => path.join(root, 'src', ...p);
module.exports = { args, fs, path, nodeModules, src };
