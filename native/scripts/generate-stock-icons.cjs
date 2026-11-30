const { spawnSync } = require('node:child_process');
const { readFileSync, readdirSync, writeFileSync } = require('node:fs');
const { createRequire } = require('node:module');
const { join, resolve } = require('node:path');

// Regenerate with the stock renderer dependencies and ImageMagick with librsvg:
// node native/scripts/generate-stock-icons.cjs <stock node_modules> [stock checkout]
const root = resolve(__dirname, '../..');
const modules = resolve(process.argv[2] ?? join(root, 'node_modules'));
const requireStock = createRequire(join(modules, '..', 'package.json'));
const { createElement } = requireStock('react');
const { renderToStaticMarkup } = requireStock('react-dom/server');
const stockRoot = resolve(process.argv[3] ?? join(modules, '..'));
const renderer = join(stockRoot, 'src/renderer/components');
const customIcons = readFileSync(join(renderer, 'CustomIcons.tsx'), 'utf8');
const executionButtons = readFileSync(join(renderer, 'Header/ExecutionButtons.tsx'), 'utf8');
const nodeSelector = readFileSync(join(renderer, 'NodeSelectorPanel/NodeSelectorPanel.tsx'), 'utf8');
const paneSearch = readFileSync(join(renderer, 'PaneNodeSearchMenu.tsx'), 'utf8');
const flowBox = readFileSync(join(renderer, 'ReactFlowBox.tsx'), 'utf8');
const customEdge = readFileSync(join(renderer, 'CustomEdge/CustomEdge.tsx'), 'utf8');
const settingsModal = readFileSync(join(renderer, 'SettingsModal.tsx'), 'utf8');
const fromToDropdowns = readFileSync(join(renderer, 'groups/FromToDropdownsGroup.tsx'), 'utf8');
const optionalInputs = readFileSync(join(renderer, 'groups/OptionalInputsGroup.tsx'), 'utf8');
const anchorSelector = readFileSync(join(renderer, 'inputs/elements/AnchorSelector.tsx'), 'utf8');
const videoSeek = readFileSync(join(renderer, 'inputs/VideoSeekInput.tsx'), 'utf8');
const imagePreviewIcons = ['LargeImageOutput', 'ImageCompareView', 'MaximizedImage'].map((name) =>
    readFileSync(join(renderer, 'outputs', name + '.tsx'), 'utf8'));
const footerIcons = ['DisableSwitch', 'ValidityIndicator', 'Timer'].map((name) =>
    readFileSync(join(renderer, 'node/NodeFooter', name + '.tsx'), 'utf8'));
const pathIcons = ['FileInput', 'DirectoryInput'].map((name) =>
    readFileSync(join(renderer, 'inputs', name + '.tsx'), 'utf8'));
const headerAndDocsIcons = ['Header/KoFiButton', 'NodeDocumentation/NodeDocumentationModal'].map((name) =>
    readFileSync(join(renderer, name + '.tsx'), 'utf8'));
const side = 64;
const drawings = new Map();

function svg(viewBox, children, attributes = '') {
    return '<svg xmlns="http://www.w3.org/2000/svg" width="' + side + '" height="' + side
        + '" viewBox="' + viewBox + '" color="white" ' + attributes + '>' + children + '</svg>';
}

function fromComponent(component) {
    const markup = renderToStaticMarkup(createElement(component));
    const match = markup.match(/<svg\b([^>]*)>([\s\S]*?)<\/svg>/);
    if (!match) throw new Error('The stock icon did not emit an SVG.');
    const [, attributes, children] = match;
    const viewBox = attributes.match(/\bviewBox="([^"]+)"/)?.[1];
    if (!viewBox) throw new Error('The stock icon has no viewBox.');
    const style = attributes.match(/\b(?:fill|stroke)(?:-[\w-]+)?="[^"]*"/g) ?? [];
    return svg(viewBox, children, style.join(' '));
}

for (const source of [
    customIcons, executionButtons, nodeSelector, paneSearch, flowBox, customEdge, settingsModal,
    fromToDropdowns, optionalInputs, videoSeek, anchorSelector,
    ...footerIcons, ...pathIcons, ...headerAndDocsIcons, ...imagePreviewIcons,
]) {
    for (const [, entries, pack] of source.matchAll(
        /import\s+\{([^}]+)\}\s+from\s+'react-icons\/([a-z0-9]+)'/g
    )) {
        const library = requireStock('react-icons/' + pack);
        for (const name of entries.split(',').map((entry) => entry.trim()).filter(Boolean)) {
            if (!library[name]) throw new Error('Missing stock icon ' + name);
            drawings.set(name, fromComponent(library[name]));
        }
    }
}

for (const [name, definition] of [['PyTorch', 'PyTorchIcon'], ['ONNX', 'OnnxIcon'], ['NCNN', 'NcnnIcon']]) {
    const match = customIcons.match(new RegExp(
        'const ' + definition + ' = createIcon\\(\\{([\\s\\S]+?)\\n\\}\\);'
    ));
    const viewBox = match?.[1].match(/viewBox: '([^']+)'/)?.[1];
    const paths = match?.[1].match(/<path\b[\s\S]*?\/>/g);
    if (!viewBox || !paths?.length) throw new Error('Missing stock definition for ' + name);
    drawings.set(name, svg(viewBox, paths.join('')));
}

const chakra = requireStock('@chakra-ui/icons');
for (const name of ['ChevronDownIcon', 'ChevronRightIcon', 'ChevronUpIcon', 'CloseIcon', 'SearchIcon', 'SettingsIcon',
    'StarIcon', 'TriangleDownIcon', 'TriangleUpIcon', 'DownloadIcon', 'WarningIcon', 'InfoIcon', 'CopyIcon',
    'AddIcon', 'DeleteIcon', 'LinkIcon', 'LockIcon', 'UnlockIcon', 'RepeatIcon', 'SmallCloseIcon', 'ViewOffIcon']) {
    drawings.set(name, fromComponent(chakra[name]));
}
drawings.set('StarOutlineIcon', drawings.get('StarIcon').replaceAll('fill="currentColor"', 'fill="none"')
    .replace('color="white"', 'color="white" stroke="currentColor" stroke-width="2"'));

// Checkbox.scss changes the stock Chakra polyline's stroke and allows it outside the 12×10 view box.
// Preserve that overflow in a square atlas tile centered on the same point as the original SVG.
const checkboxIcon = requireStock('@chakra-ui/checkbox').CheckboxIcon;
const check = renderToStaticMarkup(createElement(checkboxIcon, { isChecked: true }));
const points = check.match(/<polyline\b[^>]*\bpoints="([^"]+)"/)?.[1];
const checkboxStyle = readFileSync(join(renderer, 'inputs/elements/Checkbox.scss'), 'utf8');
const stroke = checkboxStyle.match(/\bstroke-width:\s*([\d.]+)\s*!important/)?.[1];
if (!points || !stroke) throw new Error('Missing stock checkbox polyline or stroke.');
drawings.set('CheckboxCheck', svg('-1 -2 14 14', '<polyline points="' + points + '"/>',
    'fill="none" stroke="currentColor" stroke-width="' + stroke + '"'));
drawings.set('QuestionIcon', fromComponent(chakra.QuestionIcon));

// NoteNode.tsx uses this alongside the already included MdContentCopy.
drawings.set('MdContentPaste', fromComponent(requireStock('react-icons/md').MdContentPaste));
const bootstrap = requireStock('react-icons/bs');
for (const name of ['BsInputCursorText', 'BsFillMarkdownFill']) {
    drawings.set(name, fromComponent(bootstrap[name]));
}

// The Dependency Manager's "Advanced" and features "Refresh" buttons in DependencyContext.tsx.
drawings.set('MdSettings', fromComponent(requireStock('react-icons/md').MdSettings));
drawings.set('HiOutlineRefresh', fromComponent(requireStock('react-icons/hi').HiOutlineRefresh));

// "Extract value into node" in useInputRefactor.tsx.
drawings.set('CgArrowsExpandUpLeft', fromComponent(requireStock('react-icons/cg').CgArrowsExpandUpLeft));

const flowControls = readFileSync(join(modules, '@reactflow/controls/dist/esm/index.js'), 'utf8');
for (const name of ['PlusIcon', 'MinusIcon', 'FitViewIcon', 'LockIcon', 'UnlockIcon']) {
    const match = flowControls.match(new RegExp(
        'function ' + name + '\\(\\) \\{[\\s\\S]*?viewBox: "([^"]+)"[\\s\\S]*?d: "([^"]+)"'
    ));
    if (!match) throw new Error('Missing React Flow control ' + name);
    drawings.set('Flow' + name, svg(match[1], '<path d="' + match[2] + '"/>'));
}

const packages = join(root, 'backend/src/packages');
const segmenter = new Intl.Segmenter();
for (const file of readdirSync(packages, { recursive: true, withFileTypes: true })) {
    if (!file.isFile() || !file.name.endsWith('.py')) continue;
    const source = readFileSync(join(file.parentPath, file.name), 'utf8');
    for (const [, , name] of source.matchAll(/\bicon\s*=\s*(['"])([^'"\r\n]+)\1/g)) {
        if ([...segmenter.segment(name)].length === 1) drawings.set(name, null);
    }
}

function separateSvgArcOperands(name, path) {
    // Older librsvg decoders misread adjacent one-digit arc flags in valid minified SVG paths.
    const number = /[\s,]*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)/y;
    const flag = /[\s,]*([01])/y;
    return path.replace(/([Aa])([^AaCcHhLlMmQqSsTtVvZz]*)/g, (_arc, command, operands) => {
        const args = operands.trim();
        let offset = 0;
        function read(pattern) {
            pattern.lastIndex = offset;
            const match = pattern.exec(args);
            if (!match) throw new Error('Could not read SVG arc operands for ' + name);
            offset = pattern.lastIndex;
            return match[1];
        }

        const values = [];
        do {
            values.push(read(number), read(number), read(number), read(flag), read(flag), read(number), read(number));
        } while (offset < args.length);
        return command + values.join(' ');
    });
}

function alpha(name, drawing) {
    const font = join(root, 'src/public/fonts/Open Sans/OpenSans-VariableFont_wdth,wght.ttf');
    const input = drawing ? ['-background', 'none', 'RSVG:-'] : [
        '-background', 'none', '-fill', 'white', '-font', font, '-weight', '700',
        '-pointsize', '54', '-gravity', 'center', '-size', side + 'x' + side, 'label:' + name,
    ];
    const svgInput = drawing?.replace(/(<path\b[^>]*?\sd=")([^"]*)"/g, (_element, prefix, path) =>
        prefix + separateSvgArcOperands(name, path) + '"') ?? '';
    const raster = spawnSync('magick', [...input, '-alpha', 'extract', '-depth', '8', 'gray:-'],
        { input: Buffer.from(svgInput, 'utf8'), windowsHide: true });
    if (raster.error) throw raster.error;
    if (raster.status !== 0 || raster.stdout.length !== side * side
        || !raster.stdout.some(Boolean) || raster.stdout.every((alpha) => alpha === 255)) {
        throw new Error('Could not rasterize ' + name + ': ' + raster.stderr.toString());
    }
    return raster.stdout;
}

const names = [...drawings.keys()].sort((a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
const masks = names.map((name) => alpha(name, drawings.get(name)));
const assets = join(root, 'native/app/assets');
writeFileSync(join(assets, 'stock-icon-masks.r8'), Buffer.concat(masks));
writeFileSync(join(assets, 'stock-icon-names.inc'),
    '// Generated with native/scripts/generate-stock-icons.cjs. See stock-icon-notices.txt.\n'
    + names.map((name) => '    ' + JSON.stringify(name) + ',\n').join(''));
console.log('Wrote ' + names.length + ' stock icon masks.');
