/* Build-time stock semantic extractor for chaiNNer-C native run payload building.
 *
 * Runs the ORIGINAL stock TypeScript/Navi machinery (`parseFunctionDefinitions` +
 * `PassthroughMap.create` from `src/common/`) against a `/nodes` catalog JSON and emits
 * a compact, deterministic, shape-fingerprinted run-semantics manifest for C++.
 *
 * Uses only existing repo dependencies (`typescript`, `@chainner/navi`, `uuid`) and Node
 * built-ins — no shipped JS engine and no modifications to `src/`.
 *
 * Usage:
 *   node native/app/tools/extract_run_semantics.cjs \
 *     --input <node-catalog.json> \
 *     [--output <run-semantics.json>] \
 *     [--embed-into <catalog-with-semantics.json>] \
 *     [--check <existing-manifest-or-catalog.json>] \
 *     [--node-modules <path-to-node_modules>] \
 *     [--repo-root <stock-checkout>]
 */
'use strict';

const crypto = require('node:crypto');
const fs = require('node:fs');
const Module = require('node:module');
const path = require('node:path');

const FORMAT_VERSION = 1;
const GENERATOR_ID = 'stock-navi-semantics-v1';

// Supported C++ PortTypeMask domain names (native/app/src/core/schema_catalog.hpp).
// Strictly limited to stock schema domains; unrecognized types degrade to 'any' (tri-state safe).
const SUPPORTED_STRUCT_DOMAINS = new Map([
    ['Image', 'Image'],
    ['Color', 'Color'],
    ['Directory', 'Directory'],
    ['File', 'File'],
    ['Seed', 'Seed'],
    ['Audio', 'Audio'],
    ['AudioStream', 'AudioStream'],
    ['Video', 'Video'],
    ['VideoClip', 'VideoClip'],
    ['VSFilter', 'VSFilter'],
    ['PyTorchModel', 'PyTorchModel'],
    ['PyTorchScript', 'PyTorchScript'],
    ['NcnnNetwork', 'NcnnNetwork'],
    ['OnnxModel', 'OnnxModel'],
    ['TensorRTEngine', 'TensorRTEngine'],
    ['MIGraphXProgram', 'MIGraphXProgram'],
    ['ImageMetadata', 'ImageMetadata'],
    ['ColourInfo', 'ColourInfo'],
    ['Sequence', 'Sequence'],
    ['true', 'bool'],
    ['false', 'bool'],
]);

function extractFiniteChannelList(channelType) {
    if (!channelType) return null;
    const set = new Set();
    const visit = (t) => {
        if (!t) return false;
        if (t.underlying === 'union' && Array.isArray(t.items)) {
            for (const item of t.items) {
                if (!visit(item)) return false;
            }
            return true;
        }
        if (t.underlying === 'number') {
            if (t.type === 'literal' && Number.isInteger(t.value) && t.value >= 1 && t.value <= 16) {
                set.add(t.value);
                return true;
            }
            if (
                t.type === 'int-interval'
                && Number.isFinite(t.min)
                && Number.isFinite(t.max)
                && Number.isInteger(t.min)
                && Number.isInteger(t.max)
                && t.min >= 1
                && t.max >= t.min
                && t.max <= 16
            ) {
                for (let c = t.min; c <= t.max; c += 1) {
                    set.add(c);
                }
                return true;
            }
        }
        return false;
    };
    if (!visit(channelType) || set.size === 0) {
        return null;
    }
    return [...set].sort((a, b) => a - b);
}

function getStructField(structInstance, fieldName) {
    if (!structInstance?.descriptor?.fields || !Array.isArray(structInstance.fields)) {
        return null;
    }
    for (let i = 0; i < structInstance.descriptor.fields.length; i += 1) {
        if (structInstance.descriptor.fields[i]?.name === fieldName) {
            return structInstance.fields[i] ?? null;
        }
    }
    return null;
}

function extractSupportedPortTypeFact(portId, naviType) {
    if (!naviType) return null;

    const domains = new Set();
    let hasImage = false;
    let imageChannelsUnbounded = false;
    const imageChannelSet = new Set();
    let hasColor = false;
    let colorChannelsUnbounded = false;
    const colorChannelSet = new Set();

    const visit = (t) => {
        if (!t || t.underlying === 'never') return;
        if (t.underlying === 'any') {
            domains.add('any');
            return;
        }
        if (t.underlying === 'union' && Array.isArray(t.items)) {
            for (const item of t.items) {
                visit(item);
            }
            return;
        }
        if (t.underlying === 'number') {
            domains.add('number');
            return;
        }
        if (t.underlying === 'string') {
            domains.add('string');
            return;
        }
        if (t.underlying === 'struct') {
            if (t.type !== 'instance' || !t.descriptor || typeof t.descriptor.name !== 'string') {
                domains.add('any');
                return;
            }
            const name = t.descriptor.name;
            if (name === 'null' || name === 'Error') {
                return;
            }
            const mapped = SUPPORTED_STRUCT_DOMAINS.get(name);
            if (!mapped) {
                domains.add('any');
                return;
            }
            domains.add(mapped);
            if (mapped === 'Image') {
                hasImage = true;
                const ch = extractFiniteChannelList(getStructField(t, 'channels'));
                if (!ch) {
                    imageChannelsUnbounded = true;
                } else {
                    for (const c of ch) imageChannelSet.add(c);
                }
            } else if (mapped === 'Color') {
                hasColor = true;
                const ch = extractFiniteChannelList(getStructField(t, 'channels'));
                if (!ch) {
                    colorChannelsUnbounded = true;
                } else {
                    for (const c of ch) colorChannelSet.add(c);
                }
            }
            return;
        }
        domains.add('any');
    };

    visit(naviType);

    if (domains.has('any')) {
        return { id: portId, domains: ['any'] };
    }

    const sortedDomains = [...domains].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    const fact = {
        id: portId,
        domains: sortedDomains,
    };
    if (hasImage && !imageChannelsUnbounded && imageChannelSet.size > 0) {
        fact.imageChannels = [...imageChannelSet].sort((a, b) => a - b);
    }
    if (hasColor && !colorChannelsUnbounded && colorChannelSet.size > 0) {
        fact.colorChannels = [...colorChannelSet].sort((a, b) => a - b);
    }
    return fact;
}

function printUsage(stream) {
    stream.write(
        'Usage: node native/app/tools/extract_run_semantics.cjs --input <catalog.json> '
            + '[--output <manifest.json>] [--embed-into <out-catalog.json>] '
            + '[--check <existing.json>] [--node-modules <dir>] [--repo-root <stock-checkout>]\n'
    );
}

function parseArgs(argv) {
    const args = {
        input: null,
        output: null,
        embedInto: null,
        check: null,
        nodeModules: null,
        repoRoot: null,
        help: false,
    };

    for (let i = 0; i < argv.length; i += 1) {
        const token = argv[i];
        if (token === '-h' || token === '--help') {
            args.help = true;
            continue;
        }
        const takeValue = (flag) => {
            if (i + 1 >= argv.length) {
                throw new Error(`Missing value for ${flag}`);
            }
            i += 1;
            return argv[i];
        };
        if (token === '--input') {
            args.input = takeValue(token);
        } else if (token === '--output') {
            args.output = takeValue(token);
        } else if (token === '--embed-into') {
            args.embedInto = takeValue(token);
        } else if (token === '--check') {
            args.check = takeValue(token);
        } else if (token === '--node-modules') {
            args.nodeModules = takeValue(token);
        } else if (token === '--repo-root') {
            args.repoRoot = takeValue(token);
        } else {
            throw new Error(`Unknown argument: ${token}`);
        }
    }

    return args;
}

function isPlainObject(value) {
    return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function normalizeInt(value, fallback) {
    return typeof value === 'number' && Number.isFinite(value) ? Math.trunc(value) : fallback;
}

function canonicalizeJson(value) {
    if (value === null || value === undefined) return null;
    if (typeof value === 'number') {
        return Object.is(value, -0) ? 0 : value;
    }
    if (typeof value !== 'object') {
        return value;
    }
    if (Array.isArray(value)) {
        return value.map(canonicalizeJson);
    }
    const sorted = {};
    const keys = Object.keys(value).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    for (const k of keys) {
        if (value[k] !== undefined) {
            sorted[k] = canonicalizeJson(value[k]);
        }
    }
    return sorted;
}

// Builds the exact canonical ordered shape object matching C++
// `cn::app::compute_passthrough_shape_hash` in `native/app/src/core/schema_catalog.cpp`.
function buildPassthroughShape(schema) {
    const rawInputs = Array.isArray(schema.inputs) ? schema.inputs.filter(isPlainObject) : [];
    const rawOutputs = Array.isArray(schema.outputs) ? schema.outputs.filter(isPlainObject) : [];
    const rawIterInputs = Array.isArray(schema.iteratorInputs)
        ? schema.iteratorInputs.filter(isPlainObject)
        : [];
    const rawIterOutputs = Array.isArray(schema.iteratorOutputs)
        ? schema.iteratorOutputs.filter(isPlainObject)
        : [];

    const inputs = rawInputs.map((inp) => ({
        fusedOutputId:
            isPlainObject(inp.fused)
            && typeof inp.fused.outputId === 'number'
            && Number.isFinite(inp.fused.outputId)
                ? Math.trunc(inp.fused.outputId)
                : null,
        hasHandle: typeof inp.hasHandle === 'boolean' ? inp.hasHandle : true,
        id: normalizeInt(inp.id, 0),
        optional: inp.optional === true,
        type: inp.type !== undefined && inp.type !== null ? canonicalizeJson(inp.type) : null,
        typeDefinitions:
            typeof inp.typeDefinitions === 'string' && inp.typeDefinitions.length > 0
                ? inp.typeDefinitions
                : null,
    }));

    const iteratorInputs = rawIterInputs.map((ii) => ({
        id: normalizeInt(ii.id, 0),
        inputs: Array.isArray(ii.inputs)
            ? ii.inputs
                  .filter((x) => typeof x === 'number' && Number.isFinite(x))
                  .map((x) => Math.trunc(x))
            : [],
        sequenceType:
            ii.sequenceType !== undefined && ii.sequenceType !== null
                ? canonicalizeJson(ii.sequenceType)
                : null,
    }));

    const iteratorOutputs = rawIterOutputs.map((io) => ({
        id: normalizeInt(io.id, 0),
        outputs: Array.isArray(io.outputs)
            ? io.outputs
                  .filter((x) => typeof x === 'number' && Number.isFinite(x))
                  .map((x) => Math.trunc(x))
            : [],
        sequenceType:
            io.sequenceType !== undefined && io.sequenceType !== null
                ? canonicalizeJson(io.sequenceType)
                : null,
    }));

    const outputs = rawOutputs.map((out) => ({
        hasHandle: typeof out.hasHandle === 'boolean' ? out.hasHandle : true,
        id: normalizeInt(out.id, 0),
        passthroughOf:
            typeof out.passthroughOf === 'number' && Number.isFinite(out.passthroughOf)
                ? Math.trunc(out.passthroughOf)
                : null,
        type: out.type !== undefined && out.type !== null ? canonicalizeJson(out.type) : null,
    }));

    return {
        hasSideEffects: schema.hasSideEffects === true,
        inputs,
        iteratorInputs,
        iteratorOutputs,
        kind: typeof schema.kind === 'string' && schema.kind.length > 0 ? schema.kind : 'regularNode',
        outputs,
        schemaId: typeof schema.schemaId === 'string' ? schema.schemaId : '',
    };
}

function computePassthroughShapeHash(schema) {
    const shape = buildPassthroughShape(schema);
    return crypto.createHash('md5').update(JSON.stringify(shape), 'utf8').digest('hex');
}

function configureModulePaths(repoRoot, customNodeModules) {
    const extraDirs = [];
    if (customNodeModules) {
        extraDirs.push(path.resolve(customNodeModules));
    }
    const repoNodeModules = path.join(repoRoot, 'node_modules');
    if (fs.existsSync(repoNodeModules)) {
        extraDirs.push(repoNodeModules);
    }
    if (extraDirs.length > 0) {
        for (let i = extraDirs.length - 1; i >= 0; i -= 1) {
            if (!module.paths.includes(extraDirs[i])) {
                module.paths.unshift(extraDirs[i]);
            }
        }
        const existing = process.env.NODE_PATH ? process.env.NODE_PATH.split(path.delimiter) : [];
        process.env.NODE_PATH = [...extraDirs, ...existing].filter(Boolean).join(path.delimiter);
        Module._initPaths();
    }
}

function loadStockSemanticsModules(repoRoot) {
    let ts;
    try {
        ts = require('typescript');
    } catch (error) {
        throw new Error(
            `Unable to load 'typescript' (pass --node-modules <dir> or set NODE_PATH): ${error.message}`
        );
    }

    const rustRegexPathLower = path.resolve(repoRoot, 'src', 'common', 'rust-regex.ts').toLowerCase();
    const prevExtension = require.extensions['.ts'];
    require.extensions['.ts'] = (mod, filename) => {
        if (path.resolve(filename).toLowerCase() === rustRegexPathLower) {
            // Stock `src/common/rust-regex.ts` imports a Vite `?url` WASM asset.
            // When regex WASM is not loaded, stock `chainner-builtin.ts` already falls back
            // to `union(StringType.instance, newError.default)` with zero effect on
            // `PassthroughMap.create`.
            mod.exports = {
                isRegexLoaded: () => false,
                regexLoaded: Promise.resolve(),
                RRegex: class RRegex {},
            };
            return;
        }
        const source = fs.readFileSync(filename, 'utf8');
        const transpiled = ts.transpileModule(source, {
            fileName: filename,
            compilerOptions: {
                module: ts.ModuleKind.CommonJS,
                target: ts.ScriptTarget.ES2022,
                esModuleInterop: true,
                resolveJsonModule: true,
            },
        });
        mod._compile(transpiled.outputText, filename);
    };

    try {
        const parsePath = path.join(repoRoot, 'src', 'common', 'nodes', 'parseFunctionDefinitions.ts');
        const passthroughPath = path.join(repoRoot, 'src', 'common', 'PassthroughMap.ts');
        const { parseFunctionDefinitions } = require(parsePath);
        const { PassthroughMap } = require(passthroughPath);
        return { parseFunctionDefinitions, PassthroughMap };
    } finally {
        if (prevExtension === undefined) {
            delete require.extensions['.ts'];
        } else {
            require.extensions['.ts'] = prevExtension;
        }
    }
}

function extractRunSemantics(catalogJson, options = {}) {
    if (!isPlainObject(catalogJson) || !Array.isArray(catalogJson.nodes)) {
        throw new Error('Input JSON must be a /nodes catalog object with a "nodes" array.');
    }

    const localRoot = path.resolve(__dirname, '..', '..', '..');
    // Without --repo-root, the checkout that holds --node-modules; a given --repo-root wins.
    const repoRoot = fs.realpathSync(options.repoRoot !== undefined
        ? path.resolve(options.repoRoot)
        : options.nodeModules
            ? path.dirname(path.resolve(options.nodeModules))
            : localRoot);
    if (!fs.existsSync(path.join(repoRoot, 'src', 'common', 'PassthroughMap.ts'))) {
        throw new Error('Pass --repo-root pointing to the stock chaiNNer-C source checkout.');
    }
    configureModulePaths(repoRoot, options.nodeModules ?? null);
    const { parseFunctionDefinitions, PassthroughMap } = loadStockSemanticsModules(repoRoot);

    const nodes = catalogJson.nodes.filter(
        (n) => isPlainObject(n) && typeof n.schemaId === 'string' && n.schemaId.length > 0
    );
    const definitions = parseFunctionDefinitions(nodes);
    const passthroughMap = PassthroughMap.create(definitions);

    // Match SchemaCatalog::load_from_nodes_response and JS Map semantics: last entry wins on duplicate schemaId.
    const byId = new Map();
    for (const schema of nodes) {
        byId.set(schema.schemaId, schema);
    }

    const sortedIds = [...byId.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    const schemas = {};
    let passthroughCount = 0;

    for (const schemaId of sortedIds) {
        const schema = byId.get(schemaId);
        const shape = computePassthroughShapeHash(schema);
        const info = passthroughMap.get(schemaId);
        const def = definitions.get(schemaId);

        const rawInputs = Array.isArray(schema.inputs) ? schema.inputs.filter(isPlainObject) : [];
        const rawOutputs = Array.isArray(schema.outputs) ? schema.outputs.filter(isPlainObject) : [];

        let passthrough = null;
        if (info) {
            passthrough = rawOutputs.map((out) => {
                const outId = normalizeInt(out.id, 0);
                return [outId, info.getInput(outId)];
            });
            passthroughCount += 1;
        }

        const entry = { shape, passthrough };
        if (def) {
            const inputDefaults = [];
            for (const inp of rawInputs) {
                const inId = normalizeInt(inp.id, 0);
                const type = def.inputDefaults.get(inId);
                const fact = extractSupportedPortTypeFact(inId, type);
                if (!fact) continue;
                inputDefaults.push(fact);
            }
            const outputDefaults = [];
            for (const out of rawOutputs) {
                const outId = normalizeInt(out.id, 0);
                const type = def.outputDefaults.get(outId);
                const fact = extractSupportedPortTypeFact(outId, type);
                if (!fact) continue;
                outputDefaults.push(fact);
            }
            if (inputDefaults.length > 0) entry.inputDefaults = inputDefaults;
            if (outputDefaults.length > 0) entry.outputDefaults = outputDefaults;
        }

        schemas[schemaId] = entry;
    }

    return {
        formatVersion: FORMAT_VERSION,
        generator: GENERATOR_ID,
        schemaCount: sortedIds.length,
        passthroughCount,
        schemas,
    };
}

function stripBom(text) {
    return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
}

function writeJsonAtomic(targetPath, obj) {
    const resolved = path.resolve(targetPath);
    fs.mkdirSync(path.dirname(resolved), { recursive: true });
    const tmp = `${resolved}.tmp.${process.pid}`;
    fs.writeFileSync(tmp, `${JSON.stringify(obj)}\n`, 'utf8');
    fs.renameSync(tmp, resolved);
}

function checkManifestMatches(existingPath, generated) {
    const raw = JSON.parse(stripBom(fs.readFileSync(existingPath, 'utf8')));
    const existing = isPlainObject(raw) && !raw.schemas && isPlainObject(raw.runSemantics)
        ? raw.runSemantics
        : raw;

    const expectedStr = JSON.stringify(generated);
    const actualStr = JSON.stringify(existing);
    if (expectedStr !== actualStr) {
        const existingSchemas = isPlainObject(existing?.schemas) ? existing.schemas : {};
        const diffs = [];
        const allIds = new Set([
            ...Object.keys(generated.schemas),
            ...Object.keys(existingSchemas),
        ]);
        for (const id of [...allIds].sort()) {
            const a = JSON.stringify(existingSchemas[id] ?? null);
            const b = JSON.stringify(generated.schemas[id] ?? null);
            if (a !== b) {
                diffs.push(`  - ${id}: existing=${a} expected=${b}`);
                if (diffs.length >= 20) {
                    diffs.push('  ... (truncated)');
                    break;
                }
            }
        }
        throw new Error(
            `Run semantics manifest mismatch against ${existingPath}`
                + (diffs.length > 0 ? `:\n${diffs.join('\n')}` : ' (top-level metadata differs).')
        );
    }
}

function main() {
    let args;
    try {
        args = parseArgs(process.argv.slice(2));
    } catch (error) {
        process.stderr.write(`${error.message}\n`);
        printUsage(process.stderr);
        process.exit(2);
    }

    if (args.help) {
        printUsage(process.stdout);
        process.exit(0);
    }
    if (!args.input) {
        process.stderr.write('Missing required --input <catalog.json> argument.\n');
        printUsage(process.stderr);
        process.exit(2);
    }

    const catalogJson = JSON.parse(stripBom(fs.readFileSync(args.input, 'utf8')));
    const manifest = extractRunSemantics(catalogJson, {
        repoRoot: args.repoRoot ?? undefined,
        nodeModules: args.nodeModules ?? undefined,
    });

    if (args.check) {
        checkManifestMatches(args.check, manifest);
    }
    if (args.output) {
        writeJsonAtomic(args.output, manifest);
    }
    if (args.embedInto) {
        const embedded = { ...catalogJson, runSemantics: manifest };
        writeJsonAtomic(args.embedInto, embedded);
    }
    if (!args.output && !args.embedInto && !args.check) {
        process.stdout.write(`${JSON.stringify(manifest)}\n`);
    }
}

module.exports = {
    FORMAT_VERSION,
    GENERATOR_ID,
    buildPassthroughShape,
    canonicalizeJson,
    computePassthroughShapeHash,
    extractRunSemantics,
};

if (require.main === module) {
    try {
        main();
    } catch (error) {
        process.stderr.write(`${error && error.stack ? error.stack : String(error)}\n`);
        process.exit(1);
    }
}
