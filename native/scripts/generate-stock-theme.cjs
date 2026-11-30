const { createHash } = require('node:crypto');
const { readFileSync, writeFileSync } = require('node:fs');
const { join, resolve } = require('node:path');

// node native/scripts/generate-stock-theme.cjs <shipped renderer index.css> [stock node_modules]
const root = resolve(__dirname, '../..');
const [cssPath, modulePath = join(root, 'node_modules')] = process.argv.slice(2);
if (!cssPath) throw new Error('Specify the released chaiNNer renderer index.css.');
const modules = resolve(modulePath);
const postcss = require(join(modules, 'postcss'));
const chakraModule = join(modules, '@chakra-ui/theme');
const { theme: chakra } = require(chakraModule);
const { version: chakraVersion } = require(join(chakraModule, 'package.json'));
const css = readFileSync(cssPath, 'utf8');
const sheet = postcss.parse(css, { from: cssPath });

const shades = [0, 100, 200, 300, 400, 500, 600, 700, 750, 800, 900];
const fields = [
    ...shades.map((n) => ['shade_' + String(n).padStart(3, '0'), '--theme-' + n]),
    ...[
        'bg_800', 'bg_700', 'bg_600', 'fg_000', 'fg_300',
        'window_bg', 'header_bg', 'chain_editor_bg', 'node_selector_bg', 'selector_node_bg', 'selector_icon',
        'node_bg_color', 'node_border_color', 'node_disable_bg', 'node_disable_fg', 'node_icon_color',
        'node_valid_bg', 'node_valid_fg', 'node_invalid_bg', 'node_invalid_fg', 'node_timer_bg', 'node_timer_fg',
        'connection_color', 'minimap_bg', 'minimap_node', 'minimap_mask_fill', 'minimap_mask_stroke',
        'controls_bg', 'controls_bg_hover', 'pane_icon',
    ].map((member) => [member, '--' + member.replaceAll('_', '-')]),
];
const chakraProperties = new Map([
    ['--chakra-colors-red-500', chakra.colors.red[500]],
    ['--chakra-colors-red-600', chakra.colors.red[600]],
]);
const inheritingFields = new Set(['shade_400', 'selector_icon', 'node_disable_fg']);

function rootThemeSelector(selector) {
    const normalized = selector.trim().replaceAll(/['"]/g, '');
    if (!/^:root(?:\[data-(?:custom-)?theme=[\w-]+\])*$/.test(normalized)) return null;
    const attrs = [...normalized.matchAll(/\[(data-(?:custom-)?theme)=([\w-]+)\]/g)];
    const byName = new Map(attrs.map(([, name, value]) => [name, value]));
    return {
        id: byName.get('data-custom-theme'),
        mode: byName.get('data-theme'),
        specificity: attrs.length,
    };
}

// The released palette declarations target the document root. The custom theme
// and Chakra mode attributes can both match; resolve aliases after the cascade.
const rules = sheet.nodes.filter((node) => node.type === 'rule').map((rule) => ({
    selectors: rule.selectors.map(rootThemeSelector).filter(Boolean),
    properties: rule.nodes.filter((node) => node.type === 'decl' && node.prop.startsWith('--')),
})).filter((rule) => rule.selectors.length > 0 && rule.properties.length > 0);
const themeIds = new Set(rules.flatMap((rule) => rule.selectors.flatMap(({ id }) => id ? [id] : [])));

function paletteProperties(id, mode) {
    const result = new Map();
    for (const { selectors, properties } of rules) {
        const matching = selectors.filter((s) => (!s.id || s.id === id) && (!s.mode || s.mode === mode));
        if (matching.length === 0) continue;
        const specificity = Math.max(...matching.map((s) => s.specificity));
        for (const decl of properties) {
            const important = Boolean(decl.important);
            const prior = result.get(decl.prop);
            if (prior && (prior.important !== important ? prior.important : prior.specificity > specificity)) {
                continue;
            }
            result.set(decl.prop, { value: decl.value.trim(), important, specificity });
        }
    }
    return result;
}

function resolveProperty(name, properties, active = new Set()) {
    if (active.has(name)) throw new Error('Circular stock color variable ' + name);
    const value = properties.get(name)?.value ?? chakraProperties.get(name);
    if (!value) return undefined;
    const alias = /^var\(\s*(--[\w-]+)\s*\)$/.exec(value);
    if (!alias) return value;
    active.add(name);
    const resolved = resolveProperty(alias[1], properties, active);
    active.delete(name);
    return resolved;
}

function cppColor(value) {
    const named = { white: '#ffffff', black: '#000000' };
    const hex = /^#([\da-f]{3}|[\da-f]{6})$/i.exec(named[value] ?? value);
    if (hex) {
        const digits = hex[1].toLowerCase();
        const full = digits.length === 3 ? digits.replace(/./g, (x) => x + x) : digits;
        return 'rgb(0x' + full + ')';
    }
    const rgba = /^rgba\(\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d*\.?\d+)\s*\)$/.exec(value);
    if (rgba) {
        const components = rgba.slice(1, 4).map(Number);
        const alpha = Number(rgba[4]);
        if (components.every((n) => n <= 255) && alpha <= 1) {
            const full = components.map((n) => n.toString(16).padStart(2, '0')).join('');
            return 'rgb(0x' + full + ', ' + (Number.isInteger(alpha) ? alpha + '.0' : alpha) + 'f)';
        }
    }
    throw new Error('Unsupported released color: ' + value);
}

function resolvePalette(id, mode) {
    const properties = paletteProperties(id, mode);
    return fields.map(([member, token]) => {
        const value = resolveProperty(token, properties);
        if (value !== undefined) return cppColor(value);
        if (mode === 'dark' && inheritingFields.has(member)) return 'std::nullopt';
        throw new Error('Missing ' + token + ' for ' + id + ' (' + mode + ')');
    });
}

const palettes = [];
const rows = [];
for (const id of themeIds) {
    const mode = id.split('-')[1]; // The attribute set by SettingsContext.tsx.
    if (!['dark', 'light', 'system'].includes(mode)) throw new Error('Unknown stock theme mode for ' + id);
    for (const variant of mode === 'system' ? ['dark', 'light'] : [mode]) {
        const colors = resolvePalette(id, variant);
        const key = colors.join(',');
        let palette = palettes.find((p) => p.key === key);
        if (!palette) {
            const name = 'kStock' + (id + (mode === 'system' ? '-' + variant : ''))
                .split('-').map((word) => word[0].toUpperCase() + word.slice(1)).join('') + 'Colors';
            palette = { name, key, colors };
            palettes.push(palette);
        }
        rows.push({ id, light: variant === 'light', palette });
    }
}

const defaultDark = rows.find(({ id, light }) => id === 'default-dark' && !light);
if (!defaultDark || !themeIds.has('default-light') || !themeIds.has('default-system')) {
    throw new Error('The released stylesheet must provide the default dark, light and system themes.');
}
const inheritedDark = chakra.semanticTokens.colors['chakra-body-text']._dark;
if (inheritedDark !== 'whiteAlpha.900') throw new Error('Review the released Chakra body text fallback.');
const output = [
    '// Generated by native/scripts/generate-stock-theme.cjs from the released renderer index.css.',
    '// index.css SHA-256 ' + createHash('sha256').update(css).digest('hex'),
    '// External color tokens from @chakra-ui/theme ' + chakraVersion + '.',
    '',
    'constexpr std::array kStockThemeFields{',
    ...fields.map(([name]) => '    &ThemePalette::' + name + ','),
    '};',
    'using StockThemeColors = std::array<std::optional<RgbaColor>, kStockThemeFields.size()>;',
    '',
];
for (const { name, colors } of palettes) {
    output.push('constexpr StockThemeColors ' + name + '{');
    for (let i = 0; i < colors.length; i += 4) {
        output.push('    ' + colors.slice(i, i + 4).join(', ') + ',');
    }
    output.push('};', '');
}
output.push(
    'constexpr auto& kStockFallbackColors = ' + defaultDark.palette.name + ';',
    'constexpr auto kStockInheritedDarkInk = ' + cppColor(chakra.colors.whiteAlpha[900]) + ';',
    '',
    'struct StockThemeColorSet {',
    '    std::string_view id;',
    '    bool is_light;',
    '    const StockThemeColors* colors;',
    '};',
    'constexpr StockThemeColorSet kStockThemeColorSets[]{',
    ...rows.map(({ id, light, palette }) => '    {"' + id + '", ' + light + ', &' + palette.name + '},'),
    '};',
    '',
);
writeFileSync(join(root, 'native/app/src/core/stock_theme_palette.inc'), output.join('\n'), 'utf8');
