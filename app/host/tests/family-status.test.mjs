import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');
const virtual = {
  './ui': 'export const Icon = () => null; export const IconBtn = () => null;',
  './FloatingMenu': 'export const FloatingMenu = ({ children }) => children;',
  './ModelLogo': 'export const ModelLogo = () => null;',
};
const stubs = {
  name: 'stubs',
  setup(b) {
    b.onResolve({ filter: /^\.\/(ui|FloatingMenu|ModelLogo)$/ }, a => ({ path: a.path, namespace: 'stub' }));
    b.onResolve({ filter: /\.css$/ }, a => ({ path: a.path, namespace: 'css-stub' }));
    b.onLoad({ filter: /.*/, namespace: 'stub' }, a => ({ contents: virtual[a.path], loader: 'js' }));
    b.onLoad({ filter: /.*/, namespace: 'css-stub' }, () => ({ contents: '', loader: 'js' }));
  },
};

async function loadComponent(entry) {
  const out = await build({
    entryPoints: [resolve(root, entry)],
    bundle: true,
    write: false,
    platform: 'node',
    format: 'cjs',
    jsx: 'automatic',
    plugins: [stubs],
    external: ['react', 'react-dom', 'react/jsx-runtime'],
    loader: { '.json': 'json' },
  });
  const require = createRequire(resolve(root, 'package.json'));
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require);
  return { mod: mod.exports, require };
}

const { mod: familyMod, require } = await loadComponent('src/components/FamilySwitch.tsx');
const { mod: versionMod } = await loadComponent('src/components/VersionPicker.tsx');
const { renderToStaticMarkup } = require('react-dom/server');
const React = require('react');
const { FamilySwitch, FamilyMenuList, familyStatus } = familyMod;
const { VersionPicker } = versionMod;

const makeFam = (family, title, sizes = [{ id: `${family}-s1`, model: 'S1', sourceFamily: family }]) => ({
  family,
  title,
  about: '',
  experimental: false,
  images: true,
  sizes,
});

const makeVer = (id, model, sourceFamily, extra = {}) => ({
  id,
  model,
  sourceFamily,
  edition: '',
  images: true,
  about: '',
  download_gb: 20,
  ram_needed_gb: 24,
  experts_gb: 18,
  on_this_pc: null,
  installed: false,
  ...extra,
});

test('familyStatus precedence: loaded > loading > downloaded > on-disk > null', () => {
  const fam = makeFam('m1', 'Model 1', [
    { id: 'v1', files_on_disk: true },
    { id: 'v2', files_on_disk: false },
  ]);
  assert.equal(familyStatus(fam, { loaded: new Set(['v2']), loading: new Set(['v1']), downloaded: new Set(['v1']) }), 'loaded');
  assert.equal(familyStatus(fam, { loading: new Set(['v2']), downloaded: new Set(['v1']) }), 'loading');
  assert.equal(familyStatus(fam, { downloaded: new Set(['v2']) }), 'downloaded');
  assert.equal(familyStatus(fam, {}), 'on-disk');
  assert.equal(familyStatus(makeFam('m2', 'Model 2', [{ id: 'v3' }]), {}), null);
});

test('FamilyMenuList highlights loaded, loading, downloaded, and on-disk families while preserving order', () => {
  const shown = [
    makeFam('none', 'Alpha'),
    makeFam('disk', 'Beta', [{ id: 'disk-1', files_on_disk: true }]),
    makeFam('dl', 'Gamma'),
    makeFam('ld', 'Delta'),
    makeFam('run', 'Epsilon'),
  ];
  const html = renderToStaticMarkup(React.createElement(FamilyMenuList, {
    shown,
    missing: [],
    current: shown[4],
    downloaded: new Set(['dl-s1', 'ld-s1', 'run-s1']),
    loading: new Set(['ld-s1']),
    loaded: new Set(['run-s1']),
    onPick() {},
  }));

  const titles = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon'].map(name => html.indexOf(name));
  assert.deepEqual(titles, [...titles].sort((a, b) => a - b), 'catalog order is preserved');

  const buttons = html.match(/<button[\s\S]*?<\/button>/g) ?? [];
  assert.equal(buttons.length, 5);
  const byName = name => buttons.find(b => b.includes(name));

  const alphaBtn = byName('Alpha');
  assert.ok(!alphaBtn.includes('data-status='), 'undownloaded family has no data-status');
  assert.ok(!alphaBtn.includes('family-status'), 'undownloaded family has no status pill');

  const betaBtn = byName('Beta');
  assert.ok(betaBtn.includes('data-status="on-disk"'));
  assert.ok(betaBtn.includes('family-status--on-disk'));
  assert.ok(betaBtn.includes('On disk'));

  const gammaBtn = byName('Gamma');
  assert.ok(gammaBtn.includes('data-status="downloaded"'));
  assert.ok(gammaBtn.includes('family-status--downloaded'));
  assert.ok(gammaBtn.includes('Downloaded'));

  const deltaBtn = byName('Delta');
  assert.ok(deltaBtn.includes('data-status="loading"'));
  assert.ok(deltaBtn.includes('family-status--loading'));
  assert.ok(deltaBtn.includes('Loading'));

  const epsilonBtn = byName('Epsilon');
  assert.ok(epsilonBtn.includes('data-status="loaded"'));
  assert.ok(epsilonBtn.includes('family-status--loaded'));
  assert.ok(epsilonBtn.includes('Loaded'));
  assert.ok(epsilonBtn.includes('aria-checked="true"'));
  assert.ok(epsilonBtn.includes('family-menu__meta'));
});

test('FamilySwitch trigger reflects selected family status', () => {
  const families = [makeFam('q4', 'Qwen4-35B-A3B')];

  const loadedHtml = renderToStaticMarkup(React.createElement(FamilySwitch, {
    families,
    selected: 'q4',
    downloaded: new Set(['q4-s1']),
    loaded: new Set(['q4-s1']),
    onPick() {},
  }));
  assert.ok(loadedHtml.includes('data-status="loaded"'));
  assert.ok(loadedHtml.includes('family-status--loaded'));
  assert.ok(loadedHtml.includes('Loaded'));

  const dlHtml = renderToStaticMarkup(React.createElement(FamilySwitch, {
    families,
    selected: 'q4',
    downloaded: new Set(['q4-s1']),
    onPick() {},
  }));
  assert.ok(dlHtml.includes('data-status="downloaded"'));
  assert.ok(dlHtml.includes('family-status--downloaded'));
  assert.ok(dlHtml.includes('Downloaded'));

  const plainHtml = renderToStaticMarkup(React.createElement(FamilySwitch, {
    families,
    selected: 'q4',
    onPick() {},
  }));
  assert.ok(!plainHtml.includes('data-status='));
  assert.ok(!plainHtml.includes('family-status'));
});

test('VersionPicker trigger shows Loaded, Loading, and Downloaded badges cleanly', () => {
  const versions = [
    makeVer('v-run', 'Compact', 'qwen4-35b-a3b'),
    makeVer('v-load', 'Balanced', 'qwen4-35b-a3b'),
    makeVer('v-dl', 'Ultra', 'qwen4-35b-a3b'),
  ];
  const baseProps = {
    versions,
    hardware: { ram_gb: 64, vram_gb: 24 },
    downloaded: new Set(['v-run', 'v-load', 'v-dl']),
    loaded: new Set(['v-run']),
    loading: new Set(['v-load']),
    onSelect() {},
    onOwnGguf() {},
  };

  const runHtml = renderToStaticMarkup(React.createElement(VersionPicker, { ...baseProps, selectedId: 'v-run' }));
  assert.ok(runHtml.includes('version-tag--loaded'));
  assert.ok(runHtml.includes('Loaded'));
  assert.ok(!runHtml.includes('Downloaded'));

  const loadHtml = renderToStaticMarkup(React.createElement(VersionPicker, { ...baseProps, selectedId: 'v-load' }));
  assert.ok(loadHtml.includes('version-tag--loading'));
  assert.ok(loadHtml.includes('Loading'));
  assert.ok(!loadHtml.includes('Downloaded'));

  const dlHtml = renderToStaticMarkup(React.createElement(VersionPicker, { ...baseProps, selectedId: 'v-dl' }));
  assert.ok(dlHtml.includes('version-tag--have'));
  assert.ok(dlHtml.includes('Downloaded'));
});
