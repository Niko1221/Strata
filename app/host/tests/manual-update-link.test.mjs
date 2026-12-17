import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { build } from 'esbuild';
import { checkComponentUpdates, checkUpdates } from '../server/updates.mjs';

const releaseUrl = 'https://github.com/zapabob/Strata/releases/latest';
const report = { engine: { status: 'current', installed: { version: '0.9.0' } }, control: { status: 'current', installed: '0.7.0' }, app: { status: 'current' } };
const control = { version: '0.7.0', updateCheck: async () => report };

test('missing signed feed exposes a manual fork page without inventing an available update', async () => {
  const result = await checkComponentUpdates({ control: { ...control, updateCheck: async () => { throw new Error('Feed not found'); } }, appVersion: '0.9.0' });
  assert.equal(result.strata.releaseUrl, releaseUrl);
  assert.equal(result.strata.status, 'error');
  assert.equal(result.strata.canInstall, false);
  assert.equal(result.strata.latestVersion, undefined);
});

test('failed signed app check offers manual download; working signed updates keep their original path', async () => {
  const missing = await checkComponentUpdates({ control, appVersion: '0.9.0', appUpdater: { check: async () => { throw new Error('latest.json not found'); } } });
  assert.equal(missing.strata.releaseUrl, releaseUrl);
  assert.equal(missing.strata.status, 'error');
  assert.equal(missing.strata.canInstall, false);
  const signed = await checkComponentUpdates({ control, appVersion: '0.9.0', appUpdater: { check: async () => ({ available: true, version: '0.9.1' }) } });
  assert.equal(signed.strata.releaseUrl, undefined);
  assert.equal(signed.strata.status, 'available');
  assert.equal(signed.strata.latestVersion, '0.9.1');
  assert.equal(signed.strata.canInstall, true);
});

test('a read-only release service failure also retains a known manual page', async () => {
  const result = await checkUpdates({ appVersion: '0.9.0', engineVersion: '0.9.0' }, async () => { throw new Error('Offline'); });
  assert.equal(result.strata.releaseUrl, releaseUrl);
  assert.equal(result.strata.status, 'error');
  assert.equal(result.strata.canInstall, false);
});

// Render the real component in memory with inert boundaries; no browser, host or model process.
const component = fileURLToPath(new URL('../src/components/SettingsUpdates.tsx', import.meta.url));
const compiled = await build({ entryPoints: [component], bundle: true, format: 'cjs', platform: 'node', write: false, logLevel: 'silent', external: ['react', 'react/jsx-runtime'], plugins: [{
  name: 'inert-settings-boundaries',
  setup(build) {
    build.onResolve({ filter: /^\./ }, args => args.importer === component ? { path: 'settings-fixture', namespace: 'fixture' } : null);
    build.onLoad({ filter: /.*/, namespace: 'fixture' }, () => ({ contents: `
      import {createElement} from 'react';
      export const localeTag=()=> 'en-GB', tr=x=>x;
      export const Btn=({children,disabled})=>createElement('button',{disabled},children);
      export const Icon=()=>null, Dialog=()=>null, NativeProgress=()=>null, EngineUpdateDialog=()=>null;
      export const api={get:()=>{throw Error('Unexpected network call')}};
      export const useStore=selector=>selector({setup:{app:{version:'0.9.0'}},engine:{engine:{version:'0.9.0'}}});
      export const useNative=()=>globalThis.__manualUpdateFixture.native;
      export const nativeAction=()=>{throw Error('Unexpected install action')};
      export const startSeamlessUpdate=()=>{throw Error('Unexpected install action')};
      export const plainFailureText=text=>({message:String(text)});
      export const currentUpdateFailure=()=>undefined, updateFinishedAfter=()=>undefined, jobErrorText=()=>'';
      export const appVersionLabel=(a,b)=>a??b, releaseVersionBadge=x=>x, shownEngineVersion=()=> '0.9.0';
      export const useInstalledVersions=()=>({}), useLastUpdateCheck=()=>globalThis.__manualUpdateFixture.result;
      export const fetchUpdateCheck=()=>{throw Error('Unexpected network call')}, publishUpdateCheck=()=>{};
    ` }));
  },
}] });
const mod = { exports: {} };
new Function('require', 'module', 'exports', compiled.outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
function render(strata, available = true) {
  globalThis.__manualUpdateFixture = { native: { available, jobs: [], instances: [], capabilities: { componentUpdates: true }, installed: { engine: { version: '0.9.0' }, models: [] } }, result: { checkedAt: '2026-12-02T00:00:00Z', strata, engine: { status: 'current', message: 'Current' } } };
  try { return renderToStaticMarkup(createElement(mod.exports.SettingsUpdates)); }
  finally { delete globalThis.__manualUpdateFixture; }
}

test('Settings renders an actionable manual link on failure without an available-version claim', () => {
  const html = render({ status: 'error', message: 'Signed update unavailable', canInstall: false, releaseUrl });
  assert.match(html, /href="https:\/\/github\.com\/zapabob\/Strata\/releases\/latest"/);
  assert.match(html, /rel="noopener noreferrer"/);
  assert.match(html, /Open the release page to update this installation/);
  assert.doesNotMatch(html, /Update available/);
});

test('Settings preserves the signed update button and avoids duplicate existing manual links', () => {
  const signed = render({ status: 'available', message: 'New signed app', canInstall: true, latestVersion: '0.9.1' });
  assert.match(signed, /<button[^>]*>Update available<\/button>/);
  assert.doesNotMatch(signed, /href=/);
  const manual = render({ status: 'available', message: 'New release', canInstall: false, releaseUrl }, false);
  assert.equal((manual.match(/href=/g) ?? []).length, 1);
});
