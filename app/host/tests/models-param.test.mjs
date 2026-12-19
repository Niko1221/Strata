// #7014: a picker row opens Models on that version (#/models/<id>), not on whatever the page last had.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const built = await build({ entryPoints: [here('../src/lib/models-param.ts')], bundle: true, write: false, platform: 'node', format: 'esm' });
const { versionForParam } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

const families = [{ family: 'qwen', sizes: [{ id: 'iq3_s' }, { id: 'iq3_xxs' }] }, { family: 'qwen4-35b-a3b', sizes: [{ id: 'qwen4-35b-a3b-compact' }, { id: 'qwen4-35b-a3b-ud-q4_k_xl' }] }];

test('a version id names its family and itself; an unknown or empty parameter names nothing', () => {
  assert.deepEqual(versionForParam(families, 'qwen4-35b-a3b-ud-q4_k_xl'), { family: 'qwen4-35b-a3b', id: 'qwen4-35b-a3b-ud-q4_k_xl' });
  assert.deepEqual(versionForParam(families, 'iq3_s'), { family: 'qwen', id: 'iq3_s' });
  for (const none of [null, undefined, '', '  ', 'nope', 'IQ3_S']) assert.equal(versionForParam(families, none), null, String(none));
  assert.equal(versionForParam([], 'iq3_s'), null);
});

test('#10210: a custom version never reaches Control with the base model alone: no installed row stops the Load, and the prepare route names the run id', () => {
  const page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  // the custom version is in the list but its installed row is not (a refresh in between): nothing starts, the person is told, no official download is planned
  assert.match(page, /await perform\(async \(\) => \{ if \(selectedSize\.custom === true && !installed\)\s*throw new Error\("This custom model is not in the installed list right now/);
  // the prepare route follows the SELECTED version, not only the installed row, and always carries the version's own run id
  assert.match(page, /const prepareValues = installed\?\.custom === true \|\| selectedSize\.custom === true \? \{ \.\.\.downloadValues, customModelId: selectedSize\.id \} : downloadValues;/);
  // every other install/plan the page makes from downloadValues is for an official version
  const uses = [...page.matchAll(/downloadValues/g)].length;
  assert.ok(uses >= 4, 'the page still builds its values in one place');
});

test('the picker row passes the model, and the Models page applies it once per link', () => {
  const picker = readFileSync(here('../src/components/ChatModelPicker.tsx'), 'utf8'), page = readFileSync(here('../src/components/NativeModels.tsx'), 'utf8');
  assert.match(picker, /setOpen\(false\); go\('models', m\.model\); \}\}><span><strong>\{tr\(pickerNativeName\(m\)\)\}/);
  assert.match(page, /const wanted = location\.route === 'models' \? versionForParam\(families, location\.param\) : null;/);
  assert.match(page, /if \(!wanted \|\| openedFor\.current === wanted\.id\) return;/);
  assert.match(page, /setFamily\(wanted\.family\); setSize\(wanted\.id\);/);
});


test('a cold Models link wins over the default and preserves a later manual version', {skip: !process.env.STRATA_TEST_CHROME}, async t => {
  const vite = await createViteServer({root: here('..'), server: {middlewareMode: true, hmr: false, proxy: {}}, logLevel: 'error'});
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({executablePath: process.env.STRATA_TEST_CHROME, headless: true});
  t.after(() => browser.close());
  const page = await browser.newPage();
  page.setDefaultTimeout(10000);
  page.setDefaultNavigationTimeout(45000);
  const family = 'qwen4-35b-a3b';
  const sizes = ['Compact', 'Balanced'].map(model => ({id: `${family}-${model.toLowerCase()}`, model, about: '', download_gb: 10, installed: true}));
  const native = {
    available: true, jobs: [], instances: [],
    catalog: {families: [{family, title: 'Qwen4-35B-A3B', sizes}], contexts: [131072], recommendation: {family, model: 'Compact'}},
    installed: {models: sizes.map(size => ({model: size.id, model_name: size.id, ready: true}))},
  };
  let catalogComplete = true;
  await page.route('**/api/**', route => {
    if (new URL(route.request().url()).pathname !== '/api/native') return route.fulfill({json: {}});
    const families = catalogComplete ? native.catalog.families : [{...native.catalog.families[0], sizes: sizes.slice(0, 1)}];
    return route.fulfill({json: {...native, catalog: {...native.catalog, families}}});
  });
  const link = `http://127.0.0.1:${server.address().port}/tests/fixtures/models-param.html#/models/${sizes[1].id}`;
  await page.goto(link);
  const version = page.getByRole('button', {name: 'Model version', exact: true});
  const current = name => version.filter({hasText: name}).waitFor();
  await current('Balanced');
  await version.click();
  await page.getByRole('menuitemradio', {name: /^Compact/}).click();
  await current('Compact');
  const refresh = page.waitForResponse(response => response.url().endsWith('/api/native?refresh=1'));
  await page.getByRole('button', {name: 'Refresh models'}).click();
  await refresh;
  await current('Compact');

  // The target may arrive as a new version of an existing family after the first catalog response.
  catalogComplete = false;
  await page.reload();
  await current('Compact');
  catalogComplete = true;
  await page.getByRole('button', {name: 'Refresh models'}).click();
  await current('Balanced');
});
