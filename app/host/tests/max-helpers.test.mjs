// Settings > Helpers & subagents > Helpers at once: how many helpers one chat may have at once. Automatic (the default) lets the engine's
// request slots decide; 2, 4, 8 or 16 cap it. The choice reaches maxActiveSubagents in the profile, so a change restarts the assistant.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildProfile, MIN_LOCAL_HELPERS, DEFAULT_API_HELPERS } from '../server/agent/profile.mjs';
import { MAX_HELPER_COUNTS, maxHelpersCap } from '../server/agent/children.mjs';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const load = async name => {
  const { transform } = await import('esbuild');
  const { code } = await transform(src(name), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
};
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const capOf = profile => {
  const m = /"maxActiveSubagents": (\d+)/u.exec(profile.patch);
  return m ? Number(m[1]) : null;
};

test('the choices are 2, 4, 8 and 16 helpers, on the host and on the page alike; anything else is Automatic', async () => {
  assert.deepEqual([...MAX_HELPER_COUNTS], [2, 4, 8, 16]);
  for (const n of MAX_HELPER_COUNTS) { assert.equal(maxHelpersCap(n), n); assert.equal(maxHelpersCap(String(n)), n); }
  for (const v of [undefined, null, '', 0, 1, 3, 5, 7, 15, 17, 'auto', true, false, {}, [], NaN, -2]) assert.equal(maxHelpersCap(v), null, String(v));
  const { MAX_HELPER_COUNTS: page, validMaxHelpers } = await load('lib/max-helpers.ts');
  assert.deepEqual([...page], [...MAX_HELPER_COUNTS], 'the page offers what the host accepts');
  for (const n of page) assert.equal(validMaxHelpers(n), n);
  assert.equal(validMaxHelpers(null), null); assert.equal(validMaxHelpers(3), null);
});

test('Automatic keeps the engine-derived limit byte-identical; a chosen number replaces it', () => {
  // A local model with eight request slots: Automatic gives max(slots, floor) = 8.
  const local8 = [{ id: 'a', modelId: 'm', baseUrl: 'http://x', context: 32768, slots: 8 }];
  const auto = buildProfile({ local: local8, connections: [] });
  assert.equal(capOf(auto), Math.max(8, MIN_LOCAL_HELPERS), 'Automatic: at least the engine slots and the local floor');
  assert.equal(buildProfile({ local: local8, connections: [], maxHelpers: null }).patch, auto.patch, 'null is exactly Automatic: the default path is unchanged');

  // A chosen number wins over the derived value, both lower and higher.
  assert.equal(capOf(buildProfile({ local: local8, connections: [], maxHelpers: 2 })), 2, 'a lower cap replaces the derived limit');
  assert.equal(capOf(buildProfile({ local: [{ id: 'a', modelId: 'm', baseUrl: 'http://x', context: 32768, slots: 1 }], connections: [], maxHelpers: 16 })), 16, 'a higher cap replaces the local floor');

  // An API-only setup (no engine slots): Automatic is the Harness default; a cap still applies.
  const api = buildProfile({ local: [], connections: [] });
  assert.equal(capOf(api), DEFAULT_API_HELPERS, 'Automatic on an API model: the default limit');
  assert.equal(capOf(buildProfile({ local: [], connections: [], maxHelpers: 4 })), 4);
});

test('the helper count is in the restart signature, so a change reaches the next message', () => {
  const local8 = [{ id: 'a', modelId: 'm', baseUrl: 'http://x', context: 32768, slots: 8 }];
  const two = buildProfile({ local: local8, connections: [], maxHelpers: 2 });
  const four = buildProfile({ local: local8, connections: [], maxHelpers: 4 });
  assert.notEqual(two.toolsSignature, four.toolsSignature, 'a different helper count restarts the assistant');
  const auto = buildProfile({ local: local8, connections: [] });
  assert.equal(auto.toolsSignature, buildProfile({ local: local8, connections: [], maxHelpers: null }).toolsSignature, 'Automatic and null agree');
});

test('the page: Settings has the row, the component offers the choices, the host has the endpoint and reads it', () => {
  const settings = src('screens/Settings.tsx');
  assert.ok(settings.includes("{ section: 'Helpers & subagents', label: 'Helpers at once'"), 'the row is in Helpers & subagents');
  assert.ok(settings.includes('control: <MaxHelpersSetting />'));
  const comp = src('components/MaxHelpersSetting.tsx');
  assert.ok(comp.includes("{ value: 'auto', label: 'Automatic' }, { value: '2', label: '2' }, { value: '4', label: '4' }, { value: '8', label: '8' }, { value: '16', label: '16' }"));
  const index = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(index, /maxHelpers: \(\) => maxHelpersCap\(store\.get\(\)\.agentChat\?\.maxHelpers\)/);
  assert.match(index, /path === '\/api\/agent\/max-helpers' && method === 'POST'/);
  assert.match(readFileSync(new URL('../server/store.mjs', import.meta.url), 'utf8'), /agentChat: \{ thresholdRatio: null, headroomFraction: null, helperLimitMin: null, maxHelpers: null, helperModel: null \}/);
});

test('the texts are in the catalog in all ten languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  assert.equal(cat.en.s9235, 'Helpers at once');
  for (const l of LANGS) {
    for (const id of ['s9235', 's9236']) assert.ok(typeof cat[l][id] === 'string' && cat[l][id].trim(), `${l}: ${id}`);
  }
  // French typography: no straight apostrophe, and no plain space before ; : ? ! or inside « » (the rule french-typography-all.test.mjs uses).
  const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/u;
  for (const id of ['s9235', 's9236']) {
    const v = cat.fr[id];
    assert.equal(v.includes("'"), false, `French ${id}: straight apostrophe`);
    assert.equal(PLAIN.test(v), false, `French ${id}: plain space before punctuation or inside quotes`);
  }
});