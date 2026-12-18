// Settings > Helpers & subagents > Default helper model: the model a helper starts on when no model is named. Automatic (the default) keeps
// the chat's own model; a choice names one local instance or one saved API model and reaches the strata-models plugin as defaultHelper.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildProfile } from '../server/agent/profile.mjs';
import { helperModelChoice } from '../server/agent/children.mjs';
import { subagentArgs } from '../server/agent/plugins/strata-models.mjs';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const load = async name => {
  const { transform } = await import('esbuild');
  const { code } = await transform(src(name), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
};
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const local = [{ id: 'inst-1', label: 'Local model', baseUrl: 'http://x', modelId: 'local-model', context: 32768 }];
const defaultHelperOf = profile => {
  const m = /"defaultHelper": \{\s*"provider": "([^"]+)",\s*"model": "([^"]+)"/u.exec(profile.patch);
  return m ? { provider: m[1], model: m[2] } : null;
};

test('a choice names one local instance or one saved API model; anything else is Automatic', () => {
  assert.deepEqual(helperModelChoice({ instanceId: 'inst-1' }), { instanceId: 'inst-1' });
  assert.deepEqual(helperModelChoice({ connectionId: 'c1', modelId: 'm1' }), { connectionId: 'c1', modelId: 'm1' });
  for (const v of [undefined, null, '', 0, true, {}, [], 'inst-1', { instanceId: '' }, { connectionId: 'c1' }, { connectionId: '', modelId: 'm1' }, { foo: 1 }]) {
    assert.equal(helperModelChoice(v), null, JSON.stringify(v));
  }
});

test('the choice reaches the plugin as defaultHelper; a stale one is dropped; Automatic adds none', () => {
  const auto = buildProfile({ local, connections: [] });
  assert.equal(defaultHelperOf(auto), null, 'Automatic names no default');
  assert.equal(buildProfile({ local, connections: [], helperModel: null }).patch, auto.patch, 'null is exactly Automatic: the default path is unchanged');

  const localChoice = buildProfile({ local, connections: [], helperModel: { instanceId: 'inst-1' } });
  assert.deepEqual(defaultHelperOf(localChoice), { provider: 'strata-local', model: 'local-model' }, 'a local instance resolves to its route');

  // A choice whose model is gone resolves to nothing rather than pointing at a missing route.
  const stale = buildProfile({ local, connections: [], helperModel: { instanceId: 'gone' } });
  assert.equal(defaultHelperOf(stale), null, 'a removed model leaves no default');
});

test('an API model choice resolves to its connection route', () => {
  const connections = [{ id: 'conn-1', name: 'OpenRouter', protocol: 'openai-chat', baseUrl: 'http://y/v1', apiKey: 'k', models: [{ id: 'deepseek-v3', name: 'DeepSeek V3' }] }];
  const p = buildProfile({ local: [], connections, helperModel: { connectionId: 'conn-1', modelId: 'deepseek-v3' } });
  const dh = defaultHelperOf(p);
  assert.ok(dh && dh.model === 'deepseek-v3', 'the API model is the default');
});

test('the plugin uses the default only when no model is named; a named model still wins', () => {
  const routes = [
    { provider: 'strata-local', model: 'local-model', name: 'Local model', connection: 'this computer', local: true },
    { provider: 'api-x', model: 'deepseek-v3', name: 'DeepSeek V3', connection: 'OpenRouter', local: false },
  ];
  const fallback = { provider: 'api-x', model: 'deepseek-v3' };
  const inherit = subagentArgs(routes, {}, fallback);
  assert.equal(inherit.ok, true); assert.equal(inherit.args.provider, 'api-x'); assert.equal(inherit.args.model, 'deepseek-v3', 'nothing named: the default is used');

  const named = subagentArgs(routes, { model: 'Local model' }, fallback);
  assert.equal(named.args.provider, 'strata-local', 'a named model wins over the default');

  const noDefault = subagentArgs(routes, {});
  assert.equal(noDefault.ok, true); assert.equal(noDefault.args.provider, undefined, 'no default: it inherits the chat model');

  const unmatched = subagentArgs(routes, { model: 'zzz-not-a-model' }, fallback);
  assert.equal(unmatched.ok, false, 'a model that fits nothing is still refused, the default does not rescue it');
});

test('the default helper model is in the restart signature, so a change reaches the next message', () => {
  const none = buildProfile({ local, connections: [] });
  const chosen = buildProfile({ local, connections: [], helperModel: { instanceId: 'inst-1' } });
  assert.notEqual(none.toolsSignature, chosen.toolsSignature, 'a different default restarts the assistant');
});

test('the page: Settings has the row, the component offers Automatic plus the models, the host has the endpoint and reads it', () => {
  const settings = src('screens/Settings.tsx');
  assert.ok(settings.includes("{ section: 'Helpers & subagents', label: 'Default helper model'"), 'the row is in Helpers & subagents');
  assert.ok(settings.includes('control: <HelperModelSetting />'));
  const comp = src('components/HelperModelSetting.tsx');
  assert.ok(comp.includes("{ value: 'inherit', label: 'Automatic' }"));
  const index = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(index, /helperModel: \(\) => helperModelChoice\(store\.get\(\)\.agentChat\?\.helperModel\)/);
  assert.match(index, /path === '\/api\/agent\/helper-model' && method === 'POST'/);
  assert.match(readFileSync(new URL('../server/store.mjs', import.meta.url), 'utf8'), /agentChat: \{ thresholdRatio: null, headroomFraction: null, helperLimitMin: null, maxHelpers: null, helperModel: null \}/);
});

test('the texts are in the catalog in all ten languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  assert.equal(cat.en.s9237, 'Default helper model');
  for (const l of LANGS) for (const id of ['s9237', 's9238']) assert.ok(typeof cat[l][id] === 'string' && cat[l][id].trim(), `${l}: ${id}`);
  const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/u;
  for (const id of ['s9237', 's9238']) {
    assert.equal(cat.fr[id].includes("'"), false, `French ${id}: straight apostrophe`);
    assert.equal(PLAIN.test(cat.fr[id]), false, `French ${id}: spacing`);
  }
});