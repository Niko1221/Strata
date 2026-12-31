/**
 * A chat on a model of this computer starts no helper on an online model, unless the person allows it in Settings -> Tools
 * (plugins/strata-models.mjs). Judged at the request to the model: by name, by workflow and through a helper that is already there.
 * The real-Harness tests need STRATA_HARNESS_DIR and skip loudly without it. A scripted server with a key stands in for the online model.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { build } from 'esbuild';
import { NOTE, PRIVATE, notes, rig, settings, skip, sleep, until } from './helpers/paid-rig.mjs';
import { TurnProjector } from '../server/agent/events.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { apply } from '../server/agent/plugins/strata-models.mjs';

/** Ends a wait that would never end; it holds no process open. */
const limit = () => new Promise(r => setTimeout(r, 60_000).unref());
const byName = { description: 'Second opinion', prompt: `SCRIPT:echo ${PRIVATE}`, model: 'Cloud Large' };
/** An own helper first, then one on the online model. */
const byWorkflow = { script: `const own = await agent('SCRIPT:echo OWN-ANSWER'); return { own, cloud: await agent(${JSON.stringify(`SCRIPT:echo ${PRIVATE}`)}, { provider: 'api-paid', model: 'cloud-model' }) }`, meta: { name: 'review', description: 'second opinion' } };
const PAID_CHAT = { choice: { connectionId: 'paid', modelId: 'cloud-model' } };

test('a chat on the own model: a helper on an online model is refused in every mode, with the way on', { skip }, async t => {
  const r = await rig(t);
  for (const mode of ['manual', 'plan', 'bypass']) {
    const { frames } = await r.turn(`name-${mode}`, 'subagent', byName, { mode });
    assert.match(r.read(), /without naming a model/, `${mode}: the model reads what to do instead`);
    assert.match(r.read(), /Settings → Tools/, `${mode}: and where the person can allow it`);
    const note = frames.filter(f => f.noteReason === NOTE);
    assert.equal(note.length, 1, `${mode}: one line for the person`);
    assert.deepEqual(note[0].values, ['Cloud Large']);
    assert.equal(frames.at(-1).type, 'done');
  }
  await r.turn('list', 'list_subagent_models', {});
  assert.match(r.read(), /Local Scripted/);
  assert.match(r.read(), /not offered/, 'the list says that online models are left out');
  assert.doesNotMatch(r.read(), /cloud-model/, 'and offers none of them');
  // The way on works: no model named, the helper runs on the model of the chat.
  await r.turn('own', 'subagent', { description: 'Own', prompt: 'SCRIPT:echo own-helper' });
  assert.ok(await until(() => r.local.requests.some(q => q.directive === 'echo')), 'the helper ran here');
  // A chat on an own server that has a key saved (LM Studio) is a chat on an own model too.
  const choice = { connectionId: 'lm', modelId: 'qwen-own' };
  const { frames } = await r.turn('lm', 'subagent', byName, { mode: 'manual', choice });
  assert.match(r.read(r.lm), /without naming a model/);
  assert.equal(frames.filter(f => f.noteReason === NOTE).length, 1);
  await r.turn('lm', 'subagent', { description: 'Own', prompt: 'SCRIPT:echo own-helper' }, { choice });
  assert.ok(await until(() => r.lm.requests.some(q => q.directive === 'echo')), 'its helper runs on the model of the chat');
  await sleep(800);
  assert.equal(r.online.requests.length, 0, 'the online model got nothing');
});

test('a workflow and a message to an older helper do not go around it', { skip }, async t => {
  const r = await rig(t);
  for (const mode of ['manual', 'bypass']) {
    const { frames } = await r.turn(`flow-${mode}`, 'workflow', byWorkflow, { mode });
    assert.match(r.read(), /without naming a model/, `${mode}: ${r.read().slice(0, 300)}`);
    assert.match(r.read(), /completed[^]*OWN-ANSWER[^]*null/, `${mode}: the answer of the own helper stays`);
    assert.equal(frames.filter(f => f.noteReason === NOTE).length, 1, mode);
  }
  assert.equal(r.online.requests.length, 0, 'no workflow reached the online model');
  // The chat runs on the online model: its helper does too, as before. Then the person takes the own model for this chat.
  const first = await r.turn('switched', 'subagent', { description: 'Helper', prompt: 'SCRIPT:echo hi' }, PAID_CHAT);
  const helper = first.frames.filter(f => f.type === 'agent').at(-1)?.agent?.id;
  assert.ok(helper, 'the chat on the online model has its helper');
  assert.ok(await until(() => r.online.requests.some(q => q.directive === 'echo')), 'and it ran there');
  await sleep(500);
  const before = r.online.requests.length;
  const { frames } = await r.turn('switched', 'send_message', { agent_id: helper, message: `SCRIPT:echo ${PRIVATE}` });
  const heard = r.local.requests.filter(q => q.lastRole === 'user' && /failed before it finished/.test(q.raw)).at(-1);
  assert.match(heard?.raw ?? '', /without naming a model/, 'the model reads why, not only that the helper failed');
  assert.equal(frames.filter(f => f.noteReason === NOTE).length, 1, 'and so does the person');
  assert.match(frames.filter(f => f.type === 'agent').at(-1).agent.description, /Cloud Large was not used for this, .* Helpers on online models\.$/, 'the row of the helper says it too, to the end');
  await sleep(1500);
  assert.equal(r.online.requests.filter(q => q.raw.includes(PRIVATE)).length, 0, 'the private text stayed here');
  assert.equal(r.online.requests.length, before);
});

test('allowed in Settings: the same helper runs, from the next message on; switched off, a working helper gets nothing more', { skip }, async t => {
  const r = await rig(t, {}, 300);
  await r.turn('a', 'subagent', byName);
  assert.equal(r.online.requests.length, 0);
  r.tools.update({ paidHelpers: true });
  const { frames } = await r.turn('a', 'subagent', byName);
  assert.ok(await until(() => r.online.requests.some(q => q.raw.includes(PRIVATE))), 'the helper reached the online model');
  assert.equal(frames.filter(f => f.noteReason === NOTE).length, 0);
  // Off in the middle of a turn.
  const first = r.leaks();
  const turn = r.turn('a', 'subagent', { ...byName, description: 'Long', prompt: `SCRIPT:distinctreads ${PRIVATE}` });
  assert.ok(await until(() => r.leaks() >= first + 2), 'it was allowed and works');
  r.tools.update({ paidHelpers: false });
  const before = r.leaks(), done = await Promise.race([turn, limit()]);
  assert.ok(r.leaks() <= before + 1, `${before} requests before, ${r.leaks()} after`);   // one may have been on its way
  assert.equal(done?.frames.filter(f => f.noteReason === NOTE).length, 1, 'and the person reads why');
  // The same for a helper of a workflow.
  r.tools.update({ paidHelpers: true });
  const second = r.leaks(), flow = r.turn('b', 'workflow', { script: `return { cloud: await agent('SCRIPT:distinctreads ${PRIVATE}', { provider: 'api-paid', model: 'cloud-model' }) }`, meta: { name: 'long', description: 'second opinion' } });
  assert.ok(await until(() => r.leaks() >= second + 2), 'it was allowed and works');
  r.tools.update({ paidHelpers: false });
  const sent = r.leaks(), ended = await Promise.race([flow, limit()]);
  assert.ok(r.leaks() <= sent + 1, `${sent} requests before, ${r.leaks()} after`);
  assert.match(r.read(), /null[^]*Nothing was sent to the online model Cloud Large/, 'the model reads why it is null');
  assert.deepEqual(notes(ended?.frames ?? []), ['Cloud Large'], 'and so does the person');
});

test('a yes that was taken back stays so while the settings file cannot be read, also for a helper of a workflow that a helper started', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-paid-')), settingsFile = join(dir, 'custom-tools.json'), on = new Map(); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const session = (id, parentSession, provider, model) => [id, { id, header: parentSession ? { origin: 'subagent', parentSession } : {}, log: [{ type: 'request/header' }], requestHeader: () => ({ config: { provider, model } }) }];
  const all = new Map([session('chat', null, 'local', 'own'), session('helper', 'chat', 'paid', 'm1'), session('below', 'helper', 'paid', 'm1')]);
  apply({ sessions: { get: id => all.get(id) }, systemPrompt: { variable() {} }, on: (name, fn) => { if (!on.has(name)) on.set(name, fn); }, get: () => undefined, inject() {}, tools: { get: () => undefined, list: () => [] } },
    { routes: [{ provider: 'local', model: 'own', name: 'Own', local: true }, { provider: 'paid', model: 'm1', name: 'Paid One', online: true }], paidHelpers: true, settings: settingsFile });
  const sent = text => { writeFileSync(settingsFile, text); return ['helper', 'below'].map(id => { try { return on.get('llm/stream')({ sessionId: id, provider: 'paid', model: 'm1' }, () => true); } catch (e) { assert.match(e.message, /Nothing was sent to the online model/); return false; } }); };
  assert.deepEqual(['', '{"paidHelpers":true}', '{"paidHelpers":false}', '', '{"paidHelpers":true}', ''].map(sent), [[true, true], [true, true], [false, false], [false, false], [true, true], [true, true]]);
});

test('the switch is off at first, is saved, and reaches a running agent', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-paid-'));
  try {
    const tools = settings(dir), sign = () => buildProfile({ local: [], connections: [], tools: tools.profileView() }).toolsSignature, off = sign();
    assert.equal(tools.view().paidHelpers, false);
    assert.equal(tools.update({ paidHelpers: 'yes' }).paidHelpers, false, 'only a real on or off counts');
    assert.equal(tools.update({ paidHelpers: true }).paidHelpers, true);
    assert.equal(tools.update({ webWithoutAsking: true }).paidHelpers, true, 'other changes keep it');
    tools.update({ webWithoutAsking: false });
    assert.notEqual(sign(), off, 'the agent starts again with the new choice');
    tools.update({ paidHelpers: false });
    assert.equal(sign(), off);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('what counts as online: not a server of the own network without a key, but one with a key or a cloud model behind it', () => {
  const route = (more, model = 'm') => {
    const p = buildProfile({ local: [], connections: [{ id: 'c', name: 'C', baseUrl: 'http://127.0.0.1:1234/v1', protocol: 'openai-chat', models: [{ id: model, name: 'M' }], ...more }] });
    return JSON.parse(p.patch.slice(p.patch.indexOf('['))).flatMap(x => x.insert ?? []).find(x => x.id === 'strata-models').config.routes[0];
  };
  const online = (...a) => route(...a).online === true, near = (...a) => route(...a).near === true;
  assert.equal(online({}), false, 'LM Studio on this computer');
  assert.equal(online({ baseUrl: 'http://192.168.1.20:8080/v1' }), false, 'a computer in the house');
  assert.equal(online({ apiKey: 'k' }), true, 'a forwarder with a key can lead anywhere');
  assert.equal(online({}, 'gpt-oss:120b-cloud'), true, 'Ollama sends its cloud models on');
  assert.equal(online({ baseUrl: 'https://openrouter.ai/api/v1' }), true);
  for (const host of ['nas:8080', 'my-pc.fritz.box', '[fd00::5]:8080', '[fe80::1]', 'server.home.arpa', '0.0.0.0:8080']) assert.equal(online({ baseUrl: `http://${host}/v1` }), false, host);
  // A chat on it: an own model, unless a cloud model or an address in the internet is behind it.
  assert.equal(near({ apiKey: 'lm-studio' }), true);
  assert.equal(near({ apiKey: 'k' }, 'gpt-oss:120b-cloud'), false);
  assert.equal(near({ apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1' }), false);
});

test('the line to the person: the name as it is, and only when a helper was refused', () => {
  const said = 'Nothing was sent to the online model Größe "XL" \\ v2. Beta. This chat runs on the person\'s own model, so its helpers do too.';
  const names = (event, tool) => {
    const turn = new TurnProjector({ startedAt: 0 });
    if (tool) turn.consume({ type: 'event', event: { seq: 1, time: 1, type: 'tool/call', data: { callId: 'x', name: tool, arguments: '{}' } } });
    return notes(turn.consume({ type: 'event', event: { seq: 2, time: 2, ...event } }));
  };
  const text = (...parts) => parts.map(t => ({ type: 'text', text: t })), result = (tool, isError, ...parts) => names({ type: 'tool/result', data: { message: { toolCallId: 'x', isError, content: text(...parts) } } }, tool);
  const user = (kind, ...parts) => names({ type: 'user/message', data: { role: 'user', source: { kind }, content: text(...parts) } });
  assert.deepEqual(result('subagent', true, `Error: ${said}`), ['Größe "XL" \\ v2. Beta']);
  assert.deepEqual(result('workflow', false, 'workflow "review" completed', `\n${said}`), ['Größe "XL" \\ v2. Beta']);
  assert.deepEqual(result('job_output', false, `workflow "review" completed\n[status: completed]\n${said}\n\n(Omitted 701 bytes. Full formatted result stored at: x.txt. Use read.)`), ['Größe "XL" \\ v2. Beta'], 'one text, shortened');
  assert.deepEqual(user('tool-jobs', 'background job workflow-1 finished.', `\n${said}`), ['Größe "XL" \\ v2. Beta']);
  assert.deepEqual(result('pwsh', false, said), [], 'a command that prints it');
  assert.deepEqual(result('job_output', false, `${said}\n[status: completed, exit code 0]`), [], 'the same in the background');
  assert.deepEqual(user('subagent-settled', 'Background subagent failed', `\n${said}`), ['Größe "XL" \\ v2. Beta']);
  assert.deepEqual(user('user', `What does this mean: "${said}"?`), []);
  assert.deepEqual(user('user', said), [], 'the person quotes it');
  assert.deepEqual(result('read', false, `12: ${said}`), [], 'a file that holds it');
});

test('the page shows one switch, right after Helper assistants, with the saved choice', async () => {
  const root = resolve(import.meta.dirname, '..'), require = createRequire(join(root, 'package.json'));
  const own = { './ui': "const R=require('react'),box=({label,hint,children})=>R.createElement('p',null,label,hint,children);exports.Field=box;exports.Btn=box;exports.Icon=exports.Select=exports.Dialog=exports.ErrorNotice=()=>null;", '../lib/store': 'exports.pushToast=()=>{};', '../lib/client': 'exports.api={};', '../lib/settings-drafts': 'exports.useSettingsDraft=()=>()=>{};' };
  const load = async file => { const out = await build({ entryPoints: [join(root, file)], bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', external: ['react', 'react-dom', 'react/jsx-runtime'], loader: { '.json': 'json', '.css': 'empty' },
    plugins: [{ name: 'own', setup(b) {
      b.onResolve({ filter: /^(\.\/ui|\.\.\/lib\/(store|client|settings-drafts))$/ }, a => ({ path: a.path, namespace: 'own' }));
      b.onLoad({ filter: /.*/, namespace: 'own' }, a => ({ contents: own[a.path], loader: 'js' }));
    } }] });
  const mod = { exports: {} }; new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require); return mod.exports; };
  const { SettingsTools } = await load('src/components/SettingsTools.tsx'), { searchSettings, editorDestinations } = await load('src/lib/settings-search.ts');
  const React = require('react'), { renderToStaticMarkup } = require('react-dom/server');
  const dir = mkdtempSync(join(tmpdir(), 'strata-paid-'));
  try {
    const tools = settings(dir), page = () => renderToStaticMarkup(React.createElement(SettingsTools, { preview: tools.view() }));
    const checked = html => /data-settings-target="paidHelpers" aria-checked="(\w+)"/.exec(html)?.[1];
    assert.equal(checked(page()), 'false');
    assert.match(page(), /tool-helpers"(?:(?!data-settings-target).)*Helpers on online models/);
    tools.update({ paidHelpers: true });
    assert.equal(checked(page()), 'true');
    assert.equal(page().split('data-settings-target="paidHelpers"').length, 2);
    const [found] = searchSettings('helpers on online', editorDestinations);
    assert.ok(page().includes(`data-settings-target="${found.target}"`) && found.panel === 'Tools' && found.label === 'Helpers on online models', 'the search of Settings leads to it');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('the words of the switch and of the refusal exist in all ten languages', () => {
  const file = lang => JSON.parse(readFileSync(new URL(`../src/locales/tools-${lang}.json`, import.meta.url), 'utf8'));
  const en = file('en'), code = readFileSync(new URL('../src/components/SettingsTools.tsx', import.meta.url), 'utf8') + readFileSync(new URL('../server/agent/events.mjs', import.meta.url), 'utf8');
  const keys = Object.keys(en).filter(k => k.startsWith('tlpaid'));
  assert.equal(keys.length, 3);
  for (const k of keys) {
    assert.ok(code.includes(en[k]), `${k} is the text in the program`);
    for (const lang of ['de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh']) {
      const text = file(lang)[k];
      assert.ok(text && text !== en[k], `${lang} ${k}`);
      assert.equal(text.includes('{0}'), en[k].includes('{0}'), `${lang} ${k}`);
    }
  }
});
