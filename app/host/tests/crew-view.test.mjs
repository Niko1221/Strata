// Crew view: an opt-in compact list of helpers (name · current work · status) in the subagents popover and the
// Monitor card. Off by default; the existing detailed rows are unchanged while it is off. The host's helper
// payload gains additive fields (runningTool, tps, lastStep, todos) so the Monitor can name the current work.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build, transform } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { clipStep, collectActiveHelpers } from '../server/agent/agent-bridge.mjs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const root = resolve(import.meta.dirname, '..');
const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const PREFS_KEY = 'strata.prefs.v2';

async function loadTs(name) {
  const { code } = await transform(src(name), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}

let storeCopies = 0;
/** A fresh copy of the store, reading the given localStorage first (the store reads its prefs at import). */
async function loadStore(seed = {}) {
  const memory = new Map(Object.entries(seed));
  globalThis.window ??= globalThis;
  globalThis.document = {
    addEventListener() {}, visibilityState: 'visible',
    querySelector: () => null, querySelectorAll: () => [],
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
  };
  globalThis.localStorage = { getItem: k => memory.get(k) ?? null, setItem: (k, v) => void memory.set(k, v), removeItem: k => void memory.delete(k) };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js',
        contents: `export class ApiError extends Error {}
          const reject = async () => { throw new Error('offline'); };
          export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
          export function onEvent() { return () => {}; }
          export async function streamPost() {}`,
      }));
    },
  };
  const result = await build({
    entryPoints: [here('../src/lib/store.ts')],
    bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins: [mockClient],
  });
  const salted = `${result.outputFiles[0].text}\n/* strata-crew-store ${++storeCopies} */\n`;
  const store = await import(`data:text/javascript;base64,${Buffer.from(salted).toString('base64')}`);
  return { store, memory };
}

test('crewView is opt-in: off by default, saved by its setter, and read back after a restart', async () => {
  const { store, memory } = await loadStore();
  assert.equal(store.getState().crewView, false, 'a fresh install keeps the detailed helper rows');
  store.setCrewView(true);
  assert.equal(store.getState().crewView, true);
  assert.equal(JSON.parse(memory.get(PREFS_KEY)).crewView, true, 'the choice is saved with the other preferences');
  store.setCrewView(false);
  assert.equal(store.getState().crewView, false);
  assert.equal(JSON.parse(memory.get(PREFS_KEY)).crewView, false);

  const saved = { [PREFS_KEY]: JSON.stringify({ crewView: true }), 'strata.sessions.v1': memory.get('strata.sessions.v1') };
  const again = await loadStore(saved);
  assert.equal(again.store.getState().crewView, true, 'after a restart the choice is still on');
  const bad = await loadStore({ [PREFS_KEY]: JSON.stringify({ crewView: 'yes' }) });
  assert.equal(bad.store.getState().crewView, false, 'only a stored true turns it on');
});

test('Settings puts the Crew view toggle under Helpers & subagents, wired to the stored preference', () => {
  const settings = src('screens/Settings.tsx');
  assert.match(settings, /import \{[^}]*\bsetCrewView\b[^}]*\} from '\.\.\/lib\/store'/);
  assert.match(settings, /section: 'Helpers & subagents', label: 'Crew view'/);
  assert.ok(settings.includes('aria-checked={prefs.crewView}'), 'the switch follows the stored preference');
  assert.ok(settings.includes('aria-label={tr("Crew view")}'));
  assert.ok(settings.includes('onClick={() => setCrewView(!prefs.crewView)}'), 'clicking it flips the preference');
});

test('the popover and Monitor card branch on crewView, and only the popover row is a button', () => {
  const toolbar = src('components/ChatToolbar.tsx');
  assert.ok(toolbar.includes('const crewView = useStore(s => s.crewView);'));
  assert.match(toolbar, /const renderHelper = \(a: SessionAgent\) => crewView\s*\? <CrewRow key=\{a\.id\} agent=\{a\} now=\{now\} onClick=\{\(\) => setOpenHelperId\(a\.id\)\} \/>\s*: <SubagentRow/,
    'with Crew view on the popover lists compact CrewRow buttons that open the work dialog, and otherwise keeps SubagentRow');
  assert.equal(toolbar.includes('crewView\n          ? <>{count}'), false, 'the popover summary stays one expression');
  assert.equal(toolbar.split('{count}{tr(" working · ")}').length - 1, 1, 'the summary is written once, not duplicated per view');

  const monitor = src('components/MonitorHelpers.tsx');
  assert.ok(monitor.includes('const crewView = useStore(s => s.crewView);'));
  assert.match(monitor, /: crewView\s*\? <div className="stack">\s*\{helpers\.map\(h => <CrewRow/, 'with Crew view on the Monitor card lists the helpers as crew rows');
  assert.ok(monitor.includes('monitor-helper-row'), 'with Crew view off the existing rows stay');
  assert.equal(monitor.includes('role="list"'), false);
  assert.equal(monitor.includes('as any'), false, 'the status is narrowed without a blanket cast');
  assert.ok(monitor.includes('lastStep: h.lastStep ?? null'));

  const css = src('styles/app.css');
  assert.match(css, /\.crew-row \{/);
  assert.match(css, /button\.crew-row:hover \{ background: var\(--st-surface-2\); \}/, 'only the clickable popover row has a hover state');
  assert.equal(/^\.crew-row:hover/m.test(css), false, 'the Monitor row must not look clickable');
  for (const state of ['working', 'completed', 'failed', 'queued', 'cancelled'])
    assert.ok(css.includes(`.crew-row[data-status='${state}'] .crew-row__dot`), `dot colour for ${state}`);
});

test('CrewRow renders the work and status, as a button with a click handler and as plain text without one', async () => {
  const entry = [
    "import React from 'react';",
    "import { renderToStaticMarkup } from 'react-dom/server';",
    "import { CrewRow } from './src/components/CrewRow.tsx';",
    'export const html = props => renderToStaticMarkup(React.createElement(CrewRow, props));',
  ].join('\n');
  const stubs = {
    '../lib/i18n': "export const tr = value => value;",
    '../lib/chat-metrics': "export const elapsed = ms => `${Math.round(Math.max(0, ms) / 1000)}s`;",
  };
  const bundle = await build({
    stdin: { contents: entry, resolveDir: root, loader: 'ts' },
    bundle: true, write: false, platform: 'node', format: 'esm', jsx: 'automatic',
    external: ['react', 'react-dom', 'react-dom/server', 'react/jsx-runtime'],
    plugins: [{ name: 'stub', setup(b) {
      b.onResolve({ filter: /^(\.\.\/lib\/i18n|\.\.\/lib\/chat-metrics)$/ }, args => ({ path: args.path, namespace: 'test-stub' }));
      b.onLoad({ filter: /.*/, namespace: 'test-stub' }, args => ({ contents: stubs[args.path], loader: 'js' }));
    } }],
  });
  const dir = mkdtempSync(resolve(root, 'node_modules', '.crew-row-'));
  const file = resolve(dir, 'bundle.mjs');
  writeFileSync(file, bundle.outputFiles[0].text);
  test.after(() => rmSync(dir, { recursive: true, force: true }));
  const { html } = await import(`file://${file.replaceAll('\\', '/')}`);

  const agent = {
    id: 'h1', name: 'Builder', description: 'Read the config', status: 'working', durationMs: 1500,
    updatedAt: 1000, steps: [{ verb: 'Read', target: 'build.yml' }], runningTool: true,
  };
  const clickable = html({ agent, now: 2000, onClick: () => {} });
  assert.match(clickable, /^<button type="button" class="crew-row" data-status="working"/);
  assert.ok(clickable.includes('Builder'));
  assert.ok(clickable.includes('Read build.yml'), 'names the newest step as the current work');
  assert.ok(clickable.includes('In progress'));
  assert.ok(clickable.includes('3s'), 'counts the live time since the last frame while working');

  const plain = html({ agent, now: 2000 });
  assert.match(plain, /^<div class="crew-row" data-status="working"/);
  assert.equal(plain.includes('<button'), false, 'without a handler it is not an inert button');
  assert.ok(plain.includes('Read build.yml'));

  const queued = html({ agent: { ...agent, status: 'queued', description: 'Waiting for its turn. Fix tests', steps: [] }, now: 2000 });
  assert.ok(queued.includes('Fix tests'), 'a queued helper shows its task');
  assert.equal(queued.includes('Waiting for its turn'), false, 'the repeated waiting text is not shown beside the Queued status');
  assert.ok(queued.includes('Queued'));

  const done = html({ agent: { ...agent, status: 'completed', steps: [], description: 'Finished.' }, now: 2000 });
  assert.ok(done.includes('Completed'));
  assert.equal(done.includes('crew-row__work'), false, 'a finished helper shows no current-work line');
});

test('crewWork picks the work to show: newest step words, step action, in-progress to-do, working, or the queued task', async () => {
  const { crewWork } = await loadTs('lib/crew-work.ts');
  const base = { description: 'Task', status: 'working' };
  assert.deepEqual(crewWork({ ...base, steps: [{ said: 'Inspecting the tests' }] }), { kind: 'said', text: 'Inspecting the tests' });
  assert.deepEqual(crewWork({ ...base, steps: [{ verb: 'Read', target: 'build.yml' }] }), { kind: 'step', verb: 'Read', target: 'build.yml' });
  assert.deepEqual(crewWork({ ...base, steps: [{ verb: '', target: 'build.yml' }] }), { kind: 'step', verb: '', target: 'build.yml' });
  assert.deepEqual(
    crewWork({ ...base, steps: [{ verb: 'Read', target: 'old' }, { verb: 'Edit', target: 'new' }] }),
    { kind: 'step', verb: 'Edit', target: 'new' },
    'the newest step wins',
  );
  assert.deepEqual(
    crewWork({ ...base, lastStep: { said: 'Latest' }, steps: [{ verb: 'Read', target: 'old' }] }),
    { kind: 'said', text: 'Latest' },
    'the Monitor passes the host-clipped newest step as lastStep, which wins over the stored steps',
  );
  assert.deepEqual(crewWork({ ...base, todos: [{ content: 'Done', status: 'completed' }, { content: 'Run tests', status: 'in_progress' }] }), { kind: 'todo', text: 'Run tests' });
  assert.deepEqual(crewWork({ ...base, runningTool: true }), { kind: 'working' });
  assert.equal(crewWork(base), null, 'a working helper with nothing to name has no work line');
  assert.equal(crewWork({ ...base, steps: [{}], todos: [{ content: '  ', status: 'in_progress' }], runningTool: false }), null);

  assert.deepEqual(crewWork({ status: 'queued', description: '  Fix the tests  ' }), { kind: 'description', text: 'Fix the tests' });
  assert.deepEqual(
    crewWork({ status: 'queued', description: 'Waiting for its turn. Fix the tests' }),
    { kind: 'description', text: 'Fix the tests' },
    'the host waiting prefix is dropped because the status already says Queued',
  );
  assert.equal(crewWork({ status: 'queued', description: 'Waiting for its turn.' }), null);
  assert.equal(crewWork({ status: 'queued', description: '  ' }), null);
  for (const status of ['completed', 'failed', 'cancelled'])
    assert.equal(crewWork({ ...base, status, steps: [{ verb: 'Read', target: 'build.yml' }] }), null, `${status} has no current work`);
});

test('collectActiveHelpers adds the crew fields without changing the existing row shape', () => {
  const helper = (id, extra = {}) => ({
    id, name: `Helper ${id}`, status: 'working', durationMs: 1500, tokens: 42, ...extra,
  });
  const child = a => ({ done: false, cp: { agent: () => a } });
  const chat = (...agents) => ({ turn: { children: new Map(agents.map(a => [a.id, child(a)])) } });
  const chats = new Map([
    ['chat-a', chat(
      helper('h1', {
        runningTool: true, tps: 12.5,
        steps: [{ verb: 'Read', target: 'build.yml' }, { verb: 'Edit', target: 'server.mjs' }],
        todos: [{ content: 'Run tests', status: 'in_progress' }],
      }),
      helper('h2', { status: 'queued' }),
    )],
  ]);
  const rows = collectActiveHelpers(chats);
  assert.equal(rows.length, 2);
  const h1 = rows.find(r => r.id === 'h1');
  assert.equal(h1.chatId, 'chat-a');
  assert.equal(h1.durationMs, 1500);
  assert.equal(h1.tokens, 42);
  assert.equal(h1.runningTool, true);
  assert.equal(h1.tps, 12.5);
  assert.deepEqual(h1.lastStep, { verb: 'Edit', target: 'server.mjs' });
  assert.deepEqual(h1.todos, [{ content: 'Run tests', status: 'in_progress' }]);

  const h2 = rows.find(r => r.id === 'h2');
  assert.equal(h2.runningTool, false);
  assert.equal(h2.tps, undefined);
  assert.equal(h2.lastStep, null);
  assert.equal(h2.todos, undefined);
});

test('clipStep keeps a short step to its meaningful fields and returns null when there is nothing to say', () => {
  assert.equal(clipStep(null), null);
  assert.equal(clipStep(undefined), null);
  assert.equal(clipStep({ verb: ' ', target: '' }), null);
  assert.deepEqual(clipStep({ verb: '  Read  ', target: ' build.yml ', extra: 'ignored' }), { verb: 'Read', target: 'build.yml' });
  assert.deepEqual(clipStep({ said: '  I found the bug  ', verb: 'Read' }), { verb: 'Read', said: 'I found the bug' });
  const long = clipStep({ verb: 'v'.repeat(80), target: 't'.repeat(400), said: 's'.repeat(400) });
  assert.equal(long.verb.length, 40);
  assert.equal(long.target.length, 160);
  assert.equal(long.said.length, 160);
});

test('the two new strings are in all ten catalogs at the same place, with clean French typography', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  assert.equal(cat.en.s9251, 'Crew view');
  assert.equal(cat.en.s9252, 'Shows a compact list of helpers with their current work and status in the subagents popover and Monitor card.');
  const order = Object.keys(cat.en);
  for (const l of LANGS) {
    for (const id of ['s9251', 's9252']) {
      assert.equal(typeof cat[l][id], 'string', `${l}: ${id}`);
      assert.ok(cat[l][id].trim(), `${l}: ${id} is not empty`);
    }
    assert.deepEqual(Object.keys(cat[l]), order, `${l}: the same keys in the same order`);
    assert.deepEqual(Object.keys(cat[l]).slice(-2), ['s9251', 's9252'], `${l}: appended at the end`);
  }
  const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/u;
  for (const id of ['s9251', 's9252']) {
    assert.equal(cat.fr[id].includes("'"), false, `French ${id}: straight apostrophe`);
    assert.equal(PLAIN.test(cat.fr[id]), false, `French ${id}: spacing`);
  }
  assert.equal(cat.fr.s9251, 'Vue d’équipe');
});
