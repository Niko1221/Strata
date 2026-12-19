// Settings-free Monitor card: the helpers running right now across every chat. collectActiveHelpers gathers them (pure, testable without a
// Harness); the host names each one's chat; the page shows a card that stops asking when the page is hidden.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { collectActiveHelpers } from '../server/agent/agent-bridge.mjs';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];

const child = (id, status, done = false) => ({ done, cp: { agent: () => ({ id, name: `Helper ${id}`, status, durationMs: 1500, tokens: 42 }) } });
const chat = (...children) => ({ turn: { children: new Map(children.map(c => [c.cp.agent().id, c])) } });

test('collectActiveHelpers lists the helpers running across every chat and leaves finished ones out', () => {
  const chats = new Map([
    ['chat-a', chat(child('h1', 'working'), child('h2', 'queued'))],
    ['chat-b', chat(child('h3', 'working'))],
  ]);
  const rows = collectActiveHelpers(chats);
  assert.equal(rows.length, 3, 'two in one chat, one in another');
  assert.deepEqual(rows.map(r => r.chatId).sort(), ['chat-a', 'chat-a', 'chat-b']);
  for (const r of rows) {
    assert.equal(r.id.startsWith('h'), true);
    assert.ok(['working', 'queued'].includes(r.status));
    assert.equal(r.durationMs, 1500);
    assert.equal(r.tokens, 42);
  }
});

test('a finished helper is left out; a chat with no turn or no children contributes nothing', () => {
  const chats = new Map([
    ['chat-a', chat(child('done-one', 'completed', true), child('live', 'working'))],
    ['chat-b', {}],                       // no turn at all
    ['chat-c', { turn: { children: new Map() } }],  // a turn with no helpers
  ]);
  const rows = collectActiveHelpers(chats);
  assert.equal(rows.length, 1, 'only the live helper remains');
  assert.equal(rows[0].id, 'live');
  assert.equal(rows[0].chatId, 'chat-a');
});

test('an empty or missing structure returns no rows', () => {
  assert.deepEqual(collectActiveHelpers(new Map()), []);
});

test('the bridge exposes allHelpers and the host endpoint names each helper’s chat', () => {
  const bridge = readFileSync(new URL('../server/agent/agent-bridge.mjs', import.meta.url), 'utf8');
  assert.match(bridge, /function allHelpers\(\) \{\s*return collectActiveHelpers\(chats\);\s*\}/);
  assert.ok(bridge.includes('helperState, allHelpers,'), 'allHelpers is on the returned bridge');
  const index = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.match(index, /path === '\/api\/agent\/helpers' && method === 'GET'/);
  assert.match(index, /chatStore\.list\(\)\.map\(c => \[c\.id, c\.title\]\)/, 'the endpoint joins chat titles');
  assert.match(index, /chatTitle: titles\.get\(h\.chatId\)/, 'each row carries its chat title');
});

test('the page: a Monitor card that polls the host and stops when the page is hidden', () => {
  const comp = src('components/MonitorHelpers.tsx');
  assert.ok(comp.includes("'/api/agent/helpers'"), 'it asks the host');
  assert.ok(comp.includes('document.visibilityState === \'hidden\''), 'it pauses while hidden');
  assert.ok(comp.includes('setInterval(ask, 5000)'), 'it refreshes every 5 s');
  assert.ok(comp.includes('tr("No helpers are running.")'), 'an empty state in words');
  const monitor = src('screens/Monitor.tsx');
  assert.ok(monitor.includes("import { MonitorHelpers } from '../components/MonitorHelpers';"), 'Monitor imports the card');
  assert.ok(monitor.includes('<MonitorHelpers />'), 'Monitor renders the card');
});

test('the texts are in the catalog in all ten languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  assert.equal(cat.en.s9239, 'Helpers');
  assert.equal(cat.en.s9240, 'No helpers are running.');
  for (const l of LANGS) for (const id of ['s9239', 's9240']) assert.ok(typeof cat[l][id] === 'string' && cat[l][id].trim(), `${l}: ${id}`);
  const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/u;
  for (const id of ['s9239', 's9240']) {
    assert.equal(cat.fr[id].includes("'"), false, `French ${id}: straight apostrophe`);
    assert.equal(PLAIN.test(cat.fr[id]), false, `French ${id}: spacing`);
  }
});