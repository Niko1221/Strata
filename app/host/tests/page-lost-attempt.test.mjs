/**
 * The page's store against scripted frames of the host:
 *  - a broken connection: the lost half of an answer goes when the host sends the text without it (`replace`), and stays when no new attempt comes;
 *  - an agent that starts without the earlier work in its memory is told which files were written and which tools ran, by name only;
 *  - Time-skip with two versions: the other version is kept by putting the original back first, and a refusal names the files.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const CLIENT = `
export class ApiError extends Error { constructor(m, status, body) { super(m); this.status = status; this.body = body; } }
const page = () => globalThis.__page, reject = async () => { throw new Error('offline'); };
export const api = { get: async path => { if (path === '/api/chat/active') return { turns: [], woken: [] }; return page().get(path); }, post: async (path, body) => page().post?.(path, body) ?? {}, put: reject, patch: reject, del: reject, delete: reject };
export function onEvent() { return () => {}; }
export async function streamPost(path, body, onFrame) { return page().stream(body, onFrame); }`;
const bundle = (await build({
  stdin: { resolveDir: here('../src/lib'), contents: "export * from './store'; export { inWords } from './app-lines';" }, bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
  alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' },
  plugins: [{ name: 'mock-client', setup(b) {
    b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
    b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: CLIENT }));
  } }],
})).outputFiles[0].text;

async function open(t, page) {
  const dir = mkdtempSync(join(tmpdir(), 'page-lost-')), fake = installFakeHostFetch(createChatStore({ dir }));
  t.after(() => { fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  globalThis.window ??= globalThis;
  globalThis.document ??= { addEventListener() {}, querySelector: () => null, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
  const memory = new Map();
  globalThis.localStorage = { get length() { return memory.size; }, key: i => [...memory.keys()][i] ?? null, getItem: k => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: k => memory.delete(k) };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  globalThis.location ??= { hash: '' }; globalThis.history ??= { replaceState() {}, pushState() {} }; globalThis.addEventListener ??= () => {}; globalThis.dispatchEvent ??= () => true;
  globalThis.__page = { get: async () => { throw new Error('offline'); }, ...page };
  const store = await import('data:text/javascript;base64,' + Buffer.from(`${bundle}\n// ${Math.random()}`).toString('base64'));
  await store.loadChatsFromHost();
  store.newSession();
  t.after(() => store.flushSessions());
  return { store, chat: () => store.getState().sessions.find(s => s.id === store.getState().activeSession), reply: () => store.getState().sessions.find(s => s.id === store.getState().activeSession).messages.at(-1) };
}
const start = { type: 'start', model: 'm', contextMax: 8192, agent: true };
const done = { type: 'done', tokensIn: 1, tokensOut: 1, durationMs: 10, usageSource: 'reported' };
const group = { type: 'activity-group', id: 'g1', closed: true, line: 'Looked at 2 files', files: [] };

test('a lost half goes when the new attempt starts; what came before it stays, with its activity line', async t => {
  const { store, reply } = await open(t, { stream: async (_, frame) => {
    frame(start); frame({ type: 'delta', text: 'I look first. ' }); frame(group);
    frame({ type: 'reasoning', text: 'lost thought' }); frame({ type: 'delta', text: 'FIRST half because' });
    frame({ type: 'agent-tool-draft', draft: { id: 'd1', name: 'write', bytes: 10 } });
    frame({ type: 'status', phase: 'waiting', code: 'retrying', text: 'Trying again' });
    frame({ type: 'resync', replace: true, content: 'I look first. ', reasoning: '' });
    assert.equal(reply().content, 'I look first. ');
    assert.equal(reply().drafts, undefined);
    frame({ type: 'delta', text: 'SECOND whole answer.' }); frame(done);
  } });
  await store.sendMessage('what is it');
  assert.equal(reply().content, 'I look first. SECOND whole answer.');
  assert.deepEqual(reply().blocks.map(b => b.kind === 'text' ? b.text : b.id), ['I look first. ', 'g1', 'SECOND whole answer.']);
  assert.equal(reply().reasoning, undefined);
});

test('a lost half that is the start of the new answer is not doubled, also after a message into the running turn', async t => {
  const at = new Date().toISOString();
  const { store, chat, reply } = await open(t, { stream: async (_, frame) => {
    frame(start); frame({ type: 'delta', text: 'Part one. ' });
    frame({ type: 'agent-follow-up', message: { id: 'f1', text: 'and the floors', at } });
    frame({ type: 'delta', text: 'The pagoda has' });
    frame({ type: 'resync', replace: true, content: 'Part one. ', reasoning: '', followUps: [{ id: 'f1', text: 'and the floors', at, offset: 10, reasoningOffset: 0 }] });
    frame({ type: 'delta', text: 'The pagoda has seven floors.' }); frame(done);
  } });
  await store.sendMessage('tell me');
  assert.deepEqual(chat().messages.map(m => m.content), ['tell me', 'Part one. ', 'and the floors', 'The pagoda has seven floors.']);
  assert.equal(reply().error, undefined);
});

test('a page that comes back after a message into the running turn: each skill stands under the reply that used it, once', async t => {
  const at = new Date().toISOString(), skill = name => ({ name, description: 'd' }), used = (...names) => ({ type: 'skills-used', skills: names.map(skill) });
  const { store, chat } = await open(t, { stream: async (_, frame) => {
    const rows = () => chat().messages.filter(m => m.role === 'assistant').map(m => (m.skills ?? []).map(s => s.name));
    const followUp = { type: 'agent-follow-up', message: { id: 'f1', text: 'and the floors', at } };
    frame(start); frame(used('Weekly report')); frame({ type: 'delta', text: 'Part one. ' }); frame(followUp); frame({ type: 'delta', text: 'Part two' });
    // The frames of reattach() in agent-bridge.mjs, in their order.
    frame({ ...start, resumed: true, skills: [] });
    frame({ type: 'resync', content: 'Part one. Part two', reasoning: '', followUps: [{ id: 'f1', text: 'and the floors', at, offset: 10, reasoningOffset: 0 }] });
    frame(followUp); frame(used('Weekly report'));
    assert.deepEqual(rows(), [['Weekly report'], []]);
    frame(used('Weekly report', 'Brand voice'));
    assert.deepEqual(rows(), [['Weekly report'], ['Brand voice']], 'a skill loaded after the message');
    frame(done);
  } });
  await store.sendMessage('use /weekly-report');
  assert.equal(chat().messages.at(-1).error, undefined);
  assert.deepEqual(chat().messages.at(-1).skills, [skill('Brand voice')]);
});

test('no new attempt: the half answer stays; a resync without replace never shortens the text', async t => {
  const { store, reply } = await open(t, { stream: async (_, frame) => {
    frame(start); frame({ type: 'delta', text: 'FIRST half because' }); frame({ type: 'status', phase: 'waiting', code: 'retrying', text: 'Trying again' });
    frame({ type: 'resync', content: 'FIRST', reasoning: '' }); frame({ type: 'error', message: 'refused' });
  } });
  await store.sendMessage('what is it');
  assert.equal(reply().content, 'FIRST half because');
});

test('another language: a line of the app keeps its empty lines and stays translated when the lost half goes', async t => {
  const note = 'Older messages were summarized to make room.';
  const { store, reply } = await open(t, { stream: async (_, frame) => {
    frame(start); frame({ type: 'delta', text: 'Part one.' }); frame({ type: 'delta', text: '\n\n' + note, key: note, values: [] });
    frame({ type: 'delta', text: '\n\nFIRST half because' });
    frame({ type: 'resync', replace: true, lost: 20, content: 'Part one.\n\n' + note, reasoning: '' });
    frame({ type: 'delta', text: '\n\nSECOND whole answer.' }); frame(done);
  } });
  await store.sendMessage('what is it');
  assert.equal(reply().content, `Part one.\n\n${note}\n\nSECOND whole answer.`);
  store.setLanguage('de');
  for (let i = 0; i < 200 && store.getState().language !== 'de'; i++) await new Promise(r => setTimeout(r, 20));
  t.after(() => store.setLanguage('en'));
  await store.sendMessage('what is it');
  assert.equal(reply().content, `Part one.\n\n${note}\n\nSECOND whole answer.`);
  const parts = store.inWords(reply()).content.split('\n\n');
  assert.equal(parts.length, 3, reply().content); assert.equal(parts[0], 'Part one.'); assert.equal(parts[2], 'SECOND whole answer.');
  assert.notEqual(parts[1], note); assert.match(parts[1], /Nachrichten/);
});

test('a message sent while the app waits to ask again: the lost half leaves the reply before it, a line of the app stays in its language', async t => {
  const note = 'Older messages were summarized to make room.', at = new Date().toISOString();
  const { store, chat } = await open(t, { stream: async (_, frame) => {
    const id = 'f' + chat().messages.length;
    frame(start); frame({ type: 'delta', text: 'Part one.' }); frame({ type: 'delta', text: '\n\n' + note, key: note, values: [] });
    frame({ type: 'delta', text: '\n\nFIRST half because' });
    frame({ type: 'agent-follow-up', message: { id, text: 'and the floors', at } });
    frame({ type: 'resync', replace: true, lost: 20, content: 'Part one.\n\n' + note, reasoning: '', followUps: [{ id, text: 'and the floors', at, offset: 11 + note.length, reasoningOffset: 0 }] });
    frame({ type: 'delta', text: 'SECOND whole answer.' }); frame(done);
  } });
  await store.sendMessage('what is it');
  assert.deepEqual(chat().messages.map(m => m.content), ['what is it', 'Part one.\n\n' + note, 'and the floors', 'SECOND whole answer.']);
  store.setLanguage('de');
  for (let i = 0; i < 200 && store.getState().language !== 'de'; i++) await new Promise(r => setTimeout(r, 20));
  t.after(() => store.setLanguage('en'));
  await store.sendMessage('what is it');
  const [first, , last] = chat().messages.slice(-3).map(m => store.inWords(m).content);
  assert.match(first, /^Part one\.\n\n[^\n]*Nachrichten[^\n]*$/); assert.equal(last, 'SECOND whole answer.');
});

test('tags of the lost half that the page does not show were counted too: the text before it stays whole, also before a message', async t => {
  const at = new Date().toISOString(), lost = '<think>FIRST</think> half', whole = 'Part one is whole.';
  for (const messages of [[], ['m1'], ['m1', 'm2']]) {
    const { store, chat } = await open(t, { stream: async (_, frame) => {
      frame(start); frame({ type: 'delta', text: whole });
      for (const id of messages) frame({ type: 'agent-follow-up', message: { id, text: id, at } });
      frame({ type: 'delta', text: lost });
      frame({ type: 'resync', replace: true, lost: lost.length, content: whole, reasoning: '', followUps: messages.map(id => ({ id, text: id, at, offset: whole.length, reasoningOffset: 0 })) });
      frame({ type: 'delta', text: 'SECOND' }); frame(done);
    } });
    await store.sendMessage('ask');
    assert.deepEqual(chat().messages.filter(m => m.role === 'assistant').map(m => m.content), [[whole + 'SECOND'], [whole, 'SECOND'], [whole, '', 'SECOND']][messages.length]);
  }
});

test('a window without a line of the app: a lost half never takes the end of the reply before the message, and the line comes', async t => {
  const at = new Date().toISOString(), lost = '<think>FIRST</think> half', text = 'Rules were cut.\n\nPart one is whole.';
  const { store, chat } = await open(t, { stream: async (_, frame) => {
    frame(start); frame({ type: 'resync', content: 'Part one is whole.', reasoning: '' });
    frame({ type: 'agent-follow-up', message: { id: 'm1', text: 'one', at } }); frame({ type: 'delta', text: lost });
    frame({ type: 'resync', replace: true, lost: lost.length, content: text, reasoning: '', followUps: [{ id: 'm1', text: 'one', at, offset: text.length, reasoningOffset: 0 }] });
    frame({ type: 'delta', text: 'SECOND' }); frame(done);
  } });
  await store.sendMessage('ask');
  assert.deepEqual(chat().messages.map(m => m.content), ['ask', text, 'one', 'SECOND']);
});

test('a line of the app after the lost half: the half goes, the line is there once and in the language of the person, also with a message in the wait', async t => {
  const note = 'Older messages were summarized to make room.', at = new Date().toISOString();
  for (const messages of [[], ['m1']]) {
    const { store, chat } = await open(t, { stream: async (_, frame) => {
      const line = { type: 'delta', text: `\n\n${note}\n\n`, key: note, values: [] };
      frame(start); frame({ type: 'delta', text: 'Part one.' }); frame({ type: 'delta', text: '\n\nFIRST half because' });
      for (const id of messages) frame({ type: 'agent-follow-up', message: { id, text: id, at } });
      frame(line);
      frame({ type: 'resync', replace: true, lost: 20 + line.text.length, content: 'Part one.', said: [], reasoning: '', followUps: messages.map(id => ({ id, text: id, at, offset: 9, reasoningOffset: 0 })) });
      frame(line); frame({ type: 'delta', text: 'SECOND whole answer.' }); frame(done);
    } });
    await store.sendMessage('what is it');
    const parts = () => chat().messages.filter(m => m.role === 'assistant').map(m => store.inWords(m).content.split(/\n\s*\n/).filter(Boolean));
    const now = words => messages.length ? [['Part one.'], [words, 'SECOND whole answer.']] : [['Part one.', words, 'SECOND whole answer.']];
    assert.deepEqual(parts(), now(note));
    store.setLanguage('de');
    for (let i = 0; i < 200 && store.getState().language !== 'de'; i++) await new Promise(r => setTimeout(r, 20));
    const words = parts().at(-1).at(-2);
    store.setLanguage('en');
    assert.match(words, /Nachrichten/); assert.equal(chat().messages.at(-1).error, undefined);
  }
});

test('a window without the plan shows a finished step as words: they stay when the lost half goes', async t => {
  const { store, reply } = await open(t, { stream: async (_, frame) => {
    frame(start); frame({ type: 'delta', text: 'I write.' }); frame(group);
    frame({ type: 'delta', completedStepFor: 'plan-1', text: '\n\nStep 1 of 2: write — done\n', key: '{0} — done', values: ['Step 1 of 2: write'] });
    frame({ type: 'delta', text: 'FIRST half' });
    frame({ type: 'resync', replace: true, lost: 10, content: 'I write.\n\n', reasoning: '' });   // the host counts two empty lines there
    frame({ type: 'delta', text: 'SECOND' }); frame(done);
  } });
  await store.sendMessage('ask');
  assert.equal(reply().content, 'I write.\n\nStep 1 of 2: write — done\nSECOND');
});

test('a branch is told what a reply without words did', async t => {
  const bodies = [];
  const { store, chat } = await open(t, { stream: async (body, frame) => {
    bodies.push(body); frame(start);
    if (bodies.length === 1) frame({ type: 'deliverable', path: 'silent-3.md', abs: 'C:/w/silent-3.md', kind: 'markdown', status: 'created', added: 1 });
    else frame({ type: 'delta', text: 'ok' });
    frame(done);
  } });
  await store.sendMessage('Silent work');
  await store.sendMessage('And now go on', { target: store.branchFrom(chat().messages.at(-1).id) });
  assert.deepEqual(bodies[1].history, [{ role: 'user', content: 'Silent work' }, { role: 'assistant', content: '', agentTools: [{ name: 'created', preview: 'silent-3.md', state: 'done' }] }]);
});

test('a branch sends the names of the written files and of the tools, and no command or text of a file', async t => {
  const bodies = [], tool = { args: {}, preview: '', effect: '', scope: 'write' };
  const { store, chat } = await open(t, { stream: async (body, frame) => {
    bodies.push(body); frame(start);
    if (bodies.length === 1) {
      frame({ type: 'agent-tool', tool: { ...tool, id: 'c1', name: 'write', target: 'report-7.md', args: { content: 'SECRET TEXT' }, state: 'done' } });
      frame({ type: 'agent-tool', tool: { ...tool, id: 'c2', name: 'pwsh', target: 'echo SECRET COMMAND', state: 'error' } });
      frame({ type: 'deliverable', path: 'report-7.md', abs: 'C:/w/report-7.md', kind: 'markdown', status: 'created', added: 1 });
    }
    frame({ type: 'delta', text: 'It is ready.' }); frame(done);
  } });
  await store.sendMessage('Make the report');
  const branch = store.branchFrom(chat().messages.at(-1).id);
  await store.sendMessage('And now go on', { target: branch });
  const { history } = bodies[1];
  assert.deepEqual(history.at(-1), { role: 'assistant', content: 'It is ready.', agentTools: [
    { name: 'created', preview: 'report-7.md', state: 'done' }, { name: 'write', state: 'done' }, { name: 'pwsh', state: 'error' }] });
  assert.doesNotMatch(JSON.stringify(history), /SECRET/);
  assert.equal(history[0].agentTools, undefined);
});

test('Time-skip: Keep A after Keep B puts the original back first; Put the original back; a refusal names the files', async t => {
  let kept = null, refuse = null; const calls = [];
  const run = decision => ({ id: 'job1', phase: 'completed', attempts: [], checkpoints: [], plan: { steps: [{ id: 's1', text: 'x' }] }, a: { state: 'done' }, b: { state: 'done' }, decision });
  const { store, chat } = await open(t, {
    get: async path => path.startsWith('/api/timeskip/files') ? { files: [{ path: 'a.md', status: 'changed' }], applyAttempt: null, more: 0 } : { run: run(kept) },
    post: async (path, body) => {
      if (path === '/api/timeskip/start') return { run: run(null) };
      if (path !== '/api/timeskip/apply') return {};
      calls.push(body.restore ? 'restore' : body.which);
      if (refuse) throw new Error(refuse);
      if (body.restore) kept = null; else { if (kept) throw new Error('A result is already in your files. Put the original back first.'); kept = body.which; }
      return {};
    } });
  const sessionId = chat().id, id = 'ts_1', skip = () => chat().timeSkips[0];
  store.useStore(s => s).sessions.find(s => s.id === sessionId).timeSkips = [{ id, prompt: 'x', startedAt: 1, completedAt: 2, job: run(null) }];
  await store.keepTimeSkip(sessionId, id, 'updated');
  assert.equal(skip().retainedVersion, 'updated');
  await store.keepTimeSkip(sessionId, id, 'original');
  assert.deepEqual(calls, ['b', 'restore', 'a']); assert.equal(kept, 'a'); assert.equal(skip().retainedVersion, 'original');
  await store.keepForkVersion(sessionId, id, null);
  assert.equal(kept, null); assert.equal(skip().retainedVersion, undefined);
  refuse = 'refusing to overwrite: a.md, b.md changed after this run started.';
  await store.keepTimeSkip(sessionId, id, 'updated');
  assert.equal(skip().retainedVersion, undefined);
  assert.match(JSON.stringify(store.getState().toasts.at(-1)), /Your files were not changed.*nothing was overwritten: a\.md, b\.md/);
  // The page lost track (another window kept B): the buttons follow the host again.
  refuse = null; kept = 'b';
  await store.keepTimeSkip(sessionId, id, 'original');
  assert.equal(skip().retainedVersion, 'updated');
  // The app was closed while a version was copied: the panel asks what is in the folder now.
  kept = null;
  await store.readForkVersion(sessionId, id);
  assert.equal(skip().retainedVersion, undefined);
});

test('Time-skip: when not every original file is back, the page says which and where they lie, in the language of the person, and the button tries again', async t => {
  let half = { files: ['a.md', 'b.md', 'c', 'd', 'e', 'f'], folder: 'C:/x/rollback' }, refuse = true; const calls = [];
  const run = () => ({ id: 'job1', phase: 'completed', attempts: [], checkpoints: [], a: { state: 'done' }, b: { state: 'done' }, decision: null, half });
  const { store, chat } = await open(t, { get: async () => ({ run: run() }), post: async (path, body) => {
    if (path !== '/api/timeskip/apply') return {};
    calls.push(body.restore ? 'restore' : body.which);
    if (refuse) throw new Error(refuse === true ? 'refusing to overwrite: a.md changed after this version was kept.' : refuse);
    half = null; return {};
  } });
  const sessionId = chat().id, id = 'ts_3', skip = () => chat().timeSkips[0];
  store.useStore(s => s).sessions.find(s => s.id === sessionId).timeSkips = [{ id, prompt: 'x', startedAt: 1, completedAt: 2, job: run() }];
  store.setLanguage('de');
  for (let i = 0; i < 200 && store.getState().language !== 'de'; i++) await new Promise(r => setTimeout(r, 20));
  t.after(() => store.setLanguage('en'));
  await store.readForkVersion(sessionId, id);
  assert.deepEqual(skip().half, half); assert.equal(skip().retainedVersion, undefined);
  const line = 'Time-skip konnte nicht fertig werden. Ihre ursprünglichen Dateien sind zurück, außer diesen: a.md, b.md, c, d, e, …. Deren Originale liegen in C:/x/rollback';
  assert.equal(store.timeSkipHalfLine(skip().half), line);
  for (const version of [null, 'updated']) { await store.keepForkVersion(sessionId, id, version); assert.equal(store.getState().toasts.at(-1).title, line); }
  assert.deepEqual(calls, ['restore', 'restore']); assert.deepEqual(skip().half, half);
  assert.equal(store.plainTimeSkipError('Another program is using the folder C:\\x\\rollback. Close it there, then try again.'), 'Ein anderes Programm benutzt den Ordner C:\\x\\rollback. Schließen Sie es dort und versuchen Sie es dann erneut.');
  assert.equal(store.plainTimeSkipError('These files lie outside your folder, behind a link, so nothing was changed: lib/a.txt'), 'Diese Dateien liegen hinter einer Verknüpfung außerhalb Ihres Ordners, daher wurde nichts geändert: lib/a.txt');
  assert.equal(store.plainTimeSkipError('The folder D:\\x is not there.'), 'Der Ordner D:\\x ist nicht da.');
  // An original is gone from the folder: said once, and not that it lies there.
  half = { files: ['a.md', 'b.md'], folder: 'C:/x/rollback', lost: ['b.md'] }; await store.readForkVersion(sessionId, id);
  const gone = 'Die Originale dieser Dateien sind nicht mehr in C:/x/rollback: b.md. Verschieben Sie sie dorthin zurück und versuchen Sie es erneut, oder klicken Sie noch einmal auf „Original wiederherstellen“, um diese Dateien so zu lassen, wie sie sind.';
  assert.equal(store.timeSkipHalfLine(skip().half), 'Time-skip konnte nicht fertig werden. Ihre ursprünglichen Dateien sind zurück, außer diesen: a.md. Deren Originale liegen in C:/x/rollback ' + gone);
  half = { files: ['b.md'], folder: 'C:/x/rollback', lost: ['b.md'] }; refuse = 'The originals of these files are gone from C:/x/rollback: b.md'; await store.keepForkVersion(sessionId, id, null);
  assert.deepEqual([store.getState().toasts.at(-1).title, store.getState().toasts.at(-1).body], [gone, undefined]);
  refuse = false; await store.keepForkVersion(sessionId, id, null);
  assert.equal(skip().half, undefined); assert.equal(skip().retainedVersion, undefined);
});

test('Time-skip: a run that the end of the app cut off says so, in the language of the person', async t => {
  const { store, chat } = await open(t, { get: async path => path.startsWith('/api/timeskip/files') ? { files: [], applyAttempt: null, more: 0 } : { run: { id: 'job1', phase: 'failed', error: 'Strata was closed during this run.', attempts: [], checkpoints: [], a: { state: 'stopped' }, b: null } } });
  const sessionId = chat().id, session = store.useStore(s => s).sessions.find(s => s.id === sessionId), at = new Date().toISOString();
  session.timeSkips = [{ id: 'ts_2', prompt: 'x', startedAt: 1, job: { id: 'job1', phase: 'generating', attempts: [], checkpoints: [] } }];
  session.messages = [{ id: 'm1', role: 'assistant', at, content: 'Working', timeSkipId: 'ts_2' }];
  store.setLanguage('de');
  for (let i = 0; i < 200 && store.getState().language !== 'de'; i++) await new Promise(r => setTimeout(r, 20));
  t.after(() => store.setLanguage('en'));
  await store.followTimeSkip(sessionId, 'ts_2');
  assert.equal(chat().messages[0].content, 'Time-skip wurde gestoppt. Strata wurde während dieses Laufs geschlossen. Ihre Dateien wurden nicht geändert.');
});

test('Time-skip names what was left out, because the folder is closed to the assistant: at the end of the run and after Keep; and a step or a version that is missing', async t => {
  let files = [], lanes = { a: { state: 'done' }, b: { state: 'done' } };
  const run = phase => ({ id: 'job1', phase, attempts: [], checkpoints: [], plan: { steps: [{ id: 's1', text: 'x' }] }, ...lanes, decision: null });
  const { store, chat } = await open(t, {
    get: async path => path.startsWith('/api/timeskip/files') ? { files, applyAttempt: null, more: 0, leftOut: ['private/a.js'] } : { run: run('completed') },
    post: async path => path === '/api/timeskip/apply' ? { apply: { applied: 'b', files: 1, leftOut: ['private/a.js'] } } : {} });
  const sessionId = chat().id, at = new Date().toISOString(), line = 'Left out, because it is closed to the assistant: private/a.js';
  const end = async id => { const session = store.useStore(s => s).sessions.find(s => s.id === sessionId); session.timeSkips = [{ id, prompt: 'x', startedAt: 1, job: run('generating') }]; session.messages = [{ id: 'm' + id, role: 'assistant', at, content: 'Working', timeSkipId: id }]; await store.followTimeSkip(sessionId, id); return chat().messages[0].content; };
  assert.equal(await end('ts_4'), line, 'all its work lies there: it did change something');
  files = [{ path: 'b.md', status: 'changed' }];
  assert.match(await end('ts_5'), new RegExp(`^Both versions are ready\\..* ${line.replaceAll('.', '\\.')}$`));
  await store.keepForkVersion(sessionId, 'ts_5', 'updated');
  assert.equal(store.getState().toasts.at(-1).body, line);
  lanes = { a: { state: 'done', note: 'A step that could not finish was left as it is.' }, b: { state: 'failed', note: 'B did not finish, so only A is shown.' } };
  assert.match(await end('ts_6'), /^The result is ready\..* A step that could not finish was left as it is\. B did not finish, so only A is shown\. Left out/);
});
