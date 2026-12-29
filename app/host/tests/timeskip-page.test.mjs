/**
 * Time-skip runs, loops and the rows of helpers as the page keeps them: real page modules over one real chat library, with a scripted host.
 *  - a /time-skip or /loop that waited in line runs once and is not shown as waiting any more;
 *  - /time-skip or /loop with an attached file is still a run or a loop, and the file goes along;
 *  - a loop waits while agent work is paused for an update;
 *  - Stop of a run is over as soon as the host says so;
 *  - a run whose start was never answered does not lock its chat;
 *  - two windows on the chat of a run save its end once;
 *  - a branch shows the end of a run and has no helper at work;
 *  - the row of a helper says what the host says, after a reload and after a new start of the host;
 *  - a run that the host does not know any more offers nothing.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mount, problems } from './helpers/small-react.mjs';
import { done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';

const BOOT = { '/api/setup': {}, '/api/models': { variants: [], loaded: 'm' }, '/api/engine': {}, '/api/workspaces': { workspaces: [] },
  '/api/model-providers': { catalog: [], connections: [{ id: 'c1', name: 'S', baseUrl: 'http://127.0.0.1:9', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }] } };
const lane = state => ({ state, step: 1, total: 2, text: '', line: '', waiting: false });
/** A host with one run. `host.run` is what it says of it, null: it does not know it. */
async function skips(t) {
  let ApiError;
  const host = { run: null, posts: [], files: 0, helper: null, asked: 0,
    get: path => {
      if (path.startsWith('/api/timeskip/status') && !host.run) throw new ApiError('No such Time-skip run.', 404);
      if (path.startsWith('/api/timeskip/status')) return { run: structuredClone(host.run) };
      if (path.startsWith('/api/timeskip/files')) { host.files++; if (host.run.phase === 'cancelled') throw new ApiError('No such Time-skip run.', 404); return { files: [{ path: 'a.md', status: 'changed' }], applyAttempt: null, more: 0 }; }
      if (path.startsWith('/api/chat/helper/state')) { host.asked++; return { agent: host.helper, active: true }; }
      return BOOT[path] ?? null;
    },
    post: async (path, body, E) => {
      ApiError = E; host.posts.push(path);
      if (path === '/api/timeskip/start') { host.asks = body.prompt; if (host.silent) await new Promise(() => {}); host.run ??= { id: 'job1', phase: 'generating', a: lane('running'), b: lane('waiting'), attempts: [], checkpoints: [] }; return { run: structuredClone(host.run) }; }
      if (path === '/api/timeskip/apply' && !host.run) throw new ApiError('No such Time-skip run.', 400);
      return {};
    },
    stream: async (path, body, frame, E) => { ApiError = E; if (path === '/api/chat/attach') throw new E('There is no turn to take over.', 404); host.requestId = body.requestId; frame({ ...start, requestId: body.requestId }); frame({ type: 'delta', text: 'ready' }); await host.answer?.(body, frame); frame({ ...done, requestId: body.requestId }); } };
  const p = await profile(t, host);
  const look = async () => { const w = await p.open(); await w.bootstrap(); await w.refreshModelProviders(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); return w; };
  return { ...p, host, look };
}
const runOf = (w, id) => w.chat(id).timeSkips.at(-1), idle = w => !w.liveChatIds().length;

for (const line of ['/time-skip Make it red', '/loop 5m look']) test(`"${line}" that waited in line runs once and waits no more`, async t => {
  const { host, look } = await skips(t), w = await look(), { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  host.answer = body => { if (body.message === 'go') assert.ok(w.parkMessage(id, line, body.requestId)); };
  await w.sendMessage('go'); await until(() => line.startsWith('/loop') ? w.loopIsRunning(id) : w.chat(id).timeSkips?.length, 'it runs: ' + w.said().join());
  assert.deepEqual(w.chat(id).waitingInputs ?? [], []); w.stopLoop(id);
  if (host.run) { host.run.phase = 'cancelled'; await until(() => idle(w), 'the end'); }
});

test('/time-skip and /loop typed beside a file: a run and a loop start, each with the file, and the chat shows the words and the file', async t => {
  const original = 'The page must be GREEN.', content = 'File: spec.txt\n\n' + original, file = { id: 'f1', name: 'spec.txt', size: original.length, kind: 'text', content, original }, { host, look } = await skips(t), w = await look(), sent = [];
  host.answer = body => { sent.push(body.message); }; const type = async line => { location.hash = ''; const { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); const screen = mount(w.ChatScreen); t.after(() => screen.close());
    await until(() => screen.find('Composer')[0]?.props.streaming === false, 'the message box: ' + problems.join(' | ')); const { props } = screen.find('Composer')[0]; props.onSubmit(line, props.composerRef.current, [file]); await until(() => sent.length || host.asks, 'it is sent: ' + w.said().join()); return id; };
  const words = m => [m.content.slice(m.promptOffset), m.attachments?.map(a => m.content.slice(a.start, a.end))];
  const loop = await type('/loop 5m look, stop after 3 answers'); await until(() => w.rows(loop).includes('ready'), 'the first answer');
  assert.deepEqual([w.loopIsRunning(loop), w.chat(loop).loop.prompt, w.chat(loop).loop.maxRuns, sent], [true, 'look', 3, ['look\n\n' + content]]);
  assert.deepEqual(words(w.chat(loop).messages.find(m => m.role === 'user')), ['look', [original]]); w.stopLoop(loop);
  const skip = await type('/time-skip Make it as the file says'); await until(() => runOf(w, skip)?.job.id, 'the run'); assert.deepEqual([host.asks, sent.length], ['Make it as the file says\n\n' + content, 1], 'nothing goes to the model as a message');
  assert.deepEqual(words(w.chat(skip).messages[0]), ['/time-skip Make it as the file says', [original]]); host.run.phase = 'cancelled'; await until(() => idle(w), 'the end');
});

test('a loop waits while agent work is paused for an update, and goes on after it', async t => {
  const real = globalThis.setTimeout; globalThis.setTimeout = (fn, ms, ...x) => real(fn, ms > 200_000 && ms <= 300_000 || ms === 15_000 ? 20 : ms, ...x); t.after(() => { globalThis.setTimeout = real; });   // the pause between two runs, and the look of a loop that waits
  const { host, look } = await skips(t), w = await look(), { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); t.after(() => w.stopLoop(id));
  let paused = false, runs = 0, refused = 0; const { get } = host; host.get = path => path === '/api/agent/status' ? { paused } : get(path);
  host.answer = (_, frame) => { if (paused) { refused++; frame({ type: 'error', message: 'Agent work is paused for a Strata update.', code: 'update-paused' }); } else if (++runs === 2) paused = true; };
  await w.sendMessage('/loop 5m look'); await until(() => paused, 'the second run'); await wait(400);
  assert.deepEqual([w.loopIsRunning(id), refused], [true, 0], w.rows(id).at(-1)); paused = false; await until(() => runs > 3, 'it goes on');
});

test('Stop of a run: the page is free when the host says that it has ended, and asks for no files', async t => {
  const { host, look } = await skips(t), w = await look(), { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  host.run = { id: 'job1', phase: 'cancelled', a: lane('stopped'), b: null, attempts: [], checkpoints: [] };
  await w.sendMessage('/time-skip Make it red'); await wait(500);
  assert.deepEqual([idle(w), host.files, w.rows(id).at(-1)], [true, 0, 'Time-skip was stopped before it finished. Your files were not changed.']);
});

test('the window went away in the moment in which a run starts: after the next start the chat is free', async t => {
  const { host, look } = await skips(t), a = await look(), { id } = a.newSession(); a.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  host.silent = true; await a.sendMessage('/time-skip Make it red'); await until(() => host.posts.includes('/api/timeskip/start'), 'the start'); await a.flushSessions(); assert.equal(runOf(a, id).job.id, '');
  const b = await look(); await until(() => b.chat(id)?.messages.length === 2, 'the chat'); await wait(100);
  assert.deepEqual([idle(b), b.rows(id).at(-1)], [true, 'Time-skip lost contact with the app and stopped. Your files were not changed.']);
  b.selectSession(id); await b.sendMessage('go on'); assert.equal(b.rows(id).at(-1), 'ready');
});

for (const gone of [false, true]) test(`two windows on the chat of a run: ${gone ? 'the first is closed, the second saves the end' : 'its end is saved without a second version of the chat'}`, async t => {
  const { host, look, store, down } = await skips(t), a = await look(), { id } = a.newSession(); a.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  await a.sendMessage('/time-skip Make it red'); await until(() => runOf(a, id).job.id, 'it runs'); await a.flushSessions();
  const b = await look(); await until(() => b.liveChatIds().includes(id), 'the second window follows it'); b.cutAnswer.waitMs = 300; if (gone) down.add(a.WINDOW_ID);
  for (const step of [1, 2, 3]) for (const w of [a, b]) { host.run.a.step = step; host.event({ event: 'timeskip', data: host.run }); await wait(20); await w.flushSessions(); }
  host.run = { ...host.run, phase: 'completed', a: lane('done'), b: lane('done') };
  await until(() => idle(a) && idle(b), 'the end'); await a.flushSessions(); await b.flushSessions(); await wait(600); await b.flushSessions();
  assert.deepEqual([b.getState().sessionSave, (await store.listVersions(id)).length, b.rows(id).at(-1)], [null, 0, 'Both versions are ready. Compare A and B, then keep one.']);
  assert.equal(JSON.parse(await store.read(id)).session.timeSkips[0].job.phase, 'completed');
  b.selectSession(id); await b.sendMessage('go on'); await b.flushSessions(); assert.deepEqual([b.rows(id).at(-1), b.getState().sessionSave], ['ready', null]);
});

test('a window that was open when another one started a run shows it as that one saves it, and saves nothing itself', async t => {
  const { host, look, store } = await skips(t), a = await look(), b = await look(), { id } = a.newSession(); a.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });   // host.event is the stream of B
  await a.sendMessage('/time-skip Make it red'); await a.flushSessions(); await until(() => b.chat(id)?.timeSkips?.at(-1)?.job?.id, 'B knows the run');
  host.event({ event: 'timeskip', data: { ...host.run, a: { ...host.run.a, line: 'Step 1' } } }); await b.flushSessions();
  host.run = { ...host.run, phase: 'completed', a: lane('done'), b: lane('done') }; await until(() => idle(a), 'the end'); await a.flushSessions(); await until(() => runOf(b, id).completedAt, 'B has the end');
  assert.deepEqual([a, b].map(w => w.getState().sessionSave), [null, null]); assert.equal((await store.listVersions(id)).length, 0);
});

test('a branch made while a run and a helper work: the helper is not its own, and it shows the end of the run without ending an answer of its own', async t => {
  const { host, look } = await skips(t), w = await look(), { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  await w.sendMessage('go'); host.event({ event: 'agent', data: { sessionId: id, agent: { id: 'h1', name: 'Scanner', status: 'working', description: 'Look' } } });
  await w.sendMessage('/time-skip Make it red'); await until(() => runOf(w, id).job.id, 'it runs');
  const branch = w.branchFrom(w.chat(id).messages.at(-1).id); assert.deepEqual([w.chat(id).agents[0].status, w.chat(branch).agents[0].status], ['working', 'cancelled']);
  let end; host.answer = () => new Promise(r => { end = r; }); const answer = w.sendMessage('a word', { target: branch }); await until(() => end, 'the branch answers');
  host.run = { ...host.run, phase: 'completed', a: lane('done'), b: lane('done') };
  await until(() => runOf(w, id).completedAt && runOf(w, branch).completedAt, 'both show the end'); assert.deepEqual(w.liveChatIds(), [branch], 'its answer goes on'); end(); await answer;
});

test('the row of a helper in an idle chat says what the host says, after a reload and after a new start of the host', async t => {
  const { host, look, store } = await skips(t), a = await look(), { id } = a.newSession(); a.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  await a.sendMessage('go'); host.helper = { id: 'h1', name: 'Scanner', status: 'working', description: 'Look', updatedAt: Date.now() };
  host.event({ event: 'agent', data: { sessionId: id, agent: host.helper } }); await a.flushSessions();
  const b = await look(); await until(() => host.asked && b.chat(id)?.agents, 'the host is asked'); await wait(50); assert.equal(b.chat(id).agents[0].status, 'working');
  host.helper = { ...host.helper, status: 'cancelled', description: 'This helper is no longer running.' }; host.status('offline'); host.status('live');
  await until(() => b.chat(id).agents[0].status === 'cancelled', 'the host does not know it any more'); await b.flushSessions();
  const { asked } = host; const c = await look(); await until(() => c.chat(id), 'the chat'); await wait(100); assert.deepEqual([JSON.parse(await store.read(id)).session.agents[0].status, host.asked], ['cancelled', asked], 'it is saved, nobody asks again');
});

test('the news of a helper in an idle chat reach two windows, and one of them saves', async t => {
  const { host, look, store } = await skips(t), a = await look(), { id } = a.newSession(); a.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); await a.sendMessage('go'); await a.flushSessions(); const tell = [host.event];
  const b = await look(); tell.push(host.event); b.selectSession(id); await until(() => b.getState().activeSession === id, 'B shows the chat'); for (const w of [a, b]) w.cutAnswer.waitMs = 300; t.after(() => { document.hasFocus = () => true; });
  for (const status of ['working', 'completed']) for (const [i, say] of tell.entries()) { document.hasFocus = () => !i; say({ event: 'agent', data: { sessionId: id, agent: { id: 'h1', name: 'Scanner', status, description: 'Look' } } }); }
  document.hasFocus = () => true; await a.flushSessions(); await wait(600); for (const w of [a, b]) await w.flushSessions();
  assert.deepEqual([a, b].map(w => [w.chat(id).agents[0].status, w.getState().sessionSave]), [['completed', null], ['completed', null]]); assert.equal((await store.listVersions(id)).length, 0);
});

test('a run that the host does not know any more: the person hears why, and nothing can be put back', async t => {
  const { host, look } = await skips(t), w = await look(), { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  host.run = { id: 'job1', phase: 'completed', a: lane('done'), b: lane('done'), attempts: [], checkpoints: [] };
  await w.sendMessage('/time-skip Make it red'); await until(() => idle(w), 'the end'); await w.keepForkVersion(id, runOf(w, id).id, 'original'); assert.equal(runOf(w, id).retainedVersion, 'original');
  host.run = null; await w.keepForkVersion(id, runOf(w, id).id, null);
  const { title, body } = w.getState().toasts.at(-1); assert.deepEqual([title, body, runOf(w, id).gone, runOf(w, id).retainedVersion], ['Your files were not changed', 'The saved files of this run are gone, so nothing can be put back or kept from it any more.', true, 'original']);
});
