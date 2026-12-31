/**
 * Two windows on one chat, and the host dies during an answer (N75). It kept its saved progress, the window that asked may hold more:
 *  - a window that only looked on does not save its copy of a cut answer before the window that asked (N75), also not when a command of the
 *    chat ends, when the answer had ended before the host died, or when the connection breaks again;
 *  - with no other window its own copy is saved after the wait.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { answer, done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';

const JOB = { state: 'error', verb: 'Ran a command', note: 'The app was closed while this ran.' };
/** A asks and holds 'one two three', then the host dies; it kept `kept` (its journal). B is opened after the host is back, A is still away. */
async function cutAnswer(t, { kept = 'one two', ended = false, card = false } = {}) {
  let dead = false, a;
  const p = await profile(t, {
    get: path => path.startsWith('/api/agent/pending') ? { jobs: {}, lost: JOB, pending: [] } : null,
    stream: async (path, body, frame) => {
      const { requestId } = body;
      if (path === '/api/chat/attach') {
        frame({ ...start, requestId, resumed: true });
        if (p.between) { await p.between(); }
        frame({ type: 'resync', requestId, checkpoint: true, content: kept, reasoning: '' });
        if (ended) frame({ ...done, requestId });
        if (p.torn) throw new TypeError('terminated');
        return;
      }
      if (dead) return answer('and four')(path, body, frame);
      frame(start);
      if (card) { frame({ type: 'agent-tool', tool: { id: 'c1', name: 'pwsh', args: {}, state: 'done', background: 'job_1', result: 'It runs in the background.' } }); await a.flushSessions(); }
      frame({ type: 'delta', text: 'one two three' }); p.down.add(a.WINDOW_ID); throw new TypeError('terminated');
    },
  });
  a = await p.open(); const { id } = a.newSession(); await a.sendMessage('count'); dead = true;
  const rev = p.store.rev(id);
  p.saved = async () => JSON.parse(await p.store.read(id)).session;
  p.look = async () => { const b = await p.open(); b.selectSession(id); await until(() => b.rows(id).at(-1) === kept && !b.liveChatIds().length, 'B shows what the host kept'); await wait(50); await b.flushSessions(); assert.equal(p.store.rev(id), rev, 'B saved nothing'); return b; };
  return Object.assign(p, { a, id, rev });
}
const cases = { 'the answer was cut': {}, 'a command of the answer still ran in the background': { card: true }, 'the answer had just ended': { kept: 'one two three and', ended: true } };
for (const [name, options] of Object.entries(cases)) test(`a cut answer: the window that looked on waits for the copy of the window that asked (${name})`, async t => {
  const x = await cutAnswer(t, options), { a, id, store } = x, b = await x.look();
  assert.deepEqual(b.chat(id).messages.at(-1).tools?.map(c => [c.state, c.background]), options.card ? [['error', undefined]] : undefined, 'the card says how the command ended');
  x.down.clear(); await a.retryChatHistory(); await a.flushSessions();   // A comes back, as after a new event stream
  assert.ok(store.rev(id) > x.rev, 'A holds more of it and saves at once');
  await until(() => b.rows(id).at(-1) === a.rows(id).at(-1), 'B takes the copy of A'); await wait(50); await b.flushSessions();
  assert.deepEqual([a.getState().sessionSave, b.getState().sessionSave], [null, null]);
  await a.sendMessage('go on'); await a.flushSessions();
  assert.deepEqual(a.rows(id), ['count', options.kept ?? 'one two three', 'go on', 'and four'], a.said().join());
  assert.equal((await store.listVersions(id)).length, 0);
});

test('a cut answer: a window that looked on does not save while the replay comes, or when the connection breaks in it', async t => {
  const x = await cutAnswer(t), { id } = x;
  const between = []; x.torn = true; x.between = async () => { await wait(30); for (const w of x.windows) if (w !== x.a) await w.flushSessions(); between.push(x.store.rev(id)); };
  const b = await x.look();
  await b.retryChatHistory(); await b.flushSessions(); await wait(30);   // the next try is still that of a window that looked on
  assert.deepEqual([x.store.rev(id), ...between], [x.rev, x.rev, x.rev], 'nothing is saved, also not between two frames');
});

for (const early of [false, true]) test(`a command ends while the other window answers: the window that looks shows it and saves nothing (opened ${early ? 'before' : 'during'} the answer)`, async t => {
  const going = Promise.withResolvers(); let ended = false, turns = 0;
  const END = { state: 'done', verb: 'Ran a command', exit: 0, note: 'It ended.' }, first = { '/api/setup': {}, '/api/models': { variants: [] }, '/api/engine': {}, '/api/workspaces': { workspaces: [] } };
  const host = {
    get: path => first[path] ?? (path.startsWith('/api/agent/pending') ? { jobs: ended ? { job_1: END } : {}, pending: [] } : null),
    stream: async (path, body, frame, ApiError) => {
      if (path === '/api/chat/attach') throw new ApiError('There is no turn to take over.', 404);
      frame(start);
      if (!turns++) frame({ type: 'agent-tool', tool: { id: 'c1', name: 'pwsh', args: {}, state: 'done', background: 'job_1', result: 'It runs in the background.' } });
      else { frame({ type: 'delta', text: 'half' }); await going.promise; frame({ type: 'delta', text: ' and whole' }); }
      frame(done);
    },
  };
  const { open, store } = await profile(t, host);
  t.after(() => going.resolve());
  const card = w => w.chat(id).messages[1].tools[0].state + ' ' + w.chat(id).messages[1].tools[0].background;
  const a = await open(), { id } = a.newSession(); await a.sendMessage('serve'); await a.flushSessions();
  const look = async () => { const b = await open(); b.selectSession(id); return b; };
  let b = early && await look(); if (b) await b.bootstrap();   // B hears the events of the host
  const answering = a.sendMessage('go on'); await until(() => a.rows(id).at(-1) === 'half', 'A answers'); await a.flushSessions(); ended = true;
  if (b) await until(() => b.chat(id).messages.at(-1).streaming, 'B knows that A asked');
  const rev = store.rev(id); if (b) host.event({ event: 'agent-card', data: { chatId: id, job: 'job_1', ...END } }); else b = await look();
  await until(() => card(b) === 'done undefined', 'B shows the end of the command');
  await b.flushSessions(); assert.equal(store.rev(id), rev, 'B saved nothing');
  going.resolve(); await answering; await a.flushSessions(); await until(() => b.rows(id).at(-1) === 'half and whole', 'B has the answer');
  await until(() => card(a) === 'done undefined', 'A knows the end too'); await a.flushSessions();
  assert.deepEqual([a.getState().sessionSave, (await store.listVersions(id)).length], [null, 0]);
});

test('a cut answer: a copy the window was not told about is found before its own is saved', async t => {
  const x = await cutAnswer(t), { id, store } = x, b = await x.open(); b.cutAnswer.waitMs = 200; b.selectSession(id);
  await until(() => b.rows(id).at(-1) === 'one two' && !b.liveChatIds().length, 'B shows what the host kept');
  const theirs = await x.saved(); Object.assign(theirs.messages.at(-1), { content: 'one two three', streaming: false, interrupted: true });
  const { rev } = await store.save(id, JSON.stringify(theirs), { baseRev: x.rev });   // no event reaches B
  await until(() => b.rows(id).at(-1) === 'one two three', 'B takes it'); await wait(50); await b.flushSessions();
  assert.deepEqual([store.rev(id), b.getState().sessionSave, (await store.listVersions(id)).length], [rev, null, 0]);
});

test('a cut answer: with no other window its own copy is saved after the wait, and a message goes out before it', async t => {
  const { open, store } = await profile(t, { stream: async (path, body, frame) => {
    if (path !== '/api/chat/attach') return answer('again')(path, body, frame);
    frame({ ...start, requestId: body.requestId, resumed: true }); frame({ type: 'resync', checkpoint: true, content: 'one two', reasoning: '' });
  } });
  const text = id => store.read(id).then(x => JSON.parse(x).session.messages.at(-1));
  for (const id of ['s_wait', 's_send']) await store.save(id, JSON.stringify({ id, title: 'x', createdAt: '2026-12-25T10:00:00Z', updatedAt: '2026-12-25T10:00:00Z', tokensIn: 0, tokensOut: 0, messages: [{ id: 'u', role: 'user', content: 'count' }, { id: 'r', role: 'assistant', content: '', requestId: 'req_1', streaming: true }] }), { baseRev: 0 });
  const w = await open(); w.cutAnswer.waitMs = 300;
  await until(() => ['s_wait', 's_send'].every(id => w.rows(id).at(-1) === 'one two') && !w.liveChatIds().length, 'both are shown');
  assert.equal((await text('s_wait')).content, '');
  w.markRead('s_wait'); const { updatedAt } = w.chat('s_wait'); assert.equal(w.isUnread(w.chat('s_wait'), null), false);
  await w.sendMessage('go on', { target: 's_send' }); await w.flushSessions();
  assert.deepEqual(w.rows('s_send'), ['count', 'one two', 'go on', 'again']);
  await until(async () => (await text('s_wait')).content === 'one two', 'saved after the wait');
  assert.equal((await text('s_wait')).interrupted, true);
  assert.deepEqual([w.isUnread(w.chat('s_wait'), null), w.chat('s_wait').updatedAt], [false, updatedAt], 'what was read stays read and in its place');
  assert.equal((await text('s_send')).content, 'again');
});
