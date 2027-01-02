/**
 * A reload does not stop an agent turn. The page that comes back takes the running turn over again: it shows as running (the Stop button), the
 * rest of the answer streams in, the tool card that waits for a yes is there to answer, and the failure the page wrote when it lost the stream
 * goes. A turn that ended while the page was away is shown whole. Nothing to take over leaves the reply as it was.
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

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
async function bundle(entry, plugins = []) {
  const result = await build({
    entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins,
  });
  // A different text each time: the same text would give the same module, with the first test's state in it.
  return import(`data:text/javascript;base64,${Buffer.from(`${result.outputFiles[0].text}
// ${Math.random()}`).toString('base64')}`);
}

const NETWORK = 'Network error. Try sending the message again.';
const chatWithCutOffReply = (id, requestId, extra = {}) => ({
  id, title: `Chat ${id}`, createdAt: '2026-11-04T10:00:00.000Z', updatedAt: '2026-11-04T10:01:00.000Z', workspace: 'C:/w', tokensIn: 0, tokensOut: 0,
  messages: [
    { id: `${id}-u`, role: 'user', content: 'build the thing', at: '2026-11-04T10:00:00.000Z' },
    { id: `${id}-a`, role: 'assistant', content: 'I will start by', at: '2026-11-04T10:00:05.000Z', requestId, streaming: false, error: NETWORK, ...extra },
  ],
});

async function pageOn(chatStore, { active = [], woken = [], attach, stream, post }) {
  const fake = installFakeHostFetch(chatStore);
  globalThis.window ??= globalThis;
  globalThis.document ??= { addEventListener() {}, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
  const memory = new Map();
  globalThis.localStorage = { get length() { return memory.size; }, key: (i) => [...memory.keys()][i] ?? null, getItem: (k) => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: (k) => memory.delete(k) };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  globalThis.__stream = stream;
  globalThis.__post = post;
  globalThis.__attach = attach;
  globalThis.__active = active;
  globalThis.__woken = woken;
  globalThis.__attachCalls = [];
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: `
        export class ApiError extends Error { constructor(m, status, body) { super(m); this.status = status; this.body = body; } }
        const reject = async () => { throw new Error('offline'); };
        export const api = { get: async (path) => { if (path === '/api/chat/active') return { turns: globalThis.__active, woken: globalThis.__woken }; if (path.startsWith('/api/agent/pending')) return { pending: [] }; throw new Error('offline'); }, post: async (path, body) => globalThis.__post?.(path, body) ?? {}, put: reject, patch: reject, del: reject, delete: reject };
        export function onEvent() { return () => {}; }
        export async function streamPost(path, body, onFrame, signal) {
          globalThis.__attachCalls.push({ path, body });
          if (path !== '/api/chat/attach') return globalThis.__stream?.(body, onFrame, signal);
          await globalThis.__attach(body, onFrame, signal, ApiError);
        }` }));
    },
  };
  const store = await bundle('../src/lib/store.ts', [mockClient]);
  return { store, fake };
}
const until = async (check, what) => { for (let i = 0; i < 300; i++) { if (check()) return; await new Promise((r) => setTimeout(r, 10)); } assert.fail(`timed out waiting for ${what} (attach calls: ${JSON.stringify(globalThis.__attachCalls)})`); };

test('reload in the middle of an agent turn: the chat shows as running with a Stop button, streams the rest, keeps the approval card, and ends whole', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-reattach-'));
  const chatStore = createChatStore({ dir });
  let page;
  try {
    // What the page saved before it went away: the question, a cut-off reply, the failure it wrote when the stream broke.
    await chatStore.save('s_run', JSON.stringify(chatWithCutOffReply('s_run', 'req-run')));
    let release;
    const finished = new Promise((r) => { release = r; });
    page = await pageOn(chatStore, {
      active: [{ chatId: 's_run', sessionId: 'sess-1', requestId: 'req-run', mode: 'manual', pending: [{ callId: 'call-9' }] }],
      attach: async (body, onFrame) => {
        assert.deepEqual(body, { sessionId: 's_run', requestId: 'req-run' }, 'the exact running request is named');
        onFrame({ type: 'start', model: 'm', contextMax: 8192, agent: true, resumed: true, requestId: 'req-run', sessionId: 'sess-1', mode: 'manual', skills: [] });
        onFrame({ type: 'resync', content: 'I will start by reading the folder, then', reasoning: 'thinking so far' });
        onFrame({ type: 'agent-tool', tool: { id: 'call-9', name: 'write', verb: 'Write', target: 'out.txt', args: {}, state: 'proposed', effect: 'Needs your approval.' } });
        await finished;   // the turn goes on after the page is back
        onFrame({ type: 'delta', text: ' writing the file.' });
        onFrame({ type: 'agent-tool', tool: { id: 'call-9', name: 'write', verb: 'Write', target: 'out.txt', args: {}, state: 'done', result: 'wrote out.txt' } });
        onFrame({ type: 'done', tokensIn: 10, tokensOut: 20, durationMs: 684000, usageSource: 'reported' });
      },
    });
    const { store } = page;
    await store.loadChatsFromHost();
    await until(() => page.fake.calls.length && globalThis.__attachCalls.length === 1, 'the attach request');
    store.selectSession('s_run');
    const chat = () => store.useStore((s) => s.sessions).find((s) => s.id === 's_run');
    const reply = () => chat().messages.at(-1);

    // running again: this is what shows the Stop button (the page treats a chat with a live turn as streaming)
    assert.equal(store.useStore((s) => s.streaming), true, 'the Stop button is there');
    assert.equal(reply().streaming, true, 'the reply is running');
    await until(() => reply().content.startsWith('I will start by reading the folder'), 'the catch-up text');
    assert.equal(reply().error, undefined, 'the failure the page wrote is gone');
    assert.equal(reply().reasoning, 'thinking so far');
    const card = reply().tools.find((t) => t.id === 'call-9');
    assert.equal(card.state, 'proposed', 'the approval waiting on the host is there to answer');
    assert.equal(chat().messages.length, 2, 'no second reply was added');

    // the rest of the turn streams into the same reply
    release();
    await until(() => reply().streaming === false, 'the end of the turn');
    assert.equal(reply().content, 'I will start by reading the folder, then writing the file.');
    assert.equal(reply().tools.find((t) => t.id === 'call-9').state, 'done');
    assert.equal(store.useStore((s) => s.streaming), false, 'the Stop button goes away when the turn ends');
    await store.flushSessions();
    const saved = JSON.parse(await chatStore.read('s_run')).session.messages.at(-1);
    assert.equal(saved.content, 'I will start by reading the folder, then writing the file.', 'and the whole answer is what is saved');
    assert.equal(saved.streaming, false);
  } finally { page?.fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); }
});

test('a turn that ended while the page was away is shown whole; a chat with nothing to take over keeps its reply and gets no error', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-reattach2-'));
  const chatStore = createChatStore({ dir });
  let page;
  try {
    await chatStore.save('s_done', JSON.stringify(chatWithCutOffReply('s_done', 'req-done')));
    await chatStore.save('s_gone', JSON.stringify(chatWithCutOffReply('s_gone', 'req-gone', { error: 'Response interrupted. Ask again to retry; the partial answer is kept.' })));
    page = await pageOn(chatStore, {
      active: [],
      attach: async (body, onFrame, _signal, ApiError) => {
        if (body.requestId === 'req-done') {
          onFrame({ type: 'start', model: 'm', contextMax: 8192, agent: true, resumed: true, requestId: 'req-done', sessionId: 'sess-2', skills: [] });
          onFrame({ type: 'resync', content: 'I will start by reading the folder. Done: 3 files changed.', reasoning: '' });
          onFrame({ type: 'agent-tool', tool: { id: 'c1', name: 'write', verb: 'Write', target: 'a.txt', args: {}, state: 'done', result: 'ok' } });
          onFrame({ type: 'done', tokensIn: 1, tokensOut: 2, durationMs: 5000, usageSource: 'reported' });
          return;
        }
        throw new ApiError('{"error":"There is no turn to take over.","code":"no-turn"}', 404);   // the host holds nothing for this reply
      },
    });
    const { store } = page;
    await store.loadChatsFromHost();
    await until(() => globalThis.__attachCalls.length >= 2, 'both asked about');
    const sessions = () => store.useStore((s) => s.sessions);
    await until(() => sessions().find((s) => s.id === 's_done').messages.at(-1).usageSource === 'reported', 'the finished turn');
    const done = sessions().find((s) => s.id === 's_done').messages.at(-1);
    assert.equal(done.content, 'I will start by reading the folder. Done: 3 files changed.');
    assert.equal(done.error, undefined);
    assert.equal(done.streaming, false);
    assert.equal(done.tools[0].state, 'done');
    await until(() => !store.useStore((s) => s.sessions).find((s) => s.id === 's_gone').messages.at(-1).streaming, 'the unanswered one settles');
    const gone = sessions().find((s) => s.id === 's_gone').messages.at(-1);
    assert.equal(gone.content, 'I will start by', 'its reply is as the page had it');
    assert.equal(gone.error, 'Response interrupted. Ask again to retry; the partial answer is kept.', 'its error stays');
    assert.equal(store.useStore((s) => s.toasts).length, 0, 'no failure is announced');
    assert.deepEqual(globalThis.__attachCalls.map((c) => c.body.requestId).sort(), ['req-done', 'req-gone'], JSON.stringify(globalThis.__attachCalls));
    assert.equal(store.useStore((s) => s.streaming), false);
    await store.flushSessions();
  } finally { page?.fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); }
});

async function scenario(t, hooks) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-turn-check-'));
  const disk = createChatStore({dir});
  const page = await pageOn(disk, hooks);
  t.after(() => { page.fake.restore(); rmSync(dir, {recursive: true, force: true}); });
  return { disk, store: page.store };
}

test('a different active request never replaces a completed answer under an older question', async t => {
  const {disk, store} = await scenario(t, {active: [{chatId: 'original', requestId: 'new'}]});
  const original = chatWithCutOffReply('original', 'old', {error: undefined, usageSource: 'reported', content: 'Keep me'});
  await disk.save('original', JSON.stringify(original));
  await store.loadChatsFromHost();
  await new Promise(resolve => setImmediate(resolve));
  await store.flushSessions();
  assert.equal(globalThis.__attachCalls.length, 0);
  assert.equal(store.getState().sessions[0].messages.at(-1).content, 'Keep me');
  assert.equal(JSON.parse(await disk.read('original')).session.messages.at(-1).requestId, 'old');
});

test('estimated usage does not hide a partial reply from replay', async t => {
  const {disk, store} = await scenario(t, {attach(body, frame) {
    assert.equal(body.requestId, 'partial-id');
    frame({type:'start', agent:true, resumed:true, requestId:body.requestId});
    frame({type:'resync', content:'Now complete'});
    frame({type:'done', requestId:body.requestId});
  }});
  await disk.save('demo', JSON.stringify(chatWithCutOffReply('demo', 'partial-id', {streaming:true, usageSource:'estimated', tokens:4})));
  await store.loadChatsFromHost();
  await until(() => store.getState().sessions[0].messages.at(-1).content === 'Now complete', 'completed text');
  await store.flushSessions();
  const reply = JSON.parse(await disk.read('demo')).session.messages.at(-1);
  assert.equal(reply.streaming, false);
  assert.equal(reply.interrupted, undefined);
  assert.equal(reply.error, undefined);
});

test('older interrupted chats are probed in bounded batches without rewriting unavailable replies', async t => {
  let concurrent = 0, peak = 0, finished = 0;
  const {disk, store} = await scenario(t, {async attach(body, _frame, _signal, ApiError) {
    peak = Math.max(peak, ++concurrent);
    await new Promise(resolve => setImmediate(resolve));
    concurrent--;
    finished++;
    throw new ApiError('No matching turn', 404);
  }});
  const dropped = Array.from({length:17}, (_,i) => chatWithCutOffReply('old'+i, 'req-old'+i, { streaming:true }));
  const complete = Array.from({length:14}, (_,i) => ({
    ...chatWithCutOffReply('new'+i, 'req-new'+i, { error:undefined, usageSource:'reported' }),
    updatedAt:'2026-11-05T10:01:00Z',
  }));
  await disk.importMany([...dropped, ...complete]);
  await store.loadChatsFromHost();
  await until(() => finished === dropped.length && !store.getState().liveChats, 'all interrupted conversations checked');
  await store.flushSessions();
  assert.ok(peak <= 4, 'avoid a burst of simultaneous requests for large histories');
  assert.deepEqual(globalThis.__attachCalls.map(c => c.body.sessionId).sort(), dropped.map(s => s.id).sort());
  for (const original of [...dropped, ...complete]) {
    assert.equal(disk.rev(original.id), 1, 'a missed subscription must not save a new revision');
    assert.equal(store.getState().sessions.find(s => s.id === original.id).updatedAt, original.updatedAt);
  }
});

test('a streaming file first seen on reconnect is recovered or marked interrupted when no turn remains', async t => {
  const {disk,store} = await scenario(t, {attach(body,frame,_signal,ApiError) {
    if (body.sessionId === 'no-turn') throw new ApiError('No matching turn',404);
    frame({type:'start',resumed:true,requestId:body.requestId});
    frame({type:'resync',content:'More progress',checkpoint:true});
  }});
  await store.loadChatsFromHost();
  await new Promise(resolve => setImmediate(resolve));
  for (const id of ['no-turn','with-text']) {
    await disk.save(id,JSON.stringify(chatWithCutOffReply(id,'r-'+id,{streaming:true,content:'More',error:undefined})));
  }
  await store.retryChatHistory();
  await store.flushSessions();
  assert.equal(globalThis.__attachCalls.length,2);
  for (const session of store.getState().sessions) {
    const reply = session.messages.at(-1);
    assert.equal(reply.streaming,false);
    assert.equal(reply.interrupted,true);
    assert.equal(reply.content,session.id === 'no-turn' ? 'More' : 'More progress');
  }
  assert.equal(disk.rev('no-turn'),1);
});

test('pending background replies wait for recovery of the original interrupted answer in the same chat', async t => {
  const woken = ['wake-1','wake-2'].map(requestId => ({chatId:'pending',requestId}));
  const savedBeforeWake = [];
  const {disk,store} = await scenario(t, {woken, async attach(body,frame) {
    await new Promise(resolve => setImmediate(resolve));
    if (body.requestId !== 'original')
      savedBeforeWake.push(JSON.parse(await disk.read('pending')).session.messages.at(-1).content);
    frame({type:'start',resumed:true,requestId:body.requestId});
    frame({type:'resync',content:'Answer '+body.requestId});
    frame({type:'done'});
  }});
  await disk.save('pending',JSON.stringify(chatWithCutOffReply('pending','original',{streaming:true})));
  await store.loadChatsFromHost();
  await until(() => globalThis.__attachCalls.length === 3 && !store.getState().liveChats, 'all three recoveries complete');
  await store.flushSessions();
  const messages = JSON.parse(await disk.read('pending')).session.messages;
  assert.deepEqual(savedBeforeWake, ['Answer original','Answer wake-1']);
  assert.deepEqual(messages.map(m => m.content),['build the thing','Answer original','Answer wake-1','Answer wake-2']);
  assert.deepEqual(globalThis.__attachCalls.map(c => c.body.requestId),['original','wake-1','wake-2']);
});

test('a resumed turn splits its aggregate reply at existing and missed follow-ups, without replaying messages', async t => {
  const at = '2026-11-04T10:00:10Z';
  const parts = ['First 🪴', 'Second', 'Third', 'Fourth'];
  const thoughts = ['one','two','three','four'];
  const followUps = ['Message B','Message C','Message D'].map((text,i) => ({
    id:'follow'+i, text, at, offset:parts.slice(0,i+1).join('').length, reasoningOffset:thoughts.slice(0,i+1).join('').length,
  }));
  const {disk, store} = await scenario(t, {attach(body, frame) {
    frame({type:'start',agent:true,resumed:true,requestId:body.requestId});
    const snapshot = {type:'resync',content:parts.join(''),reasoning:thoughts.join(''),followUps};
    frame(snapshot);
    frame(snapshot);
    for (const message of followUps) frame({type:'agent-follow-up',message});
    frame({type:'delta',text:'!'});
    frame({type:'done'});
  }});
  const session = chatWithCutOffReply('several', 'req-one', {content:parts[0], reasoning:thoughts[0], error:undefined});
  for (let i=0; i<2; ++i) {
    session.messages.push({id:i ? 'local-queued-id' : followUps[i].id, role:'user', content:followUps[i].text, at});
    session.messages.push({id:'answer'+i,role:'assistant',content:i ? 'Thi' : parts[1],reasoning:i ? 'th' : thoughts[1],
      at,streaming:i===1,requestId:'req-one'});
  }
  await disk.save(session.id, JSON.stringify(session));
  await store.loadChatsFromHost();
  await until(() => globalThis.__attachCalls.length && !store.getState().liveChats, 'replayed follow-ups');
  await store.flushSessions();
  const rows = JSON.parse(await disk.read(session.id)).session.messages;
  assert.deepEqual(rows.slice(0,session.messages.length).map(m => m.id),session.messages.map(m => m.id));
  assert.deepEqual(rows.map(m => m.content), ['build the thing',parts[0],'Message B','Second','Message C','Third','Message D','Fourth!']);
  assert.deepEqual(rows.filter(m => m.role==='assistant').map(m => m.reasoning), thoughts);
  assert(rows.every(m => !m.streaming && !m.error));
});

test('a live queue keeps only undelivered messages on disk, even when two have identical text', async t => {
  const ready = Promise.withResolvers(), resume = Promise.withResolvers();
  const queue = ['delivered','cancelled','waiting'].map(id => ({id, text:'Check this too',at:'2026-11-04T10:01:05Z'}));
  const {disk, store} = await scenario(t, {async attach(body, frame) {
    frame({type:'start',agent:true,resumed:true,requestId:body.requestId});
    for (const [i,message] of queue.entries()) frame({type:'queued-message',state:'queued',message,queue:queue.slice(0,i+1)});
    ready.resolve();
    await resume.promise;
    frame({type:'queued-message',state:'cancelled',message:queue[1],queue:[queue[0],queue[2]]});
    frame({type:'queued-message',state:'delivered',message:queue[0],queue:[queue[2]]});
    frame({type:'delta',text:'I checked.'});
    // Transport ends with one message still waiting.
  }});
  const chat = chatWithCutOffReply('live-queue','one',{streaming:true,error:undefined});
  await disk.save(chat.id,JSON.stringify(chat));
  await store.loadChatsFromHost();
  await ready.promise;
  const read = async () => {
    await store.flushSessions();
    return JSON.parse(await disk.read(chat.id)).session;
  };
  try {
    assert.deepEqual((await read()).waitingInputs.map(q=>q.id),queue.map(q=>q.id));
  } finally { resume.resolve(); }
  await until(() => !store.getState().liveChats, 'queue interrupted');
  const saved = await read();
  assert.deepEqual(saved.waitingInputs.map(q=>q.id),['waiting']);
  assert.deepEqual(saved.messages.filter(m=>m.content===queue[0].text).map(m=>m.id),['delivered']);
  assert.equal(saved.messages.at(-1).content,'I checked.');
  assert.equal(saved.messages.at(-1).interrupted,true);
});

test('whole-turn replay from older hosts skips already saved text and never shortens a reply', async t => {
  const {disk,store} = await scenario(t, {attach(body,frame) {
    frame({type:'start',resumed:true,requestId:body.requestId});
    frame({type:'resync',content:'OneTwoThree',reasoning:'abc'});
    frame({type:'resync',content:'OneTwoTh',reasoning:'ab'});
    frame({type:'resync',content:'OneTwoDifferent',reasoning:'abX',checkpoint:true});
    // EOF represents a checkpoint from an interrupted turn, with no final frame.
  }});
  const chat = chatWithCutOffReply('older', 'r', {content:'One',reasoning:'a',error:undefined});
  for (const [i,text] of ['Two','Th'].entries()) {
    chat.messages.push({id:'u'+i,role:'user',content:'follow'+i,at:chat.updatedAt},
      {id:'a'+i,role:'assistant',content:text,reasoning:i ? '' : 'b',at:chat.updatedAt,requestId:'r',streaming:i===1});
  }
  await disk.save(chat.id, JSON.stringify(chat));
  await store.loadChatsFromHost();
  await until(() => globalThis.__attachCalls.length && !store.getState().liveChats, 'old host replay');
  // On the host it comes later: the window that asked may hold more of it (two-windows.test.mjs).
  const rows = store.getState().sessions.find(s => s.id === chat.id).messages;
  assert.deepEqual(rows.map(m => m.content), ['build the thing','One','follow0','Two','follow1','Three']);
  assert.equal(rows.at(-1).reasoning,'c');
  assert.equal(rows.at(-1).interrupted,true);
});

test('saved progress of an answer that began anew takes the place of the lost half, and never of newer text', async t => {
  const at = '2026-11-04T10:00:10Z', group = {kind:'group',id:'g1',closed:true,line:'Looked at 2 files',files:[]};
  const point = {id:'wait-u',text:'and the colour',at,offset:0,reasoningOffset:0};
  const said = {half:'I look. SECOND whole',newer:'I look. SECOND whole',quiet:'I look. ',waited:'SECOND whole'};
  const {disk,store} = await scenario(t, {attach(body,frame) {
    frame({type:'start',agent:true,resumed:true,requestId:body.requestId});
    frame({type:'resync',checkpoint:true,replace:true,content:said[body.sessionId],reasoning:'',followUps:body.sessionId === 'waited' ? [point] : []});
  }});
  for (const [id,content] of Object.entries({half:'I look. FIRST half',newer:'I look. SECOND whole answer.',quiet:'I look. FIRST half',waited:'FIRST half'})) {
    const chat = chatWithCutOffReply(id,'r-'+id,{streaming:true,content,error:undefined});
    if (id === 'half') chat.messages[1].blocks = [{kind:'text',text:'I look. '},group,{kind:'text',text:'FIRST half'}];
    if (id === 'waited') chat.messages.push({id:point.id,role:'user',content:point.text,at},{...chat.messages[1],id:'waited-b',content:''});
    await disk.save(id,JSON.stringify(chat));
  }
  await store.loadChatsFromHost();
  await until(() => globalThis.__attachCalls.length === 4 && !store.getState().liveChats, 'four replays');
  // On the host it comes later: the window that asked may hold more of it (two-windows.test.mjs).
  const rows = async id => store.getState().sessions.find(s => s.id === id).messages.slice(1);
  const [half] = await rows('half');
  assert.equal(half.content,'I look. SECOND whole'); assert.equal(half.interrupted,true);
  assert.deepEqual(half.blocks.map(b => b.text ?? b.id),['I look. ','g1','SECOND whole']);
  assert.equal((await rows('newer'))[0].content,'I look. SECOND whole answer.');
  assert.equal((await rows('quiet'))[0].content,'I look. FIRST half','what the person has read stays while nothing took its place');
  assert.deepEqual((await rows('waited')).map(m => m.content),['','and the colour','SECOND whole']);
});

test('an answer began anew and a message was answered while no window was open: the first reply comes back whole, also from a host that runs on', async t => {
  const at = '2026-11-04T10:00:10Z', note = 'Older messages were summarized to make room.';
  const kept = [{kind:'text',text:note},{kind:'group',id:'g1',closed:true,line:'Looked at 2 files',files:[]},{kind:'text',text:'\n\nOne.'}];
  // id: [the reply in the saved chat, what the host has of it, the frame, its blocks]
  const cases = {
    file: ['FIRST half','SECOND whole answer.',{checkpoint:true,replace:true}],
    more: ['I look. FIRST half','I look. SECOND whole answer.',{checkpoint:true,replace:true}],
    live: ['FIRST half','SECOND whole answer.',{replace:true}],
    none: ['I look. FIRST half','I look. ',{replace:true}],
    line: [note + '\n\nOne.','One.',{},kept],   // nothing broke off: what the window has stays as it is
  };
  const {disk,store} = await scenario(t, {attach(body,frame) {
    const [,said,extra] = cases[body.sessionId], point = {id:'q-' + body.sessionId,text:'and the colour',at,offset:said.length,reasoningOffset:0};
    frame({type:'start',agent:true,resumed:true,requestId:body.requestId});
    frame({type:'resync',...extra,content:said + 'THIRD',reasoning:'',followUps:[point]});
    frame({type:'done',tokensIn:1,tokensOut:1,durationMs:5,usageSource:'reported'});
  }});
  for (const [id,[content,,,blocks]] of Object.entries(cases)) await disk.save(id,JSON.stringify(chatWithCutOffReply(id,'r-'+id,{streaming:true,content,blocks,error:undefined})));
  await store.loadChatsFromHost();
  await until(() => globalThis.__attachCalls.length === 5 && !store.getState().liveChats, 'five replays');
  const rows = id => store.getState().sessions.find(s => s.id === id).messages.slice(1);
  for (const [id,[had,said]] of Object.entries(cases))
    assert.deepEqual(rows(id).map(m => m.content),[id === 'line' ? had : said,'and the colour','THIRD'],id);
  assert.deepEqual(rows('line')[0].blocks,kept);
});

test('the first stream request sees a persisted placeholder, a clean EOF preserves partial text as interrupted', async t => {
  let snapshot, request;
  const {disk, store} = await scenario(t, {async stream(body, frame) {
    request = body;
    snapshot = JSON.parse(await disk.read(body.sessionId)).session.messages;
    frame({type:'start', agent:true, requestId:body.requestId});
    frame({type:'delta',text:'half'});
    frame({type:'delta',text:' ignored',requestId:'another'});
    frame({type:'delta',text:' a sentence'});
    frame({type:'agent-tool',tool:{id:'write-1', name:'write',state:'proposed',args:{}}});
  }});
  await store.loadChatsFromHost();
  const chat = store.newSession();
  await store.sendMessage('test');
  await store.flushSessions();
  assert.ok(request.requestId);
  assert.equal(snapshot[0].content,'test');
  assert.equal(snapshot[1].requestId,request.requestId);
  assert.equal(snapshot[1].streaming,true);
  const saved = JSON.parse(await disk.read(chat.id)).session.messages.at(-1);
  assert.equal(saved.content,'half a sentence');
  assert.equal(saved.tools[0].state,'error', 'expired approvals cannot be granted after disconnection');
  assert.equal(saved.id,snapshot[1].id);
  assert.equal(saved.interrupted,true);
  assert.equal(saved.streaming,false);
  assert.equal(store.getState().streaming,false);
});

test('Stop carries the turn id and a late response cannot clear the next question', async t => {
  const runs = [];
  let stop, releaseStop;
  const {store} = await scenario(t, {
    post(path, body) {
      if (path === '/api/chat/stop') return new Promise(resolve => { stop = body; releaseStop = resolve; });
    },
    stream(body, frame) {
      frame({type:'start', agent:true, requestId:body.requestId});
      return new Promise(resolve => runs.push({body,frame,end:() => {frame({type:'done'});resolve();}}));
    }
  });
  await store.loadChatsFromHost();
  const chat = store.newSession();
  const one = store.sendMessage('First');
  await until(() => runs.length === 1,'first turn');
  store.stopSession(chat.id);
  assert.equal(stop.requestId,runs[0].body.requestId);
  runs[0].end(); await one;
  const two = store.sendMessage('Second');
  await until(() => runs.length === 2,'second turn');
  runs[1].frame({type:'agent-question',callId:'q',questions:[{id:'choice',question:'Which file?'}]});
  releaseStop({stopped:false});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(store.getState().agentAsks[chat.id]?.[0].callId,'q');
  assert.equal(store.getState().streaming,true);
  runs[1].end(); await two;
  await store.flushSessions();
});

test('a terminal failure is never replayed as a dropped stream and a refused attach preserves the earlier diagnosis', async t => {
  const {disk, store} = await scenario(t, {
    stream(body, frame) { frame({type:'error', message:'Model unavailable.'}); },
    attach(body, frame, _signal, ApiError) { throw new ApiError('Host busy', 503); },
  });
  await store.loadChatsFromHost();
  const chat = store.newSession();
  await store.sendMessage('test');
  await store.flushSessions();
  const last = JSON.parse(await disk.read(chat.id)).session.messages.at(-1);
  assert.equal(last.interrupted, false);
  assert.equal(last.error, 'Model unavailable.');
  await disk.save('previous', JSON.stringify(chatWithCutOffReply('previous', 'old', { interrupted:true, error: 'Prior failure' })));
  await store.retryChatHistory();
  await until(() => globalThis.__attachCalls.some(c => c.body.requestId === 'old'), 'only the dropped turn is probed');
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(globalThis.__attachCalls.filter(c => c.path === '/api/chat/attach').map(c=>c.body.requestId), ['old']);
  assert.equal(store.getState().sessions.find(c=>c.id === 'previous').messages.at(-1).error, 'Prior failure');
});

test('checkpoint EOF preserves provider recovery and a conflicting checkpoint cannot complete the saved answer', async t => {
  const {disk, store} = await scenario(t, {attach(body, frame) {
    frame({type:'start', resumed:true, requestId:body.requestId});
    const matches = body.requestId === 'dropped';
    frame({type:'resync', checkpoint:true, content:matches ? 'const x = ' : 'Another result'});
    if (!matches) frame({type:'done', requestId:body.requestId, finishReason:'stop'});
  }});
  const failedRemote = {connectionId:'test-api', modelId:'local'};
  for (const id of ['dropped','different']) {
    await disk.save(id, JSON.stringify(chatWithCutOffReply(id, id, {
      interrupted:true, content:'const x = ', error:'Lost connection.', errorCode:'remote-unavailable',
      failedRemote, planRun:{id:'plan',state:'started'},
    })));
  }
  await store.loadChatsFromHost();
  await until(() => globalThis.__attachCalls.length === 2 && !store.getState().liveChats, 'recovery complete');
  await store.flushSessions();
  for (const id of ['dropped','different']) {
    const row = JSON.parse(await disk.read(id)).session.messages.at(-1);
    assert.equal(row.content, 'const x = ');
    assert.equal(row.interrupted, true);
    assert.equal(row.completedAt ?? null, null);   // nothing new was said: the saved answer is not written again
    assert.equal(row.planRun.state, 'started');
    if (id === 'dropped') {
      assert.equal(row.errorCode, 'remote-unavailable');
      assert.equal(row.error, 'Lost connection.');
      assert.deepEqual(row.failedRemote, failedRemote);
    }
  }
});

test('a checkpoint must extend every saved reply and match each follow-up before any part can complete', async t => {
  const at = '2026-11-04T10:00:10Z';
  const cases = ['answer', 'thought', 'follow-up', 'tail-thought', 'missing-boundary', 'matching-alias'];
  const {disk, store} = await scenario(t, {attach({requestId}, frame) {
    frame({type:'start', resumed:true, requestId});
    frame({type:'resync', checkpoint:true, content:'First answerFinal answer', reasoning:'onetwo',
      followUps:requestId === 'missing-boundary' ? [] : [
        {id:'follow', text:'Question B', at, offset:'First answer'.length, reasoningOffset:3},
      ]});
    frame({type:'done', requestId, finishReason:'stop'});
  }});
  const originals = new Map();
  for (const id of cases) {
    const chat = chatWithCutOffReply(id, id, {
      content:id === 'answer' ? 'Other' : 'First', reasoning:id === 'thought' ? 'other' : 'on', error:undefined,
    });
    chat.messages.push(
      {id:id === 'matching-alias' ? 'local-id' : 'follow', role:'user', content:id === 'follow-up' ? 'Different question' : 'Question B', at},
      {id:'after', role:'assistant', content:'Final', reasoning:id === 'tail-thought' ? 'different' : 'tw', at,
        requestId:id, interrupted:true, planRun:{id:'plan',state:'started'}},
    );
    originals.set(id, chat.messages.map(m => [m.content, m.reasoning]));
    await disk.save(id, JSON.stringify(chat));
  }
  await store.loadChatsFromHost();
  store.cutAnswer.waitMs = 20;   // this copy is saved only when no other window has a newer one
  await until(() => globalThis.__attachCalls.length === cases.length && !store.getState().liveChats, 'replayed journals');
  for (let i = 0; i < 300 && JSON.parse(await disk.read('matching-alias')).session.messages.at(-1).content !== 'Final answer'; i++) await new Promise(r => setTimeout(r, 10));
  await store.flushSessions();
  for (const id of cases) {
    const rows = JSON.parse(await disk.read(id)).session.messages;
    const last = rows.at(-1);
    if (id === 'matching-alias') {
      assert.deepEqual(rows.slice(1).map(m => [m.content, m.reasoning]), [
        ['First answer','one'], ['Question B',undefined], ['Final answer','two'],
      ]);
      assert.equal(rows[2].id, 'local-id');
      assert.ok(last.completedAt);
      assert.equal(last.planRun.state, 'complete');
    } else {
      assert.deepEqual(rows.map(m => [m.content, m.reasoning]), originals.get(id), id);
      assert.equal(last.interrupted, true, id);
      assert.equal(last.completedAt ?? null, null, id);
      assert.equal(last.planRun.state, 'started', id);
    }
  }
});

test('Summarize and continue needs a confirmed summary, even when a status message ended normally', async t => {
  const {disk, store} = await scenario(t, {stream({sessionId, message, requestId}, frame) {
    frame({type:'start', requestId});
    frame({type:'delta', text:message === '/compact' ? 'Summary status' : 'Answer'});
    if (sessionId !== 'lost') frame({type:'done', finishReason:'stop',
      cancelled:sessionId === 'stopped', compacted:sessionId !== 'busy' && message === '/compact'});
  }});
  const cases = ['stopped', 'busy', 'lost', 'confirmed'];
  for (const id of cases) await disk.save(id, JSON.stringify(chatWithCutOffReply(id, 'old', {
    content:'', error:'Too long', errorCode:'CONTEXT_WINDOW_EXCEEDED', interrupted:false,
  })));
  await store.loadChatsFromHost();
  for (const id of cases) {
    store.selectSession(id);
    await store.summarizeAndContinue();
    const calls = globalThis.__attachCalls.filter(c => c.body.sessionId === id);
    assert.deepEqual(calls.map(c => c.body.message), id === 'confirmed'
      ? ['/compact', 'Please answer my last message now.'] : ['/compact'], id);
  }
  await store.flushSessions();
});

test('a stopped partial answer never counts as a successful loop iteration', async t => {
  const previous = globalThis.location;
  globalThis.location = {hash:'#/chat'};
  t.after(() => { globalThis.location = previous; });
  const {store} = await scenario(t, {stream({requestId}, frame) {
    frame({type:'start', requestId});
    frame({type:'delta', text:'DONE'});
    frame({type:'done', cancelled:true});
  }});
  await store.loadChatsFromHost();
  const {id} = store.newSession();
  try {
    await store.sendMessage('/loop 1m check the build, stop after 1 answer');
    const loop = store.getState().sessions.find(s => s.id === id).loop;
    assert.equal(loop.answers, 0);
    assert.notEqual(loop.endedWhy, 'said-done');
  } finally {
    store.stopLoop(id);
    await store.flushSessions();
  }
});

test('beats and unfamiliar events leave a streaming answer alone until its terminator', async t => {
  const {store} = await scenario(t, {stream(body, frame) {
    frame({type:'start', requestId:body.requestId});
    frame({type:'delta',text:'first'});
    frame({type:'beat'});
    const reply = () => store.getState().sessions[0].messages.at(-1);
    assert.equal(reply().streaming, true);
    assert.equal(reply().content, 'first');
    frame({type:'unknown-event',text:'ignore me'});
    frame({type:'delta',text:' second'});
    frame({type:'done',finishReason:'stop'});
  }});
  await store.loadChatsFromHost();
  store.newSession();
  await store.sendMessage('test');
  await store.flushSessions();
  const row = store.getState().sessions[0].messages.at(-1);
  assert.equal(row.content, 'first second');
  assert.ok(row.completedAt);
});

test('only a verified answer or completed tool can chime and complete a plan', async t => {
  let sounds = 0, events;
  const previous = globalThis.Audio;
  globalThis.Audio = class { play() { sounds++; } };
  t.after(() => { globalThis.Audio = previous; });
  const { disk, store } = await scenario(t, { stream(body, frame) {
    frame({type:'start', requestId:body.requestId});
    for (const event of events) frame(event);
  } });
  await store.loadChatsFromHost();
  document.querySelector = () => null;
  document.documentElement.style.removeProperty = () => {};
  store.setDoneSound(true);
  const delta = { type:'delta', text:'const item = ' };
  const end = { type:'done', finishReason:'stop', durationMs:9000, tokensOut:0 };
  for (events of [
    [end], [{type:'reasoning',text:'my plan'}, end],
    [delta, {...end,finishReason:null}], [delta, {...end,finishReason:'length'}],
    [delta, {...end,noteReason:'cut'}], [delta, {...end,cancelled:true}],
    [{type:'agent-tool',tool:{id:'write',state:'running',name:'write'}},end],
    [delta,{type:'agent-tool',tool:{id:'write',state:'running',name:'write'}},end],
    [delta,{type:'native-tool',event:{id:'write',event:'call'}},end],
    [{type:'agent-tool',tool:{id:'write',state:'done',name:'write'}},end],
  ]) {
    const chat = store.newSession();
    await store.sendMessage('test', {approvedPlan:'my-plan'});
    await store.flushSessions();
    const saved = JSON.parse(await disk.read(chat.id)).session.messages.at(-1);
    const complete = events[0]?.tool?.state === 'done';
    assert.equal(!!saved.completedAt, complete);
    assert.equal(saved.planRun.state === 'complete', complete);
    assert.equal(sounds, complete ? 1 : 0);
    if (!complete) assert(saved.interrupted || saved.stopped);
    if (events[0] === delta) assert.equal(saved.content, delta.text);
    assert.equal(saved.tokens, undefined);
  }
});
