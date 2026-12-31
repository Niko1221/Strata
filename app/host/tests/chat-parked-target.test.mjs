/** Interleave real renderer state, HTTP parsing and disposable chat files. No live model or profile. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const path = p => fileURLToPath(new URL(p, import.meta.url));
const { outputFiles } = await build({
  entryPoints: [path('../src/lib/store.ts')], bundle: true, write: false, format: 'esm', platform: 'node',
  alias: { react: path('./helpers/react-stub.mjs') },
});
let windowNumber = 0;
const bundle = 'data:text/javascript;base64,' + Buffer.from(outputFiles[0].text).toString('base64');
const openWindow = () => import(bundle + '#' + ++windowNumber);
function profile(t) {
  globalThis.window = globalThis;
  globalThis.location = { hash: '#/chat' };
  globalThis.document = { addEventListener() {}, hasFocus: () => true, querySelector: () => null, visibilityState: 'visible',
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {} } } };
  const memory = new Map();
  globalThis.localStorage = { get length() { return memory.size; }, key: i => [...memory.keys()][i] ?? null,
    getItem: k => memory.get(k) ?? null, setItem: (k,v) => memory.set(k,v), removeItem: k => memory.delete(k) };
  const dir = mkdtempSync(join(tmpdir(), 'strata-chat-queue-'));
  const disk = createChatStore({ dir });
  const host = installFakeHostFetch(disk);
  t.after(() => {
    host.restore();
    rmSync(dir, { recursive: true, force: true });
  });
  return { disk, host, fetch: globalThis.fetch, restart: () => createChatStore({ dir }) };
}

for (const outcome of ['success','early receipt','stop','disconnect','error','changed chat','stale refusal','uncertain','denied','failed step','paused goal']) {
  test('two identical follow-ups remain bound to the originating request after ' + outcome, async t => {
    const { fetch, disk } = profile(t);
    const app = await openWindow();
    await app.loadChatsFromHost();
    const other = app.newSession().id, id = app.newSession().id;
    const requests = [];
    const ready = Promise.withResolvers();
    globalThis.fetch = async (url, init) => {
      if (url === '/api/chat/stop') return Response.json({stopped:false});
      if (url !== '/api/chat/stream') return fetch(url, init);
      const body = JSON.parse(init.body);
      requests.push(body);
      if (requests.length > 1) return new Response('{"type":"delta","text":"confirmed"}\n{"type":"done"}\n');
      return new Response(new ReadableStream({ start(controller) {
        const send = frame => controller.enqueue(new TextEncoder().encode(JSON.stringify(frame) + '\n'));
        send({ type:'start', requestId:body.requestId });
        ready.resolve({ send, close:()=>controller.close(), requestId:body.requestId });
      }}));
    };
    const pending = app.sendMessage('First question', {target:id});
    const { send, close, requestId } = await ready.promise;
    const advance = ['success','early receipt','failed step'].includes(outcome);
    if (outcome === 'early receipt') {
      const messages = ['q1','q2'].map(key=>({id:key,text:'Check this'}));
      for(const message of messages) {
        app.rememberReceipt(id,message);
        send({type:'queued-message',state:'queued',message,queue:messages});
      }
      send({type:'queued-release',messages});
    } else for (let i=0; i<2; ++i) app.parkMessage(id, 'Check this', outcome === 'stale refusal' ? 'earlier-request' : requestId);
    send({type:'beat'});
    if (outcome === 'changed chat') { await app.selectSession(other); await app.selectSession(id); }
    if (outcome === 'stop') app.stopSession(id);
    if (outcome === 'uncertain') send({type:'queued-release', uncertain:true, messages:[{id:'q',text:'Another task'}]});
    if (outcome === 'denied') send({type:'agent-tool',tool:{id:'edit',state:'denied',name:'edit'}});
    if (outcome === 'failed step') send({type:'agent-tool',tool:{id:'read',state:'error',name:'read',result:'No such file.'}});
    if (outcome === 'error') send({type:'error',message:'Model unavailable'});
    else if (outcome !== 'disconnect') {
      send({type:'delta',text:'Ready'});
      send({type:'done', finishReason:'stop', ...(outcome === 'paused goal' ? {goalPhase:'paused'} : {})});
    }
    close();
    await pending;
    await t.waitFor(() => assert.equal(app.getState().liveChats,0),{timeout:5000});
    await app.flushSessions();
    const saved = JSON.parse(await disk.read(id)).session;
    const inputs = saved.waitingInputs ?? [];
    assert.deepEqual(requests.map(r=>r.sessionId), advance ? [id,id,id] : [id]);
    assert.deepEqual(requests.slice(1).map(r=>r.message),advance ? ['Check this','Check this'] : []);
    assert.equal(inputs.length, advance ? 0 : outcome === 'uncertain' ? 3 : 2);
    assert.equal(new Set(inputs.map(m=>m.id)).size,inputs.length);
    if (outcome === 'uncertain') assert.equal(inputs.find(m=>m.id==='q')?.uncertain,true);
    assert.equal(app.takeParked(id),undefined,'no future idle transition may release stale drafts');
  });
}

for (const outcome of ['whole', 'stopped', 'in a chat that is not open']) test('words typed in the last moment of a reply, and the host refuses them because it has just ended: the reply is ' + outcome, async t => {
  const { fetch } = profile(t), app = await openWindow(), requests = []; await app.loadChatsFromHost();
  const id = app.newSession().id;
  globalThis.fetch = async (url, init) => {
    if (url === '/api/chat/stop') return Response.json({stopped:false});
    if (url !== '/api/chat/stream') return fetch(url, init);
    requests.push(JSON.parse(init.body));
    if (outcome === 'stopped' && requests.length === 1) return new Promise((_, no) => init.signal.addEventListener('abort', () => no(init.signal.reason)));
    return new Response('{"type":"start"}\n{"type":"delta","text":"fine"}\n{"type":"done","finishReason":"stop"}\n');
  };
  const run = app.sendMessage('First question', {target:id}); await t.waitFor(() => assert.equal(requests.length, 1), {timeout:5000});
  if (outcome === 'stopped') app.stopSession(id);
  await run; if (outcome === 'in a chat that is not open') app.newSession();
  assert.equal(app.parkMessage(id, 'and the logs too', requests[0].requestId), true);
  if (outcome === 'whole') await t.waitFor(() => assert.equal(requests.length, 2), {timeout:5000}); else await new Promise(r => setTimeout(r, 300));
  await t.waitFor(() => assert.equal(app.getState().liveChats, 0), {timeout:5000}); await app.flushSessions();
  const chat = app.getState().sessions.find(s => s.id === id), sent = outcome === 'whole';
  assert.deepEqual([requests.slice(1).map(r => r.message), (chat.waitingInputs ?? []).map(m => m.text), chat.messages.filter(m => m.role === 'user').length], sent ? [['and the logs too'], [], 2] : [[], ['and the logs too'], 1]);
});
