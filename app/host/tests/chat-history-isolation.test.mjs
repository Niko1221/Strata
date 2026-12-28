/** Interleave real renderer state, HTTP parsing and disposable chat files. No live model or profile. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { agentHistory } from '../server/agent/handoff.mjs';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

const path = p => fileURLToPath(new URL(p, import.meta.url));
const { outputFiles } = await build({
  entryPoints: [path('../src/lib/store.ts')], bundle: true, write: false, format: 'esm', platform: 'node',
  alias: { react: path('./helpers/react-stub.mjs') },
});
let windowNumber = 0;
const bundle = 'data:text/javascript;base64,' + Buffer.from(outputFiles[0].text).toString('base64');
const openWindow = () => import(bundle + '#' + ++windowNumber);
const chat = (id, text) => ({
  id, title: id, createdAt: '2026-03-01', updatedAt: '2026-03-02', tokensIn: 0, tokensOut: 0,
  workspace: '', messages: [{ id: 'm1', role: 'user', content: text, at: '2026-03-02' }],
});
function profile(t) {
  globalThis.window = globalThis;
  globalThis.location = { hash: '#/chat' };
  globalThis.document = { addEventListener() {}, hasFocus: () => true, querySelector: () => null, visibilityState: 'visible',
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {} } } };
  const memory = new Map();
  globalThis.localStorage = { get length() { return memory.size; }, key: i => [...memory.keys()][i] ?? null,
    getItem: k => memory.get(k) ?? null, setItem: (k,v) => memory.set(k,v), removeItem: k => memory.delete(k) };
  const dir = mkdtempSync(join(tmpdir(), 'strata-chat-isolation-'));
  const disk = createChatStore({ dir });
  const host = installFakeHostFetch(disk);
  t.after(() => {
    host.restore();
    rmSync(dir, { recursive: true, force: true });
  });
  return { disk, host, fetch: globalThis.fetch, restart: () => createChatStore({ dir }) };
}

test('duplicate or malformed index entries never duplicate, hide or reread a valid transcript', async t => {
  const { disk, host, fetch } = profile(t);
  await disk.save('s_one', JSON.stringify(chat('s_one', 'first')));
  await disk.save('s_one', JSON.stringify(chat('s_one', 'second')));
  const app = await openWindow();
  globalThis.fetch = (url, init) => url === '/api/chats' ? Response.json({
    chats: [{ id:'s_one', rev:1 }, null, { id:'s_bad' }, { id:'s_one', rev:2 }, { id:'s_one', rev:1 }],
  }) : fetch(url, init);
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.deepEqual(app.getState().sessions.map(s => s.id), ['s_one']);
  assert.equal(host.calls.filter(c => c.path.endsWith('/s_one')).length, 1);
  assert.ok(app.getState().historyFailures.includes('s_bad'));
  globalThis.fetch = fetch;
  await app.retryChatHistory();
  assert.deepEqual(app.getState().historyFailures, []);
});

test('first read rejects older and misdirected bodies, retries the failed rows, and never writes stale data back', async t => {
  const { disk, host, fetch } = profile(t);
  for (const id of ['s_old', 's_other', 's_normal']) {
    await disk.save(id, JSON.stringify(chat(id, 'previous')));
    await disk.save(id, JSON.stringify(chat(id, 'latest')));
  }
  const app = await openWindow();
  globalThis.fetch = (url, init) => {
    if (url === '/api/chats/s_old') return Response.json({ rev: 1, session: chat('s_old', 'previous') });
    if (url === '/api/chats/s_other') return Response.json({ rev: 2, session: chat('s_normal', 'misdirected') });
    return fetch(url, init);
  };
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.deepEqual(app.getState().sessions.map(s => s.id), ['s_normal']);
  assert.deepEqual([...app.getState().historyFailures].sort(), ['s_old','s_other']);
  globalThis.fetch = fetch;
  await app.retryChatHistory();
  assert.deepEqual(app.getState().historyFailures, []);
  assert.equal(app.getState().sessions.length, 3);
  assert(app.getState().sessions.every(s => s.messages[0].content === 'latest'));
  assert(host.calls.every(c => c.method === 'GET'));
});

test('a partial list and an unrelated 404 page do not remove a conversation, but a confirmed deletion does', async t => {
  const { disk, fetch } = profile(t);
  await disk.save('s_keep', JSON.stringify(chat('s_keep', 'important')));
  const app = await openWindow();
  await app.loadChatsFromHost();
  app.selectSession('s_keep');
  globalThis.fetch = (url, init) => url === '/api/chats' ? Response.json({ chats: [] })
    : url === '/api/chats/s_keep' ? new Response('<html>Missing route</html>', { status: 404 }) : fetch(url, init);
  await app.retryChatHistory();
  assert.equal(app.getState().activeSession, 's_keep');
  assert.equal(app.getState().sessions[0].messages[0].content, 'important');
  assert.deepEqual(app.getState().historyFailures, ['s_keep']);
  await disk.save('s_keep', JSON.stringify(chat('s_keep', 'updated')), { baseRev: 1 });
  globalThis.fetch = (url, init) => url === '/api/chats' ? Response.json({ chats: [] }) : fetch(url, init);
  await app.retryChatHistory();
  assert.equal(app.getState().sessions[0].messages[0].content, 'updated');
  assert.deepEqual(app.getState().historyFailures, []);
  globalThis.fetch = fetch;
  await disk.remove('s_keep', { baseRev: 2 });
  await app.retryChatHistory();
  assert.deepEqual(app.getState().sessions, []);
  assert.deepEqual(app.getState().historyFailures, []);
});

test('a malformed or misdirected save receipt leaves the real conversation unsaved until confirmed', async t => {
  const { disk, fetch } = profile(t);
  const app = await openWindow();
  await app.loadChatsFromHost();
  for (const receipt of [{}, { id: 's_wrong', rev: 1 }]) {
    globalThis.fetch = (url, init) => init.method === 'PUT' ? Response.json(receipt) : fetch(url, init);
    const { id } = app.newSession();
    await app.flushSessions();
    assert.equal(JSON.parse(app.unsavedSessionsJson())?.[0]?.id, id);
    globalThis.fetch = fetch;
    assert.equal((await app.flushSessions()).ok, true);
    assert.equal(JSON.parse(await disk.read(id)).session.id, id);
  }
});

test('a later timestamp in a second window cannot discard the first window’s unseen messages at restart', async t => {
  const { disk, restart } = profile(t);
  const id = 's_conflict', pending = 'strata.chats.pending.v1';
  const base = chat(id, 'shared start');
  const branch = (text, date) => ({ ...base, updatedAt: date, messages: [...base.messages,
    { id: 'm2', role: 'assistant', content: text, at: date }] });
  await disk.save(id, JSON.stringify(base));
  localStorage.setItem(pending, JSON.stringify([{ ...branch('unconfirmed window A', '2026-03-03'), __strataBaseRev: 1 }]));
  await disk.save(id, JSON.stringify(branch('saved window B', '2026-03-04')), { baseRev: 1 });
  const app = await openWindow();
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.equal(app.getState().sessionSave?.reason, 'conflict');
  assert.ok(localStorage.getItem(pending));
  assert.equal(JSON.parse(await disk.read(id)).session.messages.at(-1).content, 'saved window B');
  const local = app.getState().sessions[0];
  assert.equal(local.messages.at(-1).content, 'unconfirmed window A');
  await app.recoverChatCopy(local, true);
  await app.flushSessions();
  const reloaded = restart();
  assert.equal(reloaded.list().chats.length, 2);
  assert.equal(JSON.parse(await reloaded.read(id)).session.messages.at(-1).content, 'saved window B');
  assert.equal(JSON.parse(await reloaded.read(app.getState().activeSession)).session.messages.at(-1).content, 'unconfirmed window A');
  assert.equal(localStorage.getItem(pending), null);
});

test('an earlier streaming checkpoint contained in the completed answer needs no extra recovery', async t => {
  const { disk } = profile(t);
  const id = 's_completed', pending = 'strata.chats.pending.v1';
  const base = chat(id, 'shared start');
  const answer = (content, at) => ({ ...base, updatedAt: at, messages: [...base.messages,
    { id: 'm2', role: 'assistant', content, at }] });
  await disk.save(id, JSON.stringify(base));
  localStorage.setItem(pending, JSON.stringify([{ ...answer('partial', '2026-03-03'), __strataBaseRev: 1 }]));
  await disk.save(id, JSON.stringify(answer('partial answer finished', '2026-03-04')), { baseRev: 1 });
  const app = await openWindow();
  await app.loadChatsFromHost();
  await app.flushSessions();
  assert.equal(app.getState().sessionSave, null);
  assert.equal(app.getState().sessions[0].messages.at(-1).content, 'partial answer finished');
  assert.equal(localStorage.getItem(pending), null);
});

test('twelve concurrent replies stay with their questions through rapid switching, delayed frames, saves and restart', async t => {
  const { restart, fetch } = profile(t);
  const app = await openWindow();
  await app.loadChatsFromHost();
  const streams = new Map(), encoder = new TextEncoder();
  globalThis.fetch = (url, init) => {
    if (url !== '/api/chat/stream') return fetch(url, init);
    const body = JSON.parse(init.body);
    return new Response(new ReadableStream({ start(controller) {
      streams.set(body.sessionId, { body, send: frame => controller.enqueue(encoder.encode(JSON.stringify(frame) + '\n')),
        close: () => controller.close() });
    }}));
  };
  const ids = Array.from({length:12}, () => app.newSession().id);
  const turns = ids.map(id => app.sendMessage('question-' + id, {target:id}));
  await t.waitFor(() => assert.equal(streams.size, ids.length), {timeout: 10000});
  for (const id of ids) {
    const { body, send } = streams.get(id);
    assert.deepEqual(body.history, []);
    assert.equal(body.message, 'question-' + id);
    send({type:'start', requestId:body.requestId});
  }
  for (let i=0; i<128; ++i) {
    app.selectSession(ids[i % ids.length]);
    for (const [j, id] of ids.entries()) {
      const { body, send } = streams.get(id);
      const other = streams.get(ids[(j+1) % ids.length]).body;
      send({type:'delta', requestId:other.requestId, text:'stale'});
      send({type:'delta', chatId:other.sessionId, text:'foreign'});
      send({type:'delta', requestId:body.requestId, text:id + ' '});
    }
    if (i % 16 === 0) await app.flushSessions();
  }
  for (const id of [...ids].reverse()) {
    const { send, close } = streams.get(id);
    send({type:'done', tokensIn:1, tokensOut:128});
    send({type:'delta', text:'late'});
    close();
  }
  await Promise.all(turns);
  assert((await app.flushSessions()).ok);
  assert.deepEqual(app.liveChatIds(), []);
  const reopened = restart();
  assert.equal(reopened.list().chats.length, ids.length);
  for (const id of ids) {
    const { session } = JSON.parse(await reopened.read(id));
    assert.deepEqual(session.messages.map(m => m.content.trim()), ['question-' + id, (id + ' ').repeat(128).trim()]);
  }
});

test('two windows closing before either reply can be saved recover both conversations exactly once', async t => {
  const { disk, fetch, restart } = profile(t);
  const oldListener = globalThis.addEventListener;
  const hides = [];
  globalThis.addEventListener = (name, fn) => { if (name === 'pagehide') hides.push(fn); };
  t.after(() => { globalThis.addEventListener = oldListener; });
  const id = 's_shared';
  await disk.save(id, JSON.stringify(chat(id, 'common start')));
  const a = await openWindow(), b = await openWindow();
  for (const app of [a, b]) { await app.loadChatsFromHost(); await app.flushSessions(); }
  let firstReceipt;
  // Simulated windows must stop retrying their writes when they close.
  t.mock.timers.enable({ apis: ['setTimeout'] });
  globalThis.fetch = async (url, init) => {
    // Each window receives an acknowledgement for its question before
    // disconnection. All subsequent reply checkpoints fail.
    if (init?.method === 'PUT') {
      const row = JSON.parse(init.body);
      if ((row.session ?? row).messages?.at(-1)?.streaming) {
        // Model divergent windows acknowledging the same base. One of
        // their snapshots can still be on disk at the next boot.
        firstReceipt ??= await (await fetch(url,init)).json();
        return Response.json(firstReceipt);
      }
      throw new Error('Storage offline');
    }
    if (url !== '/api/chat/stream') return fetch(url, init);
    const { message } = JSON.parse(init.body);
    return new Response([{ type:'delta', text:'reply to ' + message }, { type:'done' }].map(f => JSON.stringify(f)+'\n').join(''));
  };
  await a.sendMessage('first', { target:id });
  await b.sendMessage('second', { target:id });
  // Both visibilitychange and pagehide can checkpoint the same window.
  for (const hide of [...hides, ...hides]) hide();
  await Promise.all([a.flushSessions(), b.flushSessions()]);
  t.mock.timers.reset();
  const pending = 'strata.chats.pending.v1';
  const checkpoint = localStorage.getItem(pending);
  globalThis.fetch = fetch;
  const fresh = await openWindow();
  await fresh.loadChatsFromHost();
  assert.equal((await fresh.flushSessions()).ok, true);
  const store = restart();
  const saved = await Promise.all(store.list().chats.map(async row => JSON.parse(await store.read(row.id)).session));
  assert.deepEqual(saved.map(s => s.messages.map(m => m.content)).sort(), [
    ['common start', 'first', 'reply to first'], ['common start', 'second', 'reply to second'],
  ]);
  assert.equal(saved.find(s => s.id !== id).messages.at(-1).requestId, undefined);
  assert(!JSON.stringify(saved).includes('__strata'));
  assert.equal(localStorage.getItem(pending), null);
  // An interrupted shutdown can leave the recovery snapshot after the disk
  // writes succeed. Replaying it must not create another copy or overwrite a chat.
  localStorage.setItem(pending, checkpoint);
  const again = await openWindow();
  await again.loadChatsFromHost();
  assert.equal((await again.flushSessions()).ok, true);
  assert.equal(localStorage.getItem(pending), null);
  assert.deepEqual(restart().list().chats.map(row => [row.id, row.rev]).sort(),
    store.list().chats.map(row => [row.id, row.rev]).sort());
});

test('Send keeps the draft until its question reaches disk and a refused save starts no model', async t => {
  const { disk, fetch } = profile(t);
  const app = await openWindow();
  await app.loadChatsFromHost();
  const gate = Promise.withResolvers(), pending = Promise.withResolvers(), order = [];
  let refuse = false;
  globalThis.fetch = async (url, init) => {
    if (init?.method === 'PUT') {
      if (refuse) return Response.json({code:'disk-full',error:'Disk full'}, {status:507});
      pending.resolve();
      await gate.promise;
    }
    if (url === '/api/chat/stream') {
      const {sessionId,requestId} = JSON.parse(init.body);
      const { session } = JSON.parse(await disk.read(sessionId));
      assert.equal(session.messages.at(-1).requestId,requestId);
      assert.equal(session.messages.at(-2).content,'question');
      order.push('stream');
      return new Response('{"type":"done"}\n');
    }
    return fetch(url, init);
  };
  const submit = text => app.sendMessage(text, {composer:true, onAccepted:()=>order.push('accepted')});
  const first = submit('question');
  await pending.promise;
  assert.deepEqual(order,[]);
  gate.resolve();
  await first;
  await app.flushSessions();
  assert.deepEqual(order,['accepted','stream']);
  refuse = true;
  await submit('keep this draft');
  await app.flushSessions();
  assert.deepEqual(order,['accepted','stream']);
  refuse = false;
  await app.flushSessions();
});

test('a parked question restarts as unsent text in its own chat, never an automatic send', async t => {
  const {disk, fetch} = profile(t);
  await disk.save('one', JSON.stringify(chat('one','First question')));
  await disk.save('two', JSON.stringify(chat('two','Other conversation')));
  const app = await openWindow();
  await app.loadChatsFromHost();
  app.parkMessage('one','Save the appendix too');
  await app.flushSessions();
  let requests = 0;
  globalThis.fetch = async (url, init) => {
    if(url !== '/api/chat/stream') return fetch(url,init);
    requests++;
    return new Response('{"type":"done"}\n');
  };
  const again = await openWindow();
  await again.loadChatsFromHost();
  await again.flushSessions();
  const inputs = id=>again.getState().sessions.find(s=>s.id===id).waitingInputs;
  assert.equal(requests,0);
  assert.equal(again.takeParked('one'),undefined);
  assert.equal(inputs('two'),undefined);
  assert.deepEqual(inputs('one').map(m=>m.text),['Save the appendix too']);
  const [backup]=inputs('one');
  await again.sendMessage(backup.text,{target:'one',waitingId:backup.id});
  await again.flushSessions();
  const saved=JSON.parse(await disk.read('one')).session;
  assert.equal(requests,1);
  assert.equal(saved.waitingInputs,undefined);
  assert.equal(saved.messages.filter(m=>m.content===backup.text).length,1);
});

test('two blocked writes keep the question editable, Retry save cannot send and explicit Send does not duplicate it', async t => {
  const { disk, fetch } = profile(t);
  const app = await openWindow();
  await app.loadChatsFromHost();
  let block = true, owner, accepted = 0;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    if (init?.method === 'PUT' && block)
      return Response.json({code:'disk-full',error:'Disk full'}, {status:507});
    if (url === '/api/chat/stream') {
      calls.push(JSON.parse(init.body));
      return new Response('{"type":"done"}\n');
    }
    return fetch(url, init);
  };
  const submit = text => app.sendMessage(text, {composer:true, target:owner,
    onAccepted:()=>accepted++, onUnsent:id=>{owner=id;}});
  await submit('private draft');
  await app.flushSessions();
  assert.ok(owner);
  const pendingId = app.getState().sessions.find(s => s.id === owner).messages.at(-1).id;
  assert.deepEqual(app.getState().unsentFailures.get(pendingId), {owner, reason:'disk-full'});
  assert.equal(accepted, 0);
  assert.equal(calls.length, 0);
  block = false;
  await app.flushSessions();
  assert.equal(app.getState().unsentFailures.has(pendingId), false);
  assert.equal(calls.length, 0);
  const saved = async () => JSON.parse(await disk.read(owner)).session.messages;
  assert.equal((await saved()).at(-1).unsent, true);
  assert.equal((await saved()).at(-1).requestId, undefined, 'a reload cannot attach to a turn that never started');
  await submit('private draft');
  await app.flushSessions();
  assert.equal(accepted, 1);
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].history, []);
  assert.equal((await saved()).filter(m => m.content === 'private draft').length, 1);
  block = true;
  await submit('abandoned text');
  await app.flushSessions();
  block = false;
  await app.flushSessions();
  await submit('different question');
  await app.flushSessions();
  assert.equal(calls.length, 2);
  assert.equal(calls[1].message, 'different question');
  assert.doesNotMatch(JSON.stringify(calls[1]), /abandoned text/);
  const rejected = (await saved()).find(m => m.content === 'abandoned text');
  const branch = app.branchFrom(rejected.id);
  assert.ok(branch);
  await app.sendMessage('test this branch', { composer: true, target: branch });
  await app.flushSessions();
  assert.equal(calls.length, 3);
  assert.doesNotMatch(JSON.stringify(calls[2]), /abandoned text/);

});

test('a branch cannot capture a question while its first save can still be refused', async t => {
  const { disk, fetch } = profile(t);
  const source = chat('original', 'prior question');
  await disk.save(source.id, JSON.stringify(source));
  const app = await openWindow();
  await app.loadChatsFromHost();
  app.selectSession(source.id);
  const pending = Promise.withResolvers(), release = Promise.withResolvers(), calls = [];
  let deny = true;
  globalThis.fetch = async (url, init) => {
    if (deny && init?.method === 'PUT') {
      pending.resolve();
      await release.promise;
      return Response.json({code:'disk-full'}, {status:507});
    }
    if (url.startsWith('/api/chat/folder')) return Response.json({folder:null});
    if (url === '/api/chat/stream') {
      calls.push(JSON.parse(init.body));
      return new Response('{"type":"done"}\n');
    }
    return fetch(url, init);
  };
  const sending = app.sendMessage('private refused draft', {composer:true, target:source.id});
  await pending.promise;
  const [, question, placeholder] = app.getState().sessions.find(s => s.id === source.id).messages;
  try {
    assert.equal(app.branchFrom(question.id), null);
    assert.equal(app.branchFrom(placeholder.id), null);
    assert.equal(app.getState().activeSession, source.id);
    assert.equal(app.branchLimit(source.id), 1, 'earlier history stays available');
  } finally {
    release.resolve();
    await sending;
    await app.flushSessions();
  }
  deny = false;
  await app.flushSessions();
  const branch = app.branchFrom(question.id);
  assert.ok(branch);
  let allowedAtReceipt = false;
  await app.sendMessage('different topic', {composer:true, target:branch, onAccepted: () => {
    allowedAtReceipt = app.getState().streaming && app.branchLimit(branch) === Infinity;
  }});
  await app.flushSessions();
  assert.ok(allowedAtReceipt, 'a successful write unlocks branching before the reply finishes');
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].history, [{role:'user', content:'prior question'}]);
  assert.doesNotMatch(JSON.stringify(calls[0]), /private refused draft/);
});

test('Ask again stops on a refused write even before connection status is live', async t => {
  const { disk, fetch } = profile(t);
  const original = chat('again', 'original private question');
  original.messages.push({id:'m2', role:'assistant', content:'answer', at:'2026-03-02'});
  await disk.save(original.id, JSON.stringify(original));
  const app = await openWindow();
  await app.loadChatsFromHost();
  app.selectSession(original.id);
  let block = true;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    if (init?.method === 'PUT' && block) return Response.json({code:'disk-full'}, {status:507});
    if (url.startsWith('/api/chat/folder')) return Response.json({folder:null});
    if (url === '/api/chat/stream') {
      calls.push(JSON.parse(init.body));
      return new Response('{"type":"done"}\n');
    }
    return fetch(url,init);
  };
  await app.retryLast('m2');
  await app.flushSessions();
  const id = app.getState().activeSession;
  assert.notEqual(id, original.id);
  assert.equal(calls.length, 0);
  const pendingId = app.getState().sessions.find(s=>s.id===id).messages.at(-1).id;
  assert.deepEqual(app.getState().unsentFailures.get(pendingId), {owner:id,reason:'disk-full'});
  block = false;
  await app.flushSessions();
  await app.sendMessage('a different topic', {composer:true, target:id});
  await app.flushSessions();
  assert.equal(calls.length, 1);
  assert.doesNotMatch(JSON.stringify(calls[0]), /original private question/);
});

test('an unsaved continuation cannot enter the next prompt, even after reopening', async t => {
  const { disk, fetch } = profile(t);
  const old = chat('again','Prior question');
  old.messages.push({id:'m2', role:'assistant', content:'Partial', interrupted:true, at:'2026-03-02'});
  await disk.save(old.id,JSON.stringify(old));
  const app = await openWindow();
  await app.loadChatsFromHost();
  app.selectSession(old.id);
  let denied = true;
  const calls = [];
  globalThis.fetch = async (url, init) => {
    if (denied && init?.method === 'PUT') return Response.json({code:'disk-full'}, {status:507});
    if (url === '/api/chat/stream') {
      calls.push(JSON.parse(init.body));
      return new Response('{"type":"done"}\n');
    }
    return fetch(url,init);
  };
  await app.continueLast();
  await app.flushSessions();
  assert.equal(calls.length,0);
  denied = false;
  await app.flushSessions();
  const saved = JSON.parse(await disk.read(old.id)).session;
  assert.equal(saved.messages.at(-1).unsent,true);
  const reopened = await openWindow();
  await reopened.loadChatsFromHost();
  await reopened.sendMessage('New topic',{composer:true,target:old.id});
  await reopened.flushSessions();
  assert.equal(calls.length,1);
  assert.doesNotMatch(JSON.stringify(calls[0]),/Continue from where/);
  assert.ok(calls[0].history.some(m=>m.content==='Partial'));
});

test('handoff metadata preserves only the selected branch, and reply disclosures survive reload without duplicating rule text', async t => {
  const { disk, fetch } = profile(t);
  const source = chat('s_context', 'ORIGINAL_SCOPE');
  for (let i = 0; i < 53; i++) source.messages.push({ id: 'p' + i, role: i % 2 ? 'user' : 'assistant', content: 'Line ' + i, at: '2026-03-02' });
  source.messages.push(
    { id: 'failed-q', role: 'user', content: 'UNSENT_PRIVATE' },
    { id: 'failed-a', role: 'assistant', content: 'Not sent', unsent: true },
    { id: 'last', role: 'user', content: 'x'.repeat(3200) + 'LATE_CORRECTION' },
    { id: 'future', role: 'assistant', content: 'FUTURE_PRIVATE' },
  );
  await disk.save(source.id, JSON.stringify(source));
  const app = await openWindow();
  await app.loadChatsFromHost();
  app.selectSession(source.id);
  let request;
  const limits = { omitted: 13, clipped: 1, pictures: 0, files: 0 };
  const rule = { id: 'mem_first', source: 'user', scope: 'workspace', updatedAt: '2026-03-01' };
  globalThis.fetch = async (url, init) => {
    if (url.startsWith('/api/chat/folder')) return Response.json({ folder: null });
    if (url !== '/api/chat/stream') return fetch(url, init);
    request = JSON.parse(init.body);
    const data = [
      { type: 'start', agent: true, requestId: request.requestId },
      { type: 'memories-used', requestId: request.requestId, memories: [rule] },
      { type: 'memories-used', requestId: 'wrong', memories: [{ ...rule, id: 'mem_other' }] },
      { type: 'history-omitted', limits },
      { type: 'delta', text: 'Done' }, { type: 'done' },
    ];
    return new Response(data.map(f => JSON.stringify(f)).join('\n') + '\n');
  };
  const branch = app.branchFrom('last');
  assert.ok(branch);
  await app.sendMessage('Current question', { target: branch });
  await app.flushSessions();
  assert.equal(request.history.length, 40);
  assert.equal(request.historyHints.anchor.content, 'ORIGINAL_SCOPE');
  assert.doesNotMatch(JSON.stringify(request), /UNSENT_PRIVATE|FUTURE_PRIVATE/);
  const { agentHistory, conversationHandoff } = await import('../server/agent/handoff.mjs');
  const { history, historyOmitted } = agentHistory(request);
  const carried = conversationHandoff(history, request.message, historyOmitted);
  assert.match(carried.prompt, /ORIGINAL_SCOPE[\s\S]*LATE_CORRECTION[\s\S]*Current question$/);
  const final = JSON.parse(await disk.read(branch)).session.messages.at(-1);
  assert.deepEqual(final.memoriesUsed, [rule]);
  assert.deepEqual(final.handoffLimits, limits);
});

for (const [what, during, press, last, notes] of [
  ['is not confirmed', [], true, {type:'error',message:'The assistant did not confirm that it stopped.',code:'AGENT_STOPPED'}, 1],
  ['was pressed in another window and is not confirmed', [], false, {type:'error',message:'The assistant did not confirm that it stopped.',code:'AGENT_STOPPED',stopAsked:true}, 1],
  ['comes after a further message of the person', [{type:'agent-follow-up',message:{id:'steer-1',text:'and the logs too',at:'2026-03-02T10:00:00.000Z'}},{type:'delta',text:'yes'}], true, {type:'done',finishReason:'aborted',cancelled:true}, 2],
]) test('N69: Stop ' + what + ': every message of that turn is handed on with the word that it was stopped', async t => {
  const {fetch} = profile(t), app = await openWindow(), asked = [], line = f => new TextEncoder().encode(JSON.stringify(f) + '\n');
  await app.loadChatsFromHost();
  const {id} = app.newSession(), over = Promise.withResolvers();
  globalThis.fetch = async (url, init) => {
    if(url === '/api/chat/stop') { over.resolve(); return Response.json({stopped:false,ended:'unconfirmed'}); }
    if(url !== '/api/chat/stream') return fetch(url,init);
    asked.push(JSON.parse(init.body));
    if(asked.length !== 2) return new Response('{"type":"start","agent":true}\n{"type":"delta","text":"fine"}\n{"type":"done"}\n');
    return new Response(new ReadableStream({async start(c) {
      for(const f of [{type:'start',agent:true},{type:'delta',text:'I begin'},...during]) c.enqueue(line(f));
      await over.promise; c.enqueue(line(last)); c.close();
    }}));
  };
  await app.sendMessage('Hello',{target:id});
  const run = app.sendMessage('Delete the old folder',{target:id}), rows = () => app.getState().sessions.find(s=>s.id===id).messages;
  await t.waitFor(() => assert.match(rows().at(-1).content, during.length ? /yes/ : /I begin/), {timeout:10000});
  if(press) app.stopSession(id); else over.resolve();
  await run;
  assert.equal(rows().at(-1).error, last.message, 'the person still reads what happened');
  await app.sendMessage('How are you?',{target:id});
  const NOTE = '[The person stopped this message. Do not carry it out unless they ask again.]\n', told = asked[2].history.filter(m => m.role === 'user').map(m => m.content);
  assert.deepEqual(told, ['Hello', NOTE + 'Delete the old folder', NOTE + 'and the logs too'].slice(0, 1 + notes));
  await app.flushSessions();
});

test('after "continue" the model reads its own words, not the sentence of the app about the length limit; the person still sees it', async t => {
  const {fetch} = profile(t), app = await openWindow(), asked = [];
  await app.loadChatsFromHost();
  const {id} = app.newSession(), key = 'The reply reached its length limit{0} and was cut off. Say “continue” to go on.';
  const cut = {type:'delta',text:'\n\n'+key.replace('{0}',' (4 tokens)'),key,values:[' (4 tokens)'],noteReason:'cut'};
  const answers = [[{type:'delta',text:'one two three and'},cut], [{type:'reasoning',text:'hm'},cut], [{type:'delta',text:'four'}]];
  globalThis.fetch = async (url, init) => {
    if(url !== '/api/chat/stream') return fetch(url,init);
    asked.push(JSON.parse(init.body));
    return new Response([{type:'start'},...answers[asked.length-1],{type:'done',finishReason:'length'}].map(f=>JSON.stringify(f)+'\n').join(''));
  };
  for(const text of ['count','continue','go on']) await app.sendMessage(text,{target:id});
  const replies = n => asked[n].history.filter(m=>m.role==='assistant').map(m=>m.content);
  assert.deepEqual(replies(1),['one two three and']);
  assert.equal(replies(2).length,2); assert.match(replies(2)[1],/length limit/,'a reply without words of its own is not left out: questions and answers keep taking turns');
  assert.match(app.getState().sessions.find(s=>s.id===id).messages[1].content,/^one two three and\n\nThe reply reached its length limit \(4 tokens\)/);
  await app.flushSessions();
});

test('a reply that the end of the app cut off goes with the next message, its end first: the assistant has lost it; a whole reply does not', async t => {
  const {disk, fetch} = profile(t), asked = [], id = 's_cut';
  await disk.save(id, JSON.stringify({ ...chat(id, 'Tell me a story'), messages: [{ id: 'm1', role: 'user', content: 'Tell me a story', at: '2026-03-02' },
    { id: 'm2', role: 'assistant', content: 'Once upon a time ' + 'and on '.repeat(1000) + 'the king said', at: '2026-03-02', agentTurn: true, streaming: true }] }));
  const app = await openWindow(); await app.loadChatsFromHost(); app.selectSession(id);
  globalThis.fetch = async (url, init) => {
    if(url !== '/api/chat/stream') return fetch(url,init);
    asked.push(JSON.parse(init.body));
    return new Response('{"type":"start","agent":true}\n{"type":"delta","text":"stop, and they stopped."}\n{"type":"done"}\n');
  };
  await t.waitFor(() => assert.equal(app.getState().sessions.find(s=>s.id===id)?.messages.length, 2), {timeout:10000});
  await app.continueLast(); await app.sendMessage('Thanks',{target:id});
  const since = n => agentHistory(asked[n]).historySinceAgent;   // the page sends where that talk begins (historyHints)
  const [last, ...more] = since(0); assert.deepEqual(more, [], 'the question is in the session of the assistant already');
  assert.deepEqual([last?.role, last?.interrupted, /^Once upon[^]*and on the king said$/.test(last?.content), asked[0].history.at(-1).interrupted], ['assistant', true, true, true]);   // the host takes its end
  assert.match(asked[0].message, /^Continue from where you left off/); assert.deepEqual(since(1), []);
  await app.flushSessions();
});

test('what was said without the agent since its last reply goes along whole: the host knows how much the model can read', async t => {
  const {disk, fetch} = profile(t), asked = [], id = 's_gap', plan = 'PLAN ' + 'one more point. '.repeat(400) + 'END-PLAN', at = '2026-03-02';
  await disk.save(id, JSON.stringify({ ...chat(id, 'Hello'), messages: [{ id: 'm1', role: 'user', content: 'Hello', at }, { id: 'm2', role: 'assistant', content: 'Hello.', at, agentTurn: true },
    { id: 'p0', role: 'user', content: 'WISH all in Danish', at }, { id: 'p1', role: 'assistant', content: plan, at }, ...Array.from({ length: 14 }, (_, i) => ({ id: 'q' + i, role: i % 2 ? 'assistant' : 'user', content: 'talk ' + i, at }))] }));
  const app = await openWindow(); await app.loadChatsFromHost(); app.selectSession(id);
  globalThis.fetch = async (url, init) => {
    if(url !== '/api/chat/stream') return fetch(url,init);
    asked.push(JSON.parse(init.body));
    return new Response('{"type":"start","agent":true}\n{"type":"delta","text":"fine"}\n{"type":"done"}\n');
  };
  await t.waitFor(() => assert.equal(app.getState().sessions.find(s=>s.id===id)?.messages.length, 18), {timeout:10000});
  await app.sendMessage('Build it by this plan',{target:id});
  const since = agentHistory(asked[0]).historySinceAgent;
  assert.deepEqual([since.length, since[0].content, since[1].content === plan], [16, 'WISH all in Danish', true]);
  await app.flushSessions();
});

test('the call of Stop does not arrive at first: it is sent again, the chat says Stopped only when the host has stopped, and when the app is closed before that, the reply is a stopped one after the start', async t => {
  const {disk, fetch} = profile(t), app = await openWindow(), over = Promise.withResolvers(); let calls = 0;
  await app.loadChatsFromHost();
  const {id} = app.newSession(), reply = (a = app) => { const m = a.getState().sessions.find(s=>s.id===id)?.messages.at(-1); return m && {text:m.content,streaming:!!m.streaming,stopped:!!m.stopped,interrupted:!!m.interrupted,error:m.error}; };
  globalThis.fetch = async (url, init) => {
    if(url === '/api/chat/stop') { calls++; if(calls === 1) throw new TypeError('Failed to fetch'); if(calls === 2) return Response.json({error:'busy'},{status:503}); over.resolve(); return Response.json({stopped:true}); }
    if(url !== '/api/chat/stream') return fetch(url,init);
    return new Response(new ReadableStream({async start(c) {
      const put = f => c.enqueue(new TextEncoder().encode(JSON.stringify(f) + '\n')), gone = Promise.withResolvers(); init.signal.addEventListener('abort', gone.resolve);
      put({type:'start',agent:true}); put({type:'delta',text:'I begin'});
      await Promise.race([over.promise, gone.promise]); if(init.signal.aborted) return c.error(init.signal.reason);
      put({type:'done',finishReason:'aborted',cancelled:true}); c.close();
    }}));
  };
  const run = app.sendMessage('Delete the old folder',{target:id});
  await t.waitFor(() => assert.equal(reply().text,'I begin'), {timeout:10000});
  app.stopSession(id); await t.waitFor(() => assert.equal(calls,1), {timeout:5000}); await new Promise(r => setTimeout(r,200));
  assert.equal(reply().streaming, true, 'the host still works, so nothing says Stopped');
  await t.waitFor(async () => assert.match(JSON.stringify(await disk.read(id)), /I begin/), {timeout:5000});
  const later = await openWindow(); await later.loadChatsFromHost(); later.selectSession(id);   // what a start of the app finds now
  await t.waitFor(() => assert.equal(reply(later)?.text,'I begin'), {timeout:10000});
  assert.deepEqual(reply(later), {text:'I begin',streaming:false,stopped:true,interrupted:false,error:undefined});
  await run; assert.equal(calls,3); assert.deepEqual([reply().streaming,reply().stopped], [false,true]);
  await app.flushSessions();
});

test('the page is loaded again while a message starts, then Stop, and the host has nothing to take over any more: the reply says Stopped, not an error', async t => {
  const {disk, fetch} = profile(t), id = 's_again', at = '2026-03-02', gate = Promise.withResolvers(); let asked = false;
  await disk.save(id, JSON.stringify({ ...chat(id, 'Hello'), messages: [{ id: 'm1', role: 'user', content: 'Hello', at }, { id: 'm2', role: 'assistant', content: '', at, requestId: 'req-again', streaming: true }] }));
  const app = await openWindow(); await app.loadChatsFromHost(); app.selectSession(id); const reply = () => app.getState().sessions.find(s=>s.id===id)?.messages.at(-1);
  await t.waitFor(() => assert.equal(reply()?.interrupted, true), {timeout:10000});
  globalThis.fetch = async (url, init) => {
    if(url === '/api/chat/stop') { gate.resolve(); return Response.json({stopped:false,reason:'turn changed'}); }
    if(url === '/api/chat/attach') { asked = true; await gate.promise; return Response.json({error:'There is no turn to take over.',code:'no-turn'},{status:404}); }
    return fetch(url,init);
  };
  const run = app.sendMessage('', {reattach:id,requestId:'req-again'}); await t.waitFor(() => assert.ok(asked), {timeout:5000});
  app.stopSession(id); await run;
  assert.deepEqual([reply().stopped,!!reply().interrupted,reply().error], [true,false,undefined]); await app.flushSessions();
});

test('N69: a message that was stopped is handed on only with the word that it was stopped; the person sees it as typed',async t => {
  const {fetch} = profile(t), app = await openWindow(), asked = [];
  await app.loadChatsFromHost();
  const {id} = app.newSession();
  globalThis.fetch = async (url, init) => {
    if(url !== '/api/chat/stream') return fetch(url,init);
    const body = JSON.parse(init.body); asked.push(body);
    if(asked.length === 2) return new Promise((_, no) => init.signal.addEventListener('abort', () => no(init.signal.reason)));
    return new Response('{"type":"start","agent":true}\n{"type":"delta","text":"fine"}\n{"type":"done"}\n');
  };
  await app.sendMessage('Hello',{target:id});
  const run = app.sendMessage('Delete the old folder',{target:id});
  await t.waitFor(() => assert.equal(asked.length,2), {timeout:10000});
  app.stopSession(id); await run;
  await app.sendMessage('How are you?',{target:id});
  const NOTE = '[The person stopped this message. Do not carry it out unless they ask again.]\n';
  for(const list of [asked[2].history, agentHistory(asked[2]).history]) assert.equal(list.find(m => m.content.includes('Delete'))?.content, NOTE + 'Delete the old folder');
  assert.ok(!asked[2].history.some(m => m.content.includes('Hello') && m.content.includes(NOTE)));
  assert.equal(asked[2].message,'How are you?');
  assert.deepEqual(app.getState().sessions.find(s=>s.id===id).messages.filter(m=>m.role==='user').map(m=>m.content),['Hello','Delete the old folder','How are you?']);
  await app.flushSessions();
});
