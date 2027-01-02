/**
 * #3604 / #3603: the chat list is saved at most once a second and only the chats that changed are sent.
 * #5192: nothing is ever cut out of a saved chat. Chats are files on the host (owner decision 11-04): big chats, restart, the move from the
 * browser's two old layouts, a full disk, a host that is away, two windows.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createChatStore, realIo } from '../server/chat-store.mjs';
import { sameInterruptedSnapshot } from '../server/interrupted-snapshot.mjs';
import { storeTransport, installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));

async function bundle(entry, plugins = []) {
  const result = await build({
    entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins,
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

const persist = await bundle('../src/lib/session-persist.ts');
const sync = await bundle('../src/lib/chat-sync.ts');
const { createSessionWriter, serializeSession, readBrowserSessions, exportSessions, TransportError, LEGACY_SESSIONS_KEY, SESSION_INDEX_KEY, SESSION_KEY_PREFIX, HOST_FLAG_KEY, PENDING_KEY } = persist;
const { hydrateChats, keepLastMomentCopy, takeLastMomentCopy } = sync;

/** A Storage with a quota, like the browser's. */
function fakeStorage(limit = Infinity) {
  const map = new Map();
  const used = () => [...map].reduce((n, [k, v]) => n + k.length + v.length, 0);
  return {
    map,
    get length() { return map.size; },
    key: (i) => [...map.keys()][i] ?? null,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    removeItem: (k) => { map.delete(k); },
    setItem(k, v) {
      const before = map.has(k) ? k.length + map.get(k).length : 0;
      if (used() - before + k.length + String(v).length > limit) { const e = new Error('The quota has been exceeded.'); e.name = 'QuotaExceededError'; throw e; }
      map.set(k, String(v));
    },
  };
}
const chat = (id, n, len, extra = {}) => ({
  id, title: `Chat ${id}`, createdAt: `2026-11-0${(id.charCodeAt(0) % 8) + 1}`, updatedAt: id, workspace: 'C:/w', tokensIn: 0, tokensOut: 0,
  messages: Array.from({ length: n }, (_, i) => ({ id: `${id}-m${i}`, role: i % 2 ? 'assistant' : 'user', content: `${id}:${i}:` + String.fromCharCode(97 + (i % 26)).repeat(len) })),
  ...extra,
});
const host = (io = realIo) => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-persist-'));
  const store = createChatStore({ dir, io });
  const state = { offline: false };
  const transport = storeTransport(store, TransportError, state);
  return { dir, store, state, transport, reopen: () => createChatStore({ dir }), done: () => rmSync(dir, { recursive: true, force: true }) };
};
const writerOn = (h, opts = {}) => createSessionWriter({ transport: h.transport, ...opts });
const saveAll = async (h, sessions, opts) => { const w = writerOn(h, opts); w.schedule(sessions); await w.flush(); return w; };
const fromHost = async (h) => { const out = []; for (const e of h.reopen().list().chats) out.push(JSON.parse(await h.reopen().read(e.id)).session); return out; };

test('a dispatch after the last hydration pass waits for its own checkpoint before flush resolves', async () => {
  const h = host();
  try {
    for (let delay = 0; delay < 4; delay++) {
      const writer = writerOn(h, { enabled: false });
      const question = chat('s_first_' + delay, 2, 10);
      writer.schedule([]);
      writer.enable();
      // Dispatch immediately, during hydration, during cleanup or after the pass.
      for (let tick = 0; tick < delay; tick++) await Promise.resolve();
      writer.schedule([question]);
      await writer.flush();
      assert.equal(writer.hasPending(), false);
      assert.equal(writer.rev(question.id), 1);
      assert.deepEqual(JSON.parse(await h.store.read(question.id)).session, question);
    }
  } finally { h.done(); }
});

test('2,000 schedules inside a second produce one save, and the newest state wins', async (t) => {
  const h = host();
  try {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let puts = 0;
    const put = h.transport.put;
    h.transport.put = (...a) => { puts++; return put(...a); };
    const writer = writerOn(h, { delayMs: 1_000 });
    for (let i = 0; i < 2_000; i++) writer.schedule([{ id: 's1', seq: i, messages: [] }]);
    assert.equal(puts, 0, 'nothing is sent synchronously');
    t.mock.timers.tick(1_000);
    await writer.flush();
    assert.equal(puts, 1);
    assert.equal((await fromHost(h))[0].seq, 1_999);
    writer.schedule([{ id: 's1', seq: 2_000, messages: [] }]);
    await writer.flush();
    assert.equal(puts, 2);
    assert.equal((await fromHost(h))[0].seq, 2_000);
    await writer.flush();
    assert.equal(puts, 2, 'a flush with nothing pending sends nothing');
  } finally { h.done(); }
});

test('only the chat that changed is serialised and sent again', async () => {
  const h = host();
  try {
    const seen = [], sent = [];
    const put = h.transport.put;
    h.transport.put = (id, ...a) => { sent.push(id); return put(id, ...a); };
    const writer = writerOn(h, { onSerialize: (s) => seen.push(s.id) });
    const a = { id: 'a', updatedAt: '1', messages: [{ id: 'm', content: 'x'.repeat(1000) }] };
    const b = { id: 'b', updatedAt: '2', messages: [] };
    writer.schedule([a, b]); await writer.flush();
    assert.deepEqual(seen.sort(), ['a', 'b']);
    seen.length = 0; sent.length = 0;
    for (let i = 0; i < 50; i++) { writer.schedule([a, { ...b, title: `t${i}` }]); await writer.flush(); }
    assert.equal(seen.filter((id) => id === 'a').length, 0, 'the untouched chat is never stringified again');
    assert.equal(sent.filter((id) => id === 'a').length, 0, 'the untouched chat is never sent again');
    assert.equal(sent.filter((id) => id === 'b').length, 50);
    assert.equal(h.reopen().list().chats.length, 2);
  } finally { h.done(); }
});

/* #5192: the register's own numbers. Twelve messages of 140,000 characters went through the real serializer and six came back. */
test('#5192: 12 messages of 140,000 characters are saved and restored whole, twice over (save, restart, save, restart)', async () => {
  const h = host();
  try {
    const original = chat('s_a', 12, 140_000);
    const before = JSON.stringify(original);
    await saveAll(h, [original]);
    const first = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [] });
    assert.equal(first.sessions.length, 1);
    assert.equal(first.sessions[0].messages.length, 12, 'all twelve messages come back');
    assert.equal(JSON.stringify(first.sessions[0]), before, 'byte for byte after one restart');
    const w = createSessionWriter({ transport: h.transport, known: first.revs });
    first.sessions.forEach((s) => w.adopt(s, first.revs.get(s.id)));
    w.schedule([{ ...first.sessions[0], title: 'renamed' }]); await w.flush();
    const second = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [] });
    assert.equal(JSON.stringify({ ...second.sessions[0], title: original.title }), before, 'byte for byte after two restarts (apart from the rename)');
    assert.equal(JSON.stringify(original), before, 'the chat in memory was not changed');
  } finally { h.done(); }
});

test('#5192: far more text than the browser could hold (over 10 MB) keeps every chat and every message', async () => {
  const h = host();
  try {
    const chats = ['a', 'b', 'c', 'd', 'e', 'f', 'g'].map((id, i) => chat(`s_${id}`, 8, 100_000, { updatedAt: String(i) }));
    const total = chats.reduce((n, c) => n + JSON.stringify(c).length, 0);
    assert.ok(total > 5_000_000, `fixture is ${total} characters`);
    chats.push({ id: 's_big', createdAt: '2026-11-01', updatedAt: 'z', messages: [{ id: '1', role: 'user', content: 'p'.repeat(250_000) }, { id: '2', role: 'assistant', content: 'ok', tools: [{ name: 'read', result: 'y'.repeat(6_000_000) }] }] });
    await saveAll(h, chats);
    const back = await fromHost(h);
    assert.equal(back.length, chats.length);
    for (const c of chats) assert.equal(JSON.stringify(back.find((s) => s.id === c.id)), JSON.stringify(c));
    assert.equal(serializeSession(chats[0]), JSON.stringify(chats[0]));
    assert.ok(!JSON.stringify(back).includes('shortened'));
  } finally { h.done(); }
});

test('a full disk is reported as such: the chat keeps its last file, the others still save, the unsaved chat is offered whole, and it saves by itself when there is room', async () => {
  let full = false;
  const h = host({ ...realIo, async writeFile(path, data) { if (full && /s_b\.json/.test(path)) throw Object.assign(new Error('no space left on device'), { code: 'ENOSPC' }); return realIo.writeFile(path, data); } });
  try {
    const results = [];
    const writer = writerOn(h, { onResult: (r) => results.push(r), retryMs: 5 });
    const small = chat('s_s', 2, 100), big = chat('s_b', 4, 1_000);
    writer.schedule([small, big]); await writer.flush();
    assert.equal(results.at(-1).ok, true);
    const goodCopy = await h.reopen().read('s_b');
    full = true;
    const grown = { ...big, messages: [...big.messages, { id: 'b-big', role: 'user', content: 'g'.repeat(5_000) }] };
    const fresh = chat('s_n', 2, 100);
    writer.schedule([fresh, small, grown]); const r = await writer.flush();
    assert.equal(r.ok, false);
    assert.deepEqual(r.failed.map((f) => [f.id, f.reason]), [['s_b', 'disk-full']]);
    assert.equal(await h.reopen().read('s_b'), goodCopy, 'the last file of the chat is untouched');
    assert.ok(await h.reopen().read('s_n'), 'the other chats are still saved');
    assert.deepEqual(writer.unsaved().map((s) => s.id), ['s_b']);
    assert.equal(JSON.parse(exportSessions(writer.unsaved()))[0].messages.length, 5, 'the unsaved chat is complete');
    // room is made; the retry saves the chat without being asked again
    full = false;
    for (let i = 0; i < 200 && writer.unsaved().length; i++) await new Promise((res) => setTimeout(res, 10));
    assert.equal(writer.unsaved().length, 0, 'saved by itself');
    assert.equal(results.at(-1).ok, true);
    assert.equal(JSON.parse(await h.reopen().read('s_b')).session.messages.length, 5);
  } finally { h.done(); }
});

test('a refused write (no permission) is reported as permission; a host that is away is reported as offline and caught up when it is back', async () => {
  let denied = true;
  const h = host({ ...realIo, async writeFile(path, data) { if (denied) throw Object.assign(new Error('access denied'), { code: 'EACCES' }); return realIo.writeFile(path, data); } });
  try {
    const results = [];
    const writer = writerOn(h, { onResult: (r) => results.push(r), retryMs: 5 });
    writer.schedule([chat('s_p', 1, 5)]); await writer.flush();
    assert.equal(results.at(-1).failed[0].reason, 'permission');
    denied = false; h.state.offline = true;
    for (let i = 0; i < 100 && results.length < 3; i++) await new Promise((res) => setTimeout(res, 10));
    assert.equal(results.at(-1).failed[0].reason, 'offline', 'a host that does not answer is not a disk problem');
    h.state.offline = false;
    for (let i = 0; i < 200 && writer.unsaved().length; i++) await new Promise((res) => setTimeout(res, 10));
    assert.equal(writer.unsaved().length, 0);
    assert.equal(h.reopen().list().chats.length, 1);
  } finally { h.done(); }
});

test('only explicit deletes remove files, even when a scheduled snapshot is empty; writes start at enable', async () => {
  const h = host();
  try {
    await h.store.save('s_other_window', JSON.stringify(chat('s_other_window', 1, 5)));
    const a = chat('s_a', 1, 5), b = chat('s_b', 1, 5);
    const writer = writerOn(h, { enabled: false });
    writer.schedule([a, b]); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id), ['s_other_window'], 'off: nothing is sent');
    writer.enable(); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b', 's_other_window']);
    writer.schedule([a]); await writer.flush();
    writer.schedule([]); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b', 's_other_window']);
    writer.queueDelete('s_b');
    writer.schedule([a]); await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_other_window']);
    writer.queueDelete('s_a');
    h.state.offline = true;
    writer.schedule([]); await writer.flush();
    assert.ok(h.reopen().list().chats.some(c => c.id === 's_a'));
    h.state.offline = false;
    await writer.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id), ['s_other_window'], 'the explicit delete is retried');
  } finally { h.done(); }
});

/* The move from the browser's storage */
function browserWith({ legacy = [], perChat = [], order = [] } = {}) {
  const storage = fakeStorage();
  if (legacy.length) storage.setItem(LEGACY_SESSIONS_KEY, JSON.stringify(legacy));
  for (const c of perChat) storage.setItem(`${SESSION_KEY_PREFIX}${c.id}`, JSON.stringify(c));
  if (order.length) storage.setItem(SESSION_INDEX_KEY, JSON.stringify({ v: 2, ids: order }));
  return storage;
}
const snapshot = (storage) => JSON.stringify([...storage.map].sort());

test('the browser\'s chats move to the host from both old layouts (the 0.2.10 list and the per-chat entries), once, and the browser copy is left as it is', async () => {
  const h = host();
  try {
    const legacyOnly = chat('s_old', 12, 140_000), both = chat('s_both', 3, 100, { title: 'old list' });
    const bothNewer = chat('s_both', 5, 100, { title: 'per-chat entry' }), perChatOnly = chat('s_new', 2, 100);
    const browser = browserWith({ legacy: [legacyOnly, both], perChat: [bothNewer, perChatOnly], order: ['s_new', 's_both'] });
    const before = snapshot(browser);
    const read = readBrowserSessions(browser);
    assert.deepEqual(read.sessions.map((s) => s.id), ['s_new', 's_both', 's_old']);
    assert.equal(read.sessions.find((s) => s.id === 's_both').title, 'per-chat entry', 'the per-chat entry wins where a chat is in both');
    const result = await hydrateChats({ transport: h.transport, browser, current: read.sessions });
    assert.equal(result.moved, 3);
    assert.equal(result.failed.length, 0);
    assert.equal(browser.getItem(HOST_FLAG_KEY), '1');
    const onHost = Object.fromEntries((await fromHost(h)).map((s) => [s.id, s]));
    assert.equal(JSON.stringify(onHost.s_old), JSON.stringify(legacyOnly), 'the big chat arrived whole');
    assert.equal(onHost.s_both.title, 'per-chat entry');
    assert.deepEqual(result.sessions.map((s) => s.id).sort(), ['s_both', 's_new', 's_old']);
    const after = new Map(browser.map); after.delete(HOST_FLAG_KEY);
    assert.equal(JSON.stringify([...after].sort()), before, 'the browser copy is untouched (it stays as a fallback for one release)');
    // later: the person deletes a chat on the host; the next start does not bring it back from the browser copy
    await h.store.remove('s_old');
    const again = await hydrateChats({ transport: h.transport, browser, current: [] });
    assert.equal(again.moved, 0);
    assert.deepEqual(again.sessions.map((s) => s.id).sort(), ['s_both', 's_new']);
  } finally { h.done(); }
});

test('a move that the host refuses (disk full) is not flagged as done, keeps the chats in the page, and is tried again at the next start', async () => {
  let full = true;
  const h = host({ ...realIo, async writeFile(path, data) { if (full && /s_x\.json/.test(path)) throw Object.assign(new Error('no space'), { code: 'ENOSPC' }); return realIo.writeFile(path, data); } });
  try {
    const browser = browserWith({ legacy: [chat('s_x', 3, 50), chat('s_y', 2, 50)] });
    const current = readBrowserSessions(browser).sessions;
    const first = await hydrateChats({ transport: h.transport, browser, current });
    assert.equal(first.failed.length, 1);
    assert.equal(browser.getItem(HOST_FLAG_KEY), null, 'not done');
    assert.deepEqual(first.sessions.map((s) => s.id).sort(), ['s_x', 's_y'], 'the chat the host refused is still shown');
    full = false;
    const second = await hydrateChats({ transport: h.transport, browser, current: first.sessions });
    assert.equal(second.failed.length, 0);
    assert.equal(browser.getItem(HOST_FLAG_KEY), '1');
    assert.deepEqual((await fromHost(h)).map((s) => s.id).sort(), ['s_x', 's_y']);
  } finally { h.done(); }
});

test('a host that is not answering at start leaves the page with what it has and moves nothing', async () => {
  const h = host();
  try {
    h.state.offline = true;
    const browser = browserWith({ legacy: [chat('s_a', 1, 5)] });
    const current = readBrowserSessions(browser).sessions;
    const result = await hydrateChats({ transport: h.transport, browser, current });
    assert.equal(result.offline, true);
    assert.deepEqual(result.sessions, current);
    assert.equal(browser.getItem(HOST_FLAG_KEY), null);
  } finally { h.done(); }
});

test('the last-moment copy survives hydration until the host confirms the save', async () => {
  const h = host();
  try {
    const browser = fakeStorage();
    await saveAll(h, [chat('s_a', 2, 10, { updatedAt: '2026-11-04T10:00:00Z' })]);
    const unsaved = [chat('s_a', 4, 10, { updatedAt: '2026-11-04T10:05:00Z' }), chat('s_b', 1, 10, { updatedAt: '2026-11-04T10:06:00Z' })];
    assert.equal(keepLastMomentCopy(browser, unsaved), true);
    const result = await hydrateChats({ transport: h.transport, browser, current: [] });
    assert.deepEqual(result.recovered.sort(), ['s_a', 's_b']);
    assert.equal(result.sessions.find((s) => s.id === 's_a').messages.length, 4);
    assert.equal(browser.getItem(PENDING_KEY), JSON.stringify(unsaved));
    assert.equal(result.pending, browser.getItem(PENDING_KEY));
    browser.removeItem(PENDING_KEY);
    // an older copy than the host's file is dropped
    keepLastMomentCopy(browser, [chat('s_a', 1, 10, { updatedAt: '2026-11-01T00:00:00Z' })]);
    const older = takeLastMomentCopy(browser, [chat('s_a', 4, 10, { updatedAt: '2026-11-04T10:05:00Z' })], new Map());
    assert.deepEqual(older.ids, []);
    // a copy that does not fit the browser is not an error
    assert.equal(keepLastMomentCopy(fakeStorage(10), unsaved), false);
  } finally { h.done(); }
});

test('two windows on one host keep their own chats and preserve conflicting edits without retrying a stale revision', async () => {
  const h = host();
  try {
    const a = createSessionWriter({ transport: h.transport });
    const b = createSessionWriter({ transport: h.transport });
    const chatA = chat('s_a', 2, 10), chatB = chat('s_b', 2, 10);
    a.schedule([chatA]); await a.flush();
    b.schedule([chatB]); await b.flush();
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b']);
    // window B opens chat A (rev 1) and keeps its copy; window A then saves a longer chat A, then B saves from its older copy
    const opened = await h.transport.get('s_a');
    b.adopt(opened.session, opened.rev);
    const other = await h.transport.get('s_b');
    a.adopt(other.session, other.rev);
    const longer = chat('s_a', 6, 10);
    a.schedule([longer, chatB]); await a.flush();
    b.schedule([{ ...opened.session, title: 'edited in window B' }, chatB]); const r = await b.flush();
    assert.equal(r.ok, false);
    assert.equal(r.failed[0].reason, 'conflict');
    assert.equal(b.unsaved()[0].title, 'edited in window B');
    assert.deepEqual(JSON.parse(await h.reopen().read('s_a')).session, longer);
    await b.flush();
    assert.equal((await h.store.listVersions('s_a')).length, 1, 'a stale write does not repeat on flush');
    b.adopt(longer, 2);
    b.schedule([longer, chatB]);
    assert.equal((await b.flush()).ok, true);
    assert.deepEqual(b.unsaved(), []);
    assert.deepEqual(h.reopen().list().chats.map((c) => c.id).sort(), ['s_a', 's_b']);
  } finally { h.done(); }
});

test('a stale window reading a conversation and observing a stream cannot publish, including on pagehide', async () => {
  const h = host();
  try {
    const writer = writerOn(h);
    const old = chat('s_read', 2, 10, { updatedAt: '2026-11-01T10:00:00Z' });
    const current = chat('s_read', 4, 10, { updatedAt: '2026-11-01T11:00:00Z' });
    await h.store.save(old.id, serializeSession(old));
    writer.adopt(old, 1);
    await h.store.save(current.id, serializeSession(current), { baseRev: 1 });
    const read = writer.markRead(old, '2026-12-01T10:00:00Z');
    assert.equal(read.lastReadAt, old.updatedAt);
    assert.equal(writer.dirty(read), false);
    writer.schedule([read]);
    assert.equal((await writer.flush()).written, 0);
    const following = { ...old, messages: [...current.messages, { content: 'preview' }] };
    writer.suspend(old.id, true);
    writer.schedule([following]);
    assert.equal(writer.dirty(following), false);
    assert.deepEqual(writer.notOnHost([following]), []);
    assert.deepEqual(writer.unsaved(), []);
    writer.suspend(old.id, false);
    assert.equal((await writer.flush()).written, 0);
    assert.deepEqual(JSON.parse(await h.store.read(old.id)).session, current);
    assert.deepEqual(h.store.list().conflicts, []);
  } finally { h.done(); }
});

test('a stale delete is reported once, never deletes attached files, and does not erase the host’s newer transcript', async () => {
  const h = host();
  try {
    const old = chat('s_read', 2, 10), current = chat('s_read', 4, 10);
    await saveAll(h, [old]);
    const writer = writerOn(h);
    writer.adopt(old, 1);
    await h.store.save(current.id, serializeSession(current), { baseRev: 1 });
    let cleanups = 0;
    writer.queueDelete(old.id, () => { cleanups++; });
    writer.schedule([]);
    const result = await writer.flush();
    assert.equal(result.ok, false);
    assert.equal(result.failed[0].deleted, true);
    assert.equal(result.failed[0].reason, 'conflict');
    assert.equal(writer.deleting(old.id), false);
    assert.equal(cleanups, 0);
    assert.deepEqual(JSON.parse(await h.store.read(old.id)).session, current);
    writer.adopt(current, 2);
    writer.queueDelete(old.id, () => { cleanups++; });
    writer.schedule([]);
    assert.equal((await writer.flush()).ok, true);
    assert.equal(cleanups, 1);
  } finally { h.done(); }
});

test('failed priority reads, other read errors, missing IDs and mismatched responses leave every readable chat visible', async () => {
  const h = host();
  try {
    await saveAll(h, Array.from({ length: 15 }, (_, i) => chat('s_' + i, 2, 10)));
    const get = h.transport.get;
    h.transport.get = async id => {
      if (id === 's_1' || id === 's_3') throw new TransportError('Read failed', 500);
      if (id === 's_4') return null;
      if (id === 's_5') return get('s_6');
      return get(id);
    };
    const result = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [],
      priority: { id: 's_1', show: () => assert.fail('the unavailable chat should never be published') } });
    assert.equal(result.offline, false);
    assert.deepEqual(result.readFailures.sort(), ['s_1', 's_3', 's_4', 's_5']);
    assert.equal(result.sessions.length, 11);
    assert.equal(result.revs.size, 11);
    assert.equal(new Set(result.sessions.map(s => s.id)).size, 11);
    h.transport.get = get;
    const retry = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: result.sessions });
    assert.equal(retry.sessions.length, 15);
    assert.deepEqual(retry.readFailures, []);
  } finally { h.done(); }
});

test('last-moment recovery carries the original base revision through to the next save', async () => {
  const h = host();
  try {
    const browser = fakeStorage();
    const first = chat('s_x', 2, 10), second = chat('s_x', 4, 10);
    await saveAll(h, [first]);
    keepLastMomentCopy(browser, [second], () => 1);
    const result = await hydrateChats({ transport: h.transport, browser, current: [] });
    assert.deepEqual(result.recovered, ['s_x']);
    assert.equal(result.recoveryBases.get('s_x'), 1);
    const writer = writerOn(h);
    writer.recover('s_x', result.recoveryBases.get('s_x'));
    writer.schedule(result.sessions);
    assert.equal((await writer.flush()).ok, true);
    assert.deepEqual(JSON.parse(await h.store.read('s_x')).session, second);
  } finally { h.done(); }
});

test('a disconnect after a streaming save adopts the confirmed revision and the reattached answer survives restart', async () => {
  const h = host();
  try {
    const browser = fakeStorage();
    const base = chat('s_reload', 2, 4, { updatedAt: '2026-12-26T13:34:01.051Z' });
    const [question, answer] = base.messages;
    const partial = { ...answer, requestId: 'req_1', agentTurn: true, streaming: true,
      content: 'const ', reasoning: 'Reviewing…', progressAt: 1798292043024 };
    const saved = { ...base, updatedAt: '2026-12-26T13:34:03.024Z', messages: [question, partial] };
    const closing = { ...saved, updatedAt: '2026-12-26T13:34:03.057Z', lastReadAt: '2026-12-26T13:34:03.057Z',
      messages: [question, { ...partial, streaming: false, interrupted: true, completedAt: null, error: 'network error' }] };
    await saveAll(h, [base]);
    keepLastMomentCopy(browser, [closing], () => 1);
    await h.transport.put(base.id, JSON.stringify(saved), 1);
    const result = await hydrateChats({ transport: h.transport, browser, current: [] });
    assert.deepEqual(result.recovered, []);
    assert.equal(result.revs.get(base.id), 2);
    assert.deepEqual(result.sessions, [saved]);
    const writer = writerOn(h);
    writer.adopt(result.sessions[0], result.revs.get(base.id));
    const complete = { ...saved, messages: [question, { ...partial, streaming: false, completedAt: Date.now(), content: 'const answer = 42;' }] };
    writer.schedule([complete]);
    assert.equal((await writer.flush()).ok, true);
    assert.deepEqual(await fromHost(h), [complete]);
    assert.deepEqual(await h.store.listVersions(base.id), []);
  } finally { h.done(); }
});

test('a late checkpoint receipt cannot leave a streaming row behind a follow-up after a refused attach', async t => {
  const { openChatStore } = await import('../server/chat-library.mjs');
  const dir = mkdtempSync(join(tmpdir(), 'strata-late-checkpoint-'));
  const db = await openChatStore({dir});
  t.after(async () => { await db.close(); rmSync(dir, {recursive:true, force:true}); });
  const initial = chat('s_late', 2, 6, { updatedAt:'2026-12-26T13:34:03.024Z' });
  const [question, answer] = initial.messages;
  const live = { ...answer, requestId:'turn-1', streaming:true };
  const interrupted = { ...live, streaming:false, interrupted:true, completedAt:null, error:'network error' };
  const closing = { ...initial, messages:[question, interrupted] };
  await db.save(initial.id, JSON.stringify(initial), {baseRev:0});
  await db.save(initial.id, JSON.stringify({...initial, messages:[question,live]}), {baseRev:1});
  const starts = [];
  const transport = sync.createHttpTransport(async (path, {method, headers, body}) => {
    if (method === 'GET') return Response.json(db.list());
    starts.push(JSON.parse(body).from);
    return Response.json(await db.save(initial.id, body, {
      delta:headers['x-strata-delta'] === '1', baseRev:Number(headers['x-strata-base-rev']),
      operationId:headers['x-strata-operation-id'],
    }));
  });
  await transport.list();
  const writer = createSessionWriter({transport});
  writer.recover(initial.id, 1);
  const save = async row => {
    writer.schedule([row]);
    assert.equal((await writer.flush()).ok, true);
  };
  await save(closing);
  assert.equal(writer.rev(initial.id), 2);
  assert.equal(writer.dirty(closing), false);
  assert.equal(JSON.parse(await db.read(initial.id)).session.messages.at(-1).streaming, true);
  // The host no longer has the request. No resumed frame replaced the interrupted row.
  const followUp = { ...closing, messages:[...closing.messages, {id:'next',role:'user',content:'next question'}] };
  await save(followUp);
  const final = { ...followUp, messages:[...followUp.messages, {id:'last',role:'assistant',content:'done'}] };
  await save(final);
  assert.deepEqual(starts, [0,0,3], 'only the first edit after the preserved checkpoint needs a full write');
  assert.deepEqual(JSON.parse(await db.read(initial.id)).session.messages, final.messages);
  assert.deepEqual(db.list().conflicts, []);
});

test('matching a streaming checkpoint never discards changed history, pending input, tool work or a different request', () => {
  const saved = chat('s_owned', 2, 6, { updatedAt: '2026-12-26T13:34:03.024Z' });
  const [user, reply] = saved.messages;
  Object.assign(reply, { requestId: 'req_1', streaming: true, reasoning: 'thinking' });
  assert.equal(sameInterruptedSnapshot(saved, saved), true);
  const copy = { ...saved, updatedAt: '2026-12-26T13:34:03.057Z' };
  const changed = patch => ({ ...copy, messages: [user, { ...reply, ...patch }] });
  assert.equal(sameInterruptedSnapshot(copy, changed({ streaming: false })), false);
  assert.equal(sameInterruptedSnapshot(
    changed({ streaming:false, interrupted:true, error:'network error', reasoningMs:1207 }),
    changed({ reasoningStartedAt:1798292231697 })), true);
  for (const other of [
    { ...copy, messages: [{ ...user, content: 'changed question' }, reply] },
    { ...copy, title: 'renamed elsewhere' },
    { ...copy, waitingInputs: [{ id: 'later', text: 'do this next' }] },
    changed({ content: reply.content + 'more' }), changed({ reasoning: 'more' }),
    changed({ tools: [{ id: 'tool', state: 'done' }] }), changed({ id: 'other' }),
    changed({ requestId: 'req_2' }), changed({ requestId: undefined }),
    changed({ stopped: true }), changed({ unsent: true }), changed({ completedAt: 1 }),
  ]) {
    assert.equal(sameInterruptedSnapshot(other, saved), false);
    const browser = fakeStorage();
    keepLastMomentCopy(browser, [other], () => 1);
    const result = takeLastMomentCopy(browser, [saved], new Map([[saved.id, 2]]));
    assert.deepEqual(result.ids, [saved.id]);
    assert.equal(result.bases.get(saved.id), 1);
  }
});

/* End to end through the real store: a 1,500-token streamed answer, the host's files, a restart. */
test('a streamed answer of 1,500 tokens is a handful of saves to the host, the final text is on disk, and a restart brings it back', async () => {
  const h = host();
  const fake = installFakeHostFetch(h.store);
  try {
    globalThis.window ??= globalThis;
    globalThis.document ??= { addEventListener() {}, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
    const memory = new Map();
    globalThis.localStorage = {
      get length() { return memory.size; }, key: (i) => [...memory.keys()][i] ?? null,
      getItem: (k) => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: (k) => memory.delete(k),
    };
    globalThis.navigator ??= { language: 'en' };
    globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
    const TOKENS = 1_500;
    const mockClient = {
      name: 'mock-client',
      setup(b) {
        b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
        b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
          loader: 'js',
          contents: `
            export class ApiError extends Error {}
            const reject = async () => { throw new Error('offline'); };
            export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
            export function onEvent() { return () => {}; }
            export async function streamPost(path, body, onFrame) {
              onFrame({ type: 'start', model: 'm', contextMax: 8192, requestId: 'r1' });
              for (let i = 0; i < ${TOKENS}; i++) onFrame({ type: 'delta', text: 'word ' });
              onFrame({ type: 'done', tokensIn: 10, tokensOut: ${TOKENS}, durationMs: 100, usageSource: 'reported' });
            }`,
        }));
      },
    };
    const store = await bundle('../src/lib/store.ts', [mockClient]);
    await store.loadChatsFromHost();   // the first read of the host's chats (bootstrap does this first; here the rest of it is mocked away)
    const before = fake.calls.filter((c) => c.method === 'PUT').length;
    await store.sendMessage('Write a long answer');
    await store.flushSessions();
    const puts = fake.calls.filter((c) => c.method === 'PUT').length - before;
    assert.ok(puts >= 1 && puts <= 6, `a 1,500-token answer sent the chat ${puts} times`);
    assert.ok(fake.calls.filter((c) => c.method === 'PUT').every((c) => c.headers['x-strata-client'] && c.headers['x-strata-window']), 'every save names the page and the window');
    const saved = (await fromHost(h)).find((s) => s.messages.some((m) => m.role === 'assistant'));
    const answer = saved.messages.find((m) => m.role === 'assistant');
    assert.ok(answer.content.length >= TOKENS * 5 - 10, 'the finished answer is what is on disk');
    assert.equal(answer.streaming, false);
    assert.equal([...memory.keys()].filter((k) => k.startsWith('strata.session')).length, 0, 'nothing is written to the browser storage any more');
  } finally { fake.restore(); h.done(); }
});

// #5923: a reply streamed into a big chat rewrote the whole chat once a second (about 1 MB/s for a 1 MB chat, growing with the chat).
// The wait before a scheduled save now grows with the size of the chats that changed; small chats still save within a second, and a
// turn's end (flush) saves at once.
const countingTransport = () => { const t = { bytes: 0, puts: 0, rev: 0 }; t.put = async (id, text) => { t.bytes += text.length; t.puts++; t.last = text; return { rev: ++t.rev }; }; t.remove = async () => {}; return t; };
async function streamFor(t, writer, base, seconds) {
  let s = base;
  for (let ms = 0; ms < seconds * 1000; ms += 100) {
    s = { ...s, messages: [...s.messages.slice(0, -1), { ...s.messages.at(-1), content: s.messages.at(-1).content + 'tok ' }] };
    writer.schedule([s]);
    t.mock.timers.tick(100);
    for (let i = 0; i < 3; i++) await new Promise(r => setImmediate(r));
  }
  return s;
}

test('#5923: a reply streamed for a minute into a 1 MB chat writes about 12 MB (a save at least every 5 s), not 60; a small chat still saves within a second; the turn end saves at once', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const big = chat('big', 20, 50_000);
  const tr1 = countingTransport();
  const w1 = createSessionWriter({ transport: tr1 });
  w1.adopt(big, 1);
  const last = await streamFor(t, w1, big, 60);
  const size = serializeSession(big).length;
  assert.ok(size > 1_000_000, String(size));
  assert.ok(tr1.bytes <= 13 * size, `a minute of streaming wrote ${(tr1.bytes / 1e6).toFixed(1)} MB for a ${(size / 1e6).toFixed(1)} MB chat (${tr1.puts} saves)`);
  assert.ok(tr1.puts >= 11, `saved at least every 5 s while the reply streams (${tr1.puts} saves)`);
  t.diagnostic(`one minute: ${tr1.puts} saves, ${(tr1.bytes / 1e6).toFixed(1)} MB for a ${(size / 1e6).toFixed(2)} MB chat`);
  const end = { ...last, messages: [...last.messages.slice(0, -1), { ...last.messages.at(-1), content: last.messages.at(-1).content + 'done.' }] };
  w1.schedule([end]);
  await w1.flush();
  assert.equal(JSON.parse(tr1.last).messages.at(-1).content, end.messages.at(-1).content, 'the turn end saves the newest state at once');

  const small = chat('small', 4, 200);
  const tr2 = countingTransport();
  const w2 = createSessionWriter({ transport: tr2 });
  w2.adopt(small, 1);
  await streamFor(t, w2, small, 3);
  assert.ok(tr2.puts >= 2, `a small chat saves about once a second (${tr2.puts} saves in 3 s)`);
});

test('the chat library gets only the new part of a chat: the wait before the next save grows with that part', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const rest = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
  const waited = async size => {
    let puts = 0; const w = createSessionWriter({ transport: { incremental: () => true, async put(_id, _text, rev) { puts++; return { rev: rev + 1, conflict: false }; } } });
    const row = n => [{ ...chat('s', 1, 10), messages: [{ id: 'a', role: 'assistant', content: 'x'.repeat(size + n) }] }];
    w.schedule(row(1)); await w.flush(); w.schedule(row(2));
    for (let ms = 500; ms <= 10_000; ms += 500) { t.mock.timers.tick(500); await rest(); if (puts > 1) return ms; }
  };
  assert.deepEqual([await waited(200), await waited(200_000), await waited(4_000_000)].map(ms => ms <= 1000 ? 'at once' : ms < 5000 ? 'later' : ms), ['at once', 'later', 5000]);
});

test('#7435: 15-30s streaming checkpoints pass durable:false and turn-end flush upgrades to durable:true', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const big = chat('big7435', 20, 50_000);
  const calls = [];
  const transport = {
    rev: 0,
    async put(id, text, baseRev, opts) {
      calls.push({ id, bytes: text.length, durable: opts?.durable !== false });
      return { rev: ++this.rev, conflict: false };
    },
    async remove() {},
  };
  const writer = createSessionWriter({ transport, delayMs: 15_000, maxDelayMs: 30_000 });
  writer.adopt(big, 1);
  const last = await streamFor(t, writer, big, 60);
  assert.ok(calls.length <= 4, `60s of streaming produced ${calls.length} checkpoints (expected <= 4)`);
  assert.ok(calls.length >= 1, 'at least one checkpoint fired');
  assert.ok(calls.every(c => c.durable === false), 'all scheduled checkpoints use durable:false');
  writer.schedule([{ ...last, messages: [...last.messages.slice(0, -1), { ...last.messages.at(-1), content: last.messages.at(-1).content + 'done.', streaming: false }] }]);
  await writer.flush();
  assert.equal(calls.at(-1).durable, true, 'turn-end flush persists durably');
});

test('#7435: slow 300ms transport receiving deltas every 90ms for 60s saves <= 5 times during reply + 1 durable flush at end', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const big = chat('bigSlow', 10, 40_000);
  const calls = [];
  let rev = 1;
  const transport = {
    async list() { return { chats: [] }; },
    async get() { return null; },
    async put(id, text, baseRev, opts) {
      await new Promise(resolve => setTimeout(resolve, 300));
      calls.push({ id, bytes: text.length, durable: opts?.durable !== false, last: text });
      return { rev: ++rev, conflict: false };
    },
    async remove() {},
    async importMany() { return { imported: [], skipped: [], failed: [] }; },
  };
  const writer = createSessionWriter({ transport, delayMs: 15_000, maxDelayMs: 30_000 });
  writer.adopt(big, 1);

  let current = big;
  for (let elapsed = 0; elapsed < 60_000; elapsed += 90) {
    current = {
      ...current,
      messages: [...current.messages.slice(0, -1), { ...current.messages.at(-1), content: current.messages.at(-1).content + 'delta ' }],
    };
    writer.schedule([current]);
    t.mock.timers.tick(90);
    for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r));
  }
  // Drain any in-flight 300ms put that may have fired near the 60s boundary.
  for (let i = 0; i < 6; i++) {
    t.mock.timers.tick(100);
    for (let j = 0; j < 4; j++) await new Promise(r => setImmediate(r));
  }

  const duringReply = calls.length;
  assert.ok(duringReply >= 1 && duringReply <= 5, `expected 1..5 saves during 60s reply with 300ms transport, got ${duringReply}`);
  assert.ok(calls.every(c => c.durable === false), 'all in-reply checkpoints are non-durable');

  const finalSession = {
    ...current,
    messages: [...current.messages.slice(0, -1), { ...current.messages.at(-1), content: current.messages.at(-1).content + 'FINAL_TOKEN', streaming: false }],
  };
  writer.schedule([finalSession]);
  let flushed = false;
  const flushPromise = writer.flush().then(r => { flushed = true; return r; });
  for (let i = 0; i < 20 && !flushed; i++) {
    t.mock.timers.tick(100);
    for (let j = 0; j < 4; j++) await new Promise(r => setImmediate(r));
  }
  await flushPromise;

  assert.equal(calls.length, duringReply + 1, 'turn end triggers exactly 1 final durable flush');
  assert.equal(calls.at(-1).durable, true, 'final flush is durable');
  assert.ok(JSON.parse(calls.at(-1).last).messages.at(-1).content.endsWith('FINAL_TOKEN'), 'final reply text is persisted intact');
});

test('#11424: bounded startup hydration loads newest chats within byte cap and hard-guards unloaded stubs from put/remove/pending', async () => {
  const puts = [];
  const removes = [];
  const gets = [];
  const fullChats = new Map([
    ['s_new', chat('s_new', 4, 2_000, { title: 'Newest', updatedAt: '2026-12-26T12:00:00Z', workspace: 'C:/wsA' })],
    ['s_mid', chat('s_mid', 4, 2_000, { title: 'Middle', updatedAt: '2026-12-25T12:00:00Z', workspace: 'C:/wsA' })],
    ['s_old', chat('s_old', 8, 2_000, { title: 'Older Big Chat', updatedAt: '2026-12-20T12:00:00Z', workspace: 'C:/wsB', pinned: false })],
    ['s_arch', chat('s_arch', 4, 2_000, { title: 'Archived Chat', updatedAt: '2026-12-24T12:00:00Z', workspace: 'C:/wsA', archived: true, archivedAt: '2026-12-24T12:00:00Z' })],
  ]);
  const index = [
    { id: 's_new', rev: 3, title: 'Newest', createdAt: '2026-12-26T10:00:00Z', updatedAt: '2026-12-26T12:00:00Z', bytes: 9_000, archived: false, pinned: false, workspace: 'C:/wsA', workspaceId: 'ws-a', messageCount: 4 },
    { id: 's_mid', rev: 2, title: 'Middle', createdAt: '2026-12-25T10:00:00Z', updatedAt: '2026-12-25T12:00:00Z', bytes: 9_000, archived: false, pinned: false, workspace: 'C:/wsA', workspaceId: 'ws-a', messageCount: 4 },
    { id: 's_old', rev: 7, title: 'Older Big Chat', createdAt: '2026-12-20T10:00:00Z', updatedAt: '2026-12-20T12:00:00Z', bytes: 20_000, archived: false, pinned: false, workspace: 'C:/wsB', workspaceId: 'ws-b', messageCount: 8 },
    { id: 's_arch', rev: 4, title: 'Archived Chat', createdAt: '2026-12-24T10:00:00Z', updatedAt: '2026-12-24T12:00:00Z', bytes: 9_000, archived: true, archivedAt: '2026-12-24T12:00:00Z', pinned: false, workspace: 'C:/wsA', workspaceId: 'ws-a', messageCount: 4 },
  ];
  const transport = {
    async list() { return { chats: index, damaged: [], newer: [] }; },
    async get(id) { gets.push(id); const s = fullChats.get(id); return s ? { rev: index.find(e => e.id === id).rev, session: s } : null; },
    async put(id, text) { puts.push({ id, text }); return { rev: 99, conflict: false }; },
    async remove(id) { removes.push(id); },
    async importMany() { return { imported: [], skipped: [], failed: [] }; },
  };
  const browser = fakeStorage();
  browser.setItem(HOST_FLAG_KEY, '1');

  // Byte cap of 10_000 fits only `s_new` (9_000 B); `s_mid`, `s_old`, and `s_arch` stay unloaded stubs.
  const hydrated = await hydrateChats({ transport, browser, current: [], maxBytes: 10_000 });
  assert.deepEqual(gets, ['s_new'], 'only newest chat within byte cap is fetched at startup');
  const byId = Object.fromEntries(hydrated.sessions.map(s => [s.id, s]));
  assert.equal(byId.s_new.unloaded, undefined);
  assert.equal(byId.s_new.messages.length, 4);
  assert.equal(byId.s_old.unloaded, true);
  assert.equal(byId.s_old.title, 'Older Big Chat');
  assert.equal(byId.s_old.workspace, 'C:/wsB');
  assert.equal(byId.s_old.messageCount, 8);
  assert.equal(byId.s_arch.unloaded, true);
  assert.equal(byId.s_arch.archived, true);

  // Hard-guard check on createSessionWriter:
  const writer = createSessionWriter({ transport });
  for (const s of hydrated.sessions) {
    if (s.unloaded) writer.markUnloaded(s.id, hydrated.revs.get(s.id));
    else writer.adopt(s, hydrated.revs.get(s.id));
  }
  // 1) Scheduling the full list (including mutated unloaded stubs) NEVER serializes or PUTs any unloaded chat.
  const mutatedStub = { ...byId.s_old, title: 'Oops mutated stub', messages: [] };
  writer.schedule([byId.s_new, byId.s_mid, mutatedStub, byId.s_arch]);
  await writer.flush();
  assert.deepEqual(puts, [], 'unloaded stubs are NEVER sent via PUT');
  assert.deepEqual(removes, [], 'unloaded stubs are NEVER deleted');
  assert.equal(writer.dirty(mutatedStub), false, 'unloaded stub is never reported dirty');
  assert.deepEqual(writer.notOnHost(), [], 'unloaded stub is never written to last-moment pending copy');

  // 2) Even if a caller omits unloaded chats from the scheduled list, they are NEVER removed from the host.
  writer.schedule([byId.s_new]);
  await writer.flush();
  assert.deepEqual(removes, [], 'omitting unloaded chats from sessions list NEVER deletes them on the host');

  // 3) keepLastMomentCopy strips unloaded stubs.
  assert.equal(keepLastMomentCopy(browser, [mutatedStub]), true);
  assert.equal(browser.getItem(PENDING_KEY), null, 'keepLastMomentCopy never writes unloaded stubs');
});

test('two windows hiding out of order keep the newer unsaved reply and recover unchanged-timestamp metadata only on its base revision', () => {
  const storage = fakeStorage();
  const older = chat('s_x', 1, 4, { updatedAt: '2026-01-01' });
  const reply = chat('s_x', 2, 4, { updatedAt: '2026-01-02' });
  keepLastMomentCopy(storage, [reply], () => 1);
  keepLastMomentCopy(storage, [older], () => 1);
  assert.deepEqual(takeLastMomentCopy(storage, [older], new Map([['s_x', 1]])).sessions, [reply]);
  const edit = { ...reply, title: 'renamed', pinned: true, archived: true };
  keepLastMomentCopy(storage, [edit], () => 2);
  assert.deepEqual(takeLastMomentCopy(storage, [reply], new Map([['s_x', 2]])).sessions, [edit]);
  assert.deepEqual(takeLastMomentCopy(storage, [reply], new Map([['s_x', 3]])).sessions, [reply]);
});

test('cold history shows the requested chat first and collects each revision exactly once', async () => {
  const h = host();
  try {
    await saveAll(h, Array.from({ length: 18 }, (_, i) => chat('s_' + i, 2, 10)));
    const reads = [], shown = [];
    const get = h.transport.get;
    h.transport.get = id => { reads.push(id); return get(id); };
    const priority = { id: 's_7', show: (session, rev) => shown.push([session.id, rev, reads.length]) };
    const result = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [], priority });
    assert.equal(result.sessions.length, 18);
    assert.deepEqual(shown, [['s_7', result.revs.get('s_7'), 1]]);
    assert.equal(new Set(reads).size, reads.length);
    assert.equal(reads.length, 18);
    const browser = fakeStorage();
    browser.setItem(PENDING_KEY, '{}');
    await hydrateChats({ transport: h.transport, browser, current: [], priority });
    await hydrateChats({ transport: h.transport, browser, current: result.sessions, priority });
    assert.equal(shown.length, 1, 'recovery and merge decisions precede display');
  } finally { h.done(); }
});

test('a large history can show a blank composer early without selecting a conversation', async () => {
  const h = host();
  try {
    await saveAll(h, Array.from({ length: 13 }, (_, i) => chat('s_' + i, 2, 10)));
    let reads = 0;
    const get = h.transport.get;
    h.transport.get = id => { reads++; return get(id); };
    const opened = [];
    const priority = { show: session => opened.push(session.id), showBlank: () => opened.push(['blank', reads]) };
    const result = await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [], priority });
    assert.deepEqual(opened, [['blank', 0]]);
    assert.equal(result.sessions.length, 13);
    assert.equal(reads, 13);
    await hydrateChats({ transport: h.transport, browser: fakeStorage(), current: [], priority: { ...priority, id: 's_missing' } });
    const pending = fakeStorage();
    pending.setItem(PENDING_KEY, '{}');
    await hydrateChats({ transport: h.transport, browser: pending, current: [], priority });
    assert.equal(opened.length, 1, 'a missing link or pending recovery must not open another chat');
  } finally { h.done(); }
});

test('incremental hydration reads only the selected chat and required recovery, never writes a summary', async () => {
  const calls = [];
  const chats = Array.from({length:1000},(_,i)=>({id:'s'+i,rev:4,summary:{id:'s'+i,title:'Sample',createdAt:'2026-01-01',updatedAt:'2026-01-02',
    photoIds:['p1'],messageCount:1,preview:'visible',needsRecovery:i===6}}));
  const transport = {
    incremental:()=>true, list: async()=>({chats,incremental:true}),
    async get(id) {calls.push(id);return {rev:4,session:{id,messages:[{id:'one',content:'Only body',role:'assistant'}]}};},
    async put() {throw Error('unexpected write');},
  };
  const result = await hydrateChats({transport,browser:fakeStorage(),current:[],priority:{id:'s2',show(){}}});
  assert.deepEqual(calls,['s2','s6']);
  assert.equal(result.sessions.length,1000);
  const writer = createSessionWriter({transport});
  for (const row of result.sessions) writer.adopt(row,result.revs.get(row.id));
  const summary = {...result.sessions[5],title:'Edited partial view'};
  writer.schedule([summary]);
  assert.equal((await writer.flush()).written,0);
  assert.deepEqual(writer.notOnHost([summary]),[]);
});

test('missing delta acknowledgement retries the same operation before saving new output and never sends the long prefix',async()=>{
  const header = {id:'m1',role:'user',content:'x'.repeat(1_000_000)};
  const answer = content => ({id:'s',messages:[header,{id:'m2',role:'assistant',content}]});
  const calls=[];
  const writer=createSessionWriter({transport:{
    incremental:()=>true,
    async put(id,text,base,opts) {
      calls.push({id,text,base,op:opts.operationId});
      if(calls.length===1) throw new TransportError('Lost response',0,'offline',true);
      return {rev:base+1,conflict:false};
    },
  }});
  writer.adopt(answer(''),6);
  writer.schedule([answer('a')]);
  assert.equal((await writer.flush()).ok,false);
  writer.schedule([answer('ab')]);
  assert.equal((await writer.flush()).ok,true);
  assert.equal(calls.length,3);
  assert.deepEqual(calls[0],calls[1]);
  assert.notEqual(calls[0].op,calls[2].op);
  assert.equal(calls[2].base,7);
  for(const call of calls) { assert(call.text.length<300);assert.equal(JSON.parse(call.text).from,1); }
  assert.equal(writer.rev('s'),8);
});

test('a stale incremental edit offers the complete version once under the original revision for recovery', async()=>{
  const s = {id:'a',messages:[{id:'m',role:'user',content:'Keep this text'}]};
  const writer = createSessionWriter({transport:{incremental:()=>true,async put(id,text,rev,opts){
    assert.equal(rev,1);
    calls.push(opts?.delta?'delta':JSON.parse(text));
    throw new TransportError('Changed',409,'chat-conflict');
  }}});
  const calls=[];
  writer.adopt(s,1);
  const edited={...s,title:'My changes'};
  writer.schedule([edited]);
  assert.equal((await writer.flush()).ok,false);
  assert.deepEqual(calls,['delta',edited]);
  assert.deepEqual(writer.unsaved(),[edited]);
});

test('a repaired legacy transcript or a read-only follower cannot reuse a different disk prefix', async () => {
  const {repairSession} = await bundle('../src/lib/session-repair.ts');
  for(const follower of [false,true]) {
    const question={id:'q',role:'user',content:'original question'};
    const reply={id:'a',role:'assistant',content:'finished reply'};
    const original={id:'chat',messages:follower ? [question,{...reply,content:'',streaming:true}] : [null,question]};
    const view=repairSession(follower ? {id:'chat',messages:[question,reply]} : original);
    let writes=0, disk=original.messages;
    const writer=createSessionWriter({transport:{incremental:()=>true,async put(id,text,rev){
      const {from,messages}=JSON.parse(text);
      disk=[...disk.slice(0,from),...messages];
      writes++;
      return {rev:rev+1,conflict:false};
    }}});
    writer.adopt(view,1,follower?null:original);
    assert.equal(writer.canEvict('chat'),false);
    writer.schedule([view]);await writer.flush();
    assert.equal(writes,0,'opening the conversation never publishes the repaired or follower transcript');
    const next={...view,messages:[...view.messages,{id:'q2',content:'next question',role:'user'}]};
    writer.schedule([next]);
    assert((await writer.flush()).ok);
    assert.deepEqual(disk,next.messages);
    assert.equal(writer.canEvict('chat'),true);
  }
});

test('a chat that is taken over while another one is being saved is not saved in its old form', async () => {
  const row = (id, content) => ({ id, messages: [{ id: 'm', role: 'assistant', content }] }), sent = []; let go;
  const writer = createSessionWriter({ transport: { incremental: () => true, async put(id, text, rev) { sent.push(id); if (id === 'x') await new Promise(r => { go = r; }); return { rev: rev + 1, conflict: false }; } } });
  const old = row('y', 'at work'), now = row('y', 'done'); writer.adopt(row('x', 'a'), 1); writer.adopt(old, 1);
  writer.schedule([row('x', 'ab'), old]); const saved = writer.flush(); while (!go) await new Promise(r => setTimeout(r, 5));
  writer.adopt(now, 1, null); go(); await saved;
  assert.deepEqual([sent, writer.dirty(now)], [['x'], false]);
});

test('migration and a stale ownership flag both preserve unreadable browser records',async()=>{
  const storage=fakeStorage();
  storage.setItem(LEGACY_SESSIONS_KEY,'[{"id":"lost"');
  storage.setItem(SESSION_KEY_PREFIX+'broken','{"id":');
  storage.setItem(SESSION_INDEX_KEY,'{"ids":["broken"]}');
  const transport={list:async()=>({chats:[]})};
  const result=await hydrateChats({transport,browser:storage,current:[]});
  assert.equal(result.damagedBrowser.length,2);
  assert.notEqual(storage.getItem(HOST_FLAG_KEY),'1');
  storage.setItem(HOST_FLAG_KEY,'1');
  assert.equal(persist.purgeMigratedBrowserSessions(storage),0);
  assert.equal(storage.getItem(SESSION_KEY_PREFIX+'broken'),'{"id":');
  assert.equal(storage.getItem(LEGACY_SESSIONS_KEY),'[{"id":"lost"');
  assert(storage.getItem(SESSION_INDEX_KEY));
});

test('a stale window checkpoint cannot revive a confirmed deletion after an offline week',async()=>{
  const browser=fakeStorage();
  const chat={id:'AbC',messages:[{id:'q',role:'user',content:'stale'}]};
  keepLastMomentCopy(browser,[chat],()=>3);
  const transport={list:async recovery=>{assert.equal(recovery,true);return {chats:[],incremental:true,deleted:['abc']};}};
  const result=await hydrateChats({transport,browser,current:[]});
  assert.deepEqual(result.sessions,[]);
  assert.deepEqual(result.recovered,[]);
});
