/** The chat routes of the real host: files in the profile's data folder, the page named by a header, other sites refused, a 12 MB chat, two hosts one after the other, an event for the other window. */
import test from 'node:test';
import { libraryPaths, readCommittedChat } from '../server/chat-library.mjs';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, rm, readdir, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));
async function freePort() { const s = net.createServer(); await new Promise(r => s.listen(0, '127.0.0.1', r)); const p = s.address().port; await new Promise(r => s.close(r)); return p; }

async function startHost(home) {
  const port = await freePort();
  const env = {
    ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port),
    STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()), STRATA_REAL_ENGINE: '1',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'), STRATA_COMPONENTS_DIR: join(home, 'components'),
    LOCALAPPDATA: join(home, 'Local'), APPDATA: join(home, 'Roaming'), XDG_DATA_HOME: join(home, 'xdg-data'),
    XDG_STATE_HOME: join(home, 'xdg-state'), XDG_CONFIG_HOME: join(home, 'xdg-config'),
  };
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env });
  const exit = new Promise(r => host.once('exit', (code, signal) => r({ code, signal })));
  let up = false;
  for (let i = 0; i < 600 && !up; i++) { try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await delay(100); } }
  if (!up) host.kill('SIGKILL');
  assert.ok(up, 'host started');
  const base = `http://127.0.0.1:${port}`;
  return { base, stop: async () => { host.kill('SIGKILL'); await exit; } };
}
const named = (window, extra = {}) => ({ 'x-strata-client': 'ui', 'x-strata-window': window, 'x-strata-library': '2', ...extra });
const chat = (id, n, len) => ({ id, title: `Chat ${id}`, createdAt: '2026-11-04T10:00:00.000Z', updatedAt: '2026-11-04T10:00:01.000Z', messages: Array.from({ length: n }, (_, i) => ({ id: `${id}-${i}`, role: i % 2 ? 'assistant' : 'user', content: String.fromCharCode(97 + (i % 26)).repeat(len) })) });

test('the chat routes: named page only, other sites refused, save / read / list / delete, a 12 MB chat, and two hosts one after the other see the same files', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-chats-api-'));
  let h = await startHost(home);
  try {
    // The page must name itself; a bare request (what another site's page can send without asking first) is refused.
    assert.equal((await fetch(`${h.base}/api/chats`)).status, 403);
    assert.equal((await fetch(`${h.base}/api/chats`, { headers: { 'x-strata-client': 'ui', origin: 'https://example.com' } })).status, 403, 'a page from another site is refused');
    const empty = await (await fetch(`${h.base}/api/chats`, { headers: named('w1') })).json();
    assert.deepEqual([empty.v, empty.chats], [1, []]);

    const big = chat('s_big', 12, 1_000_000);   // 12 MB
    const body = JSON.stringify(big);
    assert.ok(body.length > 12_000_000);
    const put = await fetch(`${h.base}/api/chats/s_big`, { method: 'PUT', headers: named('w1', { 'content-type': 'application/json' }), body });
    assert.equal(put.status, 200);
    assert.deepEqual(Object.keys(await put.json()).sort(), ['bytes', 'conflict', 'id', 'rev']);
    const got = await (await fetch(`${h.base}/api/chats/s_big`, { headers: named('w1') })).json();
    assert.equal(JSON.stringify(got.session), body, 'byte for byte');
    assert.equal(got.rev, 1);

    // a chat that is not a chat, and an id that climbs out of the folder
    assert.equal((await fetch(`${h.base}/api/chats/s_x`, { method: 'PUT', headers: named('w1'), body: '{nope' })).status, 400);
    assert.equal((await fetch(`${h.base}/api/chats/s_x`, { method: 'PUT', headers: named('w1'), body: JSON.stringify(chat('s_other', 1, 1)) })).status, 400);
    assert.equal((await fetch(`${h.base}/api/chats/..%2Fevil`, { method: 'PUT', headers: named('w1'), body: JSON.stringify(chat('../evil', 1, 1)) })).status, 400);
    assert.equal((await fetch(`${h.base}/api/chats/%E0%A4%A`, { headers: named('w1') })).status, 400, 'a malformed escape is a 400, not a crash');
    assert.equal((await fetch(`${h.base}/api/chats/s_missing`, { headers: named('w1') })).status, 404);

    await fetch(`${h.base}/api/chats/s_small`, { method: 'PUT', headers: named('w2'), body: JSON.stringify(chat('s_small', 2, 10)) });
    await h.stop();
    h = await startHost(home);   // the host restarted
    const list = await (await fetch(`${h.base}/api/chats`, { headers: named('w1') })).json();
    assert.deepEqual(list.chats.map(c => c.id).sort(), ['s_big', 's_small']);
    assert.equal(JSON.stringify((await (await fetch(`${h.base}/api/chats/s_big`, { headers: named('w1') })).json()).session), body);

    const data = join(home, 'data');
    assert.deepEqual((await readCommittedChat(data, 's_big')).session, big);
    assert.deepEqual((await readCommittedChat(data, 's_small')).session, chat('s_small', 2, 10));
    if (process.platform !== 'win32') assert.equal((await stat(libraryPaths(data).database)).mode & 0o777, 0o600);

    const url = `${h.base}/api/chats/s_small`;
    const changed = await fetch(url, { method: 'PUT', headers: named('w2', { 'x-strata-base-rev': '1' }), body: JSON.stringify(chat('s_small', 4, 10)) });
    assert.equal((await changed.json()).rev, 2);
    const stale = await fetch(url, { method: 'PUT', headers: named('w1', { 'x-strata-base-rev': '1' }), body: JSON.stringify(chat('s_small', 2, 10)) });
    assert.equal(stale.status, 409);
    assert.equal((await stale.json()).code, 'chat-conflict');
    assert.equal((await fetch(url, { method: 'DELETE', headers: named('w2') })).status, 409, 'an existing chat requires a revision');
    assert.equal((await fetch(url, { method: 'DELETE', headers: named('w2', { 'x-strata-base-rev': '1' }) })).status, 409);
    assert.equal((await fetch(url + '/conflicts')).status, 403);
    const { versions } = await (await fetch(url + '/conflicts', { headers: named('w2') })).json();
    assert.equal(versions[0].messages, 2);
    const backup = url + '/conflicts/' + versions[0].token;
    assert.deepEqual((await (await fetch(backup, { headers: named('w2') })).json()).session, chat('s_small', 2, 10));
    assert.equal((await fetch(backup, { method: 'DELETE', headers: named('w2') })).status, 405);
    assert.equal((await (await fetch(url, { headers: named('w1') })).json()).session.messages.length, 4);
    assert.deepEqual(await (await fetch(url, { method: 'DELETE', headers: named('w2', { 'x-strata-base-rev': '2' }) })).json(), { id: 's_small', removed: true });
    assert.equal((await fetch(backup, { headers: named('w2') })).status, 404);
    assert.equal((await (await fetch(`${h.base}/api/chats`, { headers: named('w1') })).json()).chats.length, 1);

    // import: the browser's chats, the host keeps what it has
    const imp = await (await fetch(`${h.base}/api/chats/import`, { method: 'POST', headers: named('w1'), body: JSON.stringify({ sessions: [chat('s_big', 1, 1), chat('s_old', 3, 10)] }) })).json();
    assert.deepEqual([imp.imported, imp.skipped], [['s_old'], ['s_big']]);
  } finally { await h.stop(); await rm(home, { recursive: true, force: true }).catch(() => {}); }
});

test('a save in one window is announced to the others on the event stream, with the name of the window that made it, and so is the end of a task', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-chats-events-'));
  const h = await startHost(home);
  try {
    const controller = new AbortController();
    const res = await fetch(`${h.base}/api/events`, { signal: controller.signal });
    const reader = res.body.getReader();
    let seen = '';
    const read = (async () => { const dec = new TextDecoder(); try { for (;;) { const { value, done } = await reader.read(); if (done) return; seen += dec.decode(value); } } catch { /* aborted */ } })();
    await delay(200);
    await fetch(`${h.base}/api/chats/s_ev`, { method: 'PUT', headers: named('window-A'), body: JSON.stringify(chat('s_ev', 1, 5)) });
    for (let i = 0; i < 50 && !seen.includes('event: chats'); i++) await delay(50);
    const send = async (path, body) => (await fetch(h.base + path, { method: 'POST', headers: named('window-A', { 'content-type': 'application/json' }), body: JSON.stringify(body ?? {}) })).json();
    const task = await send('/api/tasks', { title: 'Nightly', prompt: 'say hello', frequency: 'daily', at: '09:00' });   // no model is loaded, so its run fails
    await send(`/api/tasks/${task.id}/run?version=${task.version}&attempt=`);
    for (let i = 0; i < 400 && !seen.includes('event: task\n'); i++) await delay(50);
    controller.abort(); await read;
    const frame = /event: chats\ndata: (.*)\n/.exec(seen);
    assert.ok(frame, 'a chats event arrived');
    assert.deepEqual(JSON.parse(frame[1]), { id: 's_ev', rev: 1, from: 'window-A' });
    const told = JSON.parse(/event: task\ndata: (.*)\n/.exec(seen)?.[1] ?? '{}'); assert.ok(told.error);
    assert.deepEqual(told, { id: task.id, title: 'Nightly', status: 'error', attention: null, error: told.error, stoppedCommands: [] });
  } finally { await h.stop(); await rm(home, { recursive: true, force: true }).catch(() => {}); }
});

test('a page that comes back asks which chats have a turn running; with none, the answer is an empty list and "nothing to take over"', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-chats-active-'));
  const h = await startHost(home);
  try {
    assert.deepEqual(await (await fetch(`${h.base}/api/chat/active`)).json(), { turns: [], modes: [], woken: [] });
    const none = await fetch(`${h.base}/api/chat/attach`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ sessionId: 's_nothing', requestId: 'req-1' }) });
    assert.equal(none.status, 404);
    assert.equal((await none.json()).code, 'no-turn');
    assert.equal((await fetch(`${h.base}/api/chat/attach`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' })).status, 400);
  } finally { await h.stop(); await rm(home, { recursive: true, force: true }).catch(() => {}); }
});

test('a chat file the host cannot read is listed over HTTP, and its delete clears the list without a restart (#5421)', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-chats-damaged-'));
  let h = await startHost(home);
  try {
    await fetch(`${h.base}/api/chats/s_ok`, { method: 'PUT', headers: named('w1', { 'content-type': 'application/json' }), body: JSON.stringify(chat('s_ok', 2, 10)) });
    // a hand-edited, truncated file, and one written by a later release: the damaged set is built when the host starts
    await writeFile(join(libraryPaths(join(home, 'data')).root, 's_bad.json'), '{"v":1,"rev":1,"savedAt":"2026-11-04T10:00:00.000Z","session":{"id":"s_bad","mess');
    await writeFile(join(libraryPaths(join(home, 'data')).root, 's_next.json'), '{"v":2,"rev":1,"savedAt":"2026-11-04T10:00:00.000Z","session":{"id":"s_next"}}');
    await h.stop();
    h = await startHost(home);
    const list = await (await fetch(`${h.base}/api/chats`, { headers: named('w1') })).json();
    assert.deepEqual(list.chats.map(c => c.id), ['s_ok'], 'the healthy chat is listed');
    // GUI-1116 review (coordinator 11-16): the file from a later release is not damaged; it is named apart and never deleted or overwritten
    assert.deepEqual(list.damaged, ['s_bad'], 'the truncated file is damaged');
    assert.deepEqual(list.newer, ['s_next'], 'the file from a later release is named apart');
    assert.equal((await fetch(`${h.base}/api/chats/s_bad`, { headers: named('w1') })).status, 404, 'a damaged chat has nothing to read');
    const refused = await fetch(`${h.base}/api/chats/s_next`, { method: 'DELETE', headers: named('w1') });
    assert.equal(refused.status, 409, 'a chat of a newer Strata is never deleted');
    const overwrite = await fetch(`${h.base}/api/chats/s_next`, { method: 'PUT', headers: named('w1', { 'content-type': 'application/json' }), body: JSON.stringify(chat('s_next', 2, 10)) });
    assert.equal(overwrite.status, 409, 'nor overwritten by this older Strata');

    const gone = await (await fetch(`${h.base}/api/chats/s_bad`, { method: 'DELETE', headers: named('w1') })).json();
    assert.deepEqual(gone, { id: 's_bad', removed: false }, 'the file was on disk, not in the index');
    const after = await (await fetch(`${h.base}/api/chats`, { headers: named('w1') })).json();
    assert.deepEqual(after.damaged, [], 'the deleted id is gone from the list at once, with no restart');
    assert.deepEqual(after.newer, ['s_next']);
    assert.deepEqual(after.chats.map(c => c.id), ['s_ok'], 'the healthy chat is untouched');
    assert.deepEqual((await readdir(libraryPaths(join(home, 'data')).root)).filter(name => name.endsWith('.json')), ['s_next.json'], 'the damaged file is unlinked');
    assert.deepEqual((await readCommittedChat(join(home, 'data'), 's_ok')).session, chat('s_ok', 2, 10));
  } finally { await h.stop(); await rm(home, { recursive: true, force: true }).catch(() => {}); }
});

test('ALL-07 HTTP API: rich GET /api/chats index, GET /api/chats/search, PATCH /api/chats/:id/message, unloaded stub 400, and POST /api/agent/chat/reset', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-chats-all07-'));
  const h = await startHost(home);
  try {
    const c1 = { ...chat('s_one', 1, 8), title: 'GPU Kernel Tuning', pinned: true, archived: false, messages: [{ id: 'm1', role: 'user', content: 'Optimize flash attention.' }] };
    const c2 = { ...chat('s_two', 1, 8), title: 'Old Archive', pinned: false, archived: true, archivedAt: '2026-11-05T00:00:00.000Z', messages: [{ id: 'm2', role: 'assistant', content: 'Contains SECRET_NEEDLE_7744.' }] };
    assert.equal((await fetch(`${h.base}/api/chats/s_one`, { method: 'PUT', headers: named('w1'), body: JSON.stringify(c1) })).status, 200);
    assert.equal((await fetch(`${h.base}/api/chats/s_two`, { method: 'PUT', headers: named('w1'), body: JSON.stringify(c2) })).status, 200);

    // GET /api/chats carries rich index metadata
    const list = await (await fetch(`${h.base}/api/chats`, { headers: named('w1') })).json();
    const one = list.chats.find(c => c.id === 's_one');
    const two = list.chats.find(c => c.id === 's_two');
    assert.equal(one.pinned, true);
    assert.equal(one.archived, false);
    assert.equal(two.archived, true);
    assert.equal(two.archivedAt, '2026-11-05T00:00:00.000Z');

    // GET /api/chats/search requires x-strata-client and finds both title and content matches
    assert.equal((await fetch(`${h.base}/api/chats/search?q=kernel`)).status, 403);
    const titleHit = await (await fetch(`${h.base}/api/chats/search?q=Kernel`, { headers: named('w1') })).json();
    assert.deepEqual(titleHit.ids, ['s_one']);
    const archivedExcluded = await (await fetch(`${h.base}/api/chats/search?q=SECRET_NEEDLE_7744&includeArchived=0`, { headers: named('w1') })).json();
    assert.deepEqual(archivedExcluded.ids, []);
    const archivedIncluded = await (await fetch(`${h.base}/api/chats/search?q=SECRET_NEEDLE_7744`, { headers: named('w1') })).json();
    assert.deepEqual(archivedIncluded.ids, ['s_two']);

    // PUT /api/chats/:id refuses unloaded stub
    const stubRes = await fetch(`${h.base}/api/chats/s_one`, { method: 'PUT', headers: named('w1'), body: JSON.stringify({ id: 's_one', title: 'GPU Kernel Tuning', unloaded: true, messages: [] }) });
    assert.equal(stubRes.status, 400);
    assert.equal((await stubRes.json()).code, 'unloaded-stub');

    // PATCH /api/chats/:id/message writes side-file delta and GET merges it transparently
    const patchRes = await fetch(`${h.base}/api/chats/s_one/message`, {
      method: 'PATCH',
      headers: named('w1', { 'content-type': 'application/json' }),
      body: JSON.stringify({ baseRev: 1, message: { id: 'm1-reply', role: 'assistant', content: 'Delta streaming progress.' } }),
    });
    assert.equal(patchRes.status, 200);
    assert.equal((await patchRes.json()).delta, true);
    const readBack = await (await fetch(`${h.base}/api/chats/s_one`, { headers: named('w1') })).json();
    assert.equal(readBack.session.messages.length, 2);
    assert.equal(readBack.session.messages[1].content, 'Delta streaming progress.');

    // POST /api/agent/chat/reset validates input and resets cleanly
    assert.equal((await fetch(`${h.base}/api/agent/chat/reset`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' })).status, 400);
    const resetOk = await fetch(`${h.base}/api/agent/chat/reset`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ chatId: 's_one' }) });
    assert.equal(resetOk.status, 200);
    assert.deepEqual(await resetOk.json(), { ok: true });
  } finally { await h.stop(); await rm(home, { recursive: true, force: true }).catch(() => {}); }
});

test('incremental HTTP clients can retry a committed turn, search, restore and release only unshared photos', async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-chat-deltas-'));
  const host = await startHost(home);
  try {
    async function request(path, method, data, headers) {
      const response = await fetch(host.base + '/api/chats/' + path, { method,
        headers: named('w1', { 'content-type': 'application/json', ...headers }), body: JSON.stringify(data) });
      return { status: response.status, data: await response.json() };
    }
    const { messages, ...meta } = chat('primary', 2, 20);
    messages[0].photos = [{ id: 'shared' }, { id: 'unique' }];
    messages[1].content = 'Answer for Blue Lake';
    const op = { meta, from: 0, messages };
    const headers = { 'x-strata-delta': '1', 'x-strata-base-rev': '0', 'x-strata-operation-id': 'first' };
    const older = await request('primary', 'PUT', op, { ...headers, 'x-strata-library': '1' });
    assert.equal(older.data.code, 'library-version');
    const first = await request('primary', 'PUT', op, headers);
    assert.equal(first.status, 200);
    assert.equal(first.data.rev, 1);
    assert.deepEqual(await request('primary', 'PUT', op, headers), first);
    const matches = async () => (await request('search', 'POST', { term: 'blue lake' })).data.matches;
    assert.equal((await matches())[0].messageId, messages[1].id);
    const move = restore => request('trash', 'POST', { sessionId: 'primary', restore },
      { 'x-strata-base-rev': restore ? '2' : '1' });
    assert.equal((await move(false)).data.rev, 2);
    assert.deepEqual(await matches(), []);
    assert.deepEqual((await move(true)).data, { rev: 3, trashedAt: null });
    assert.equal((await matches())[0].rev, 3);
    const branch = chat('branch', 2, 10);
    branch.messages[0].photos = [{ id: 'shared' }];
    assert.equal((await request('branch', 'PUT', branch)).status, 200);
    const removed = await request('primary', 'DELETE', undefined, { 'x-strata-base-rev': '3' });
    assert.deepEqual(removed.data.orphans, ['unique']);
    assert.equal((await request('primary', 'PUT', op, headers)).data.code, 'chat-deleted');
    assert.deepEqual((await readCommittedChat(join(home, 'data'), 'branch')).session, branch);
  } finally { await host.stop(); await rm(home, { recursive: true, force: true }); }
});
