/** Kill only the disposable writer, without running any of the host's shutdown hooks. */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createChatStore, realIo } from '../server/chat-store.mjs';

function scratch(t) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-chat-crash-'));
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }));
  return dir;
}

const transcript = (content, prompt = 'Question', id = 's_one') => ({ id, title: prompt, messages: [
  { id: 'm1', role: 'user', content: prompt },
  { id: 'm2', role: 'assistant', content, streaming: true, requestId: 'original' },
] });
const put = (store, session, options) => store.save(session.id, JSON.stringify(session), options);
const read = async (store, id = 's_one') => JSON.parse(await store.read(id));

function crash(dir, phase, session) {
  const script = `
    import { writeSync } from 'node:fs';
    import { createChatStore, realIo } from '${new URL('../server/chat-store.mjs', import.meta.url).href}';
    const [dir, phase, body] = process.argv.slice(1);
    function stop() {
      writeSync(1, phase);
      process.kill(process.pid, 'SIGKILL');
    }
    const io = { ...realIo,
      async writeFile(path, text, options) {
        if (phase === 'partial') {
          await realIo.writeFile(path, text.slice(0, text.length / 2));
          stop();
        }
        return realIo.writeFile(path, text, options);
      },
      async rename(from, to) {
        if (phase === 'before-rename') stop();
        await realIo.rename(from, to);
        if (phase === 'after-rename') stop();
      }
    };
    await createChatStore({dir, io}).save('s_one', body, {durable:false});
  `;
  const child = spawnSync(process.execPath, ['--input-type=module', '--eval', script, dir, phase, JSON.stringify(session)],
    { encoding: 'utf8', timeout: 15000 });
  if (child.error) throw child.error;
  assert.equal(child.stdout, phase, child.stderr);
  assert.ok(child.signal === 'SIGKILL' || (process.platform === 'win32' && child.status === 1), child.stderr);
}

test('force quit before publishing the very first question recovers it exactly once', async t => {
  const dir = scratch(t);
  const first = transcript('', 'Which files changed?');
  crash(dir, 'before-rename', first);
  for (let i = 0; i < 2; i++) {
    const store = createChatStore({ dir });
    assert.equal(store.list().chats.length, 1);
    assert.deepEqual((await read(store)).session, first);
    assert.equal(store.rev(first.id), 1);
  }
});

for (const phase of ['partial', 'before-rename', 'after-rename']) {
  test('force quit streaming at ' + phase + ' keeps the newest complete snapshot and an unrelated chat', async t => {
    const dir = scratch(t);
    const store = createChatStore({ dir });
    const first = transcript('Hello'), next = transcript('Hello\nworld 🌏'), other = transcript('Unrelated', 'Other chat', 's_other');
    await put(store, first);
    await put(store, other);
    crash(dir, phase, next);
    const restarted = createChatStore({ dir });
    const expected = phase === 'partial' ? first : next;
    assert.equal(restarted.rev(first.id), phase === 'partial' ? 1 : 2);
    assert.deepEqual((await read(restarted)).session, expected);
    assert.deepEqual((await read(restarted, other.id)).session, other);
    assert.equal(restarted.list().chats.length, 2);
    await restarted.flushIndex();
    assert.equal(readdirSync(store.root).some(name => name.includes('.tmp-')), false);
    assert.deepEqual((await read(createChatStore({ dir }))).session, expected);
  });
}

test('a complete but divergent interrupted edit is kept separately for Compare versions', async t => {
  const dir = scratch(t);
  const original = transcript('original'), changed = transcript('other reply', 'edited question');
  await put(createChatStore({ dir }), original);
  crash(dir, 'before-rename', changed);
  const restart = createChatStore({ dir });
  assert.deepEqual((await read(restart)).session, original);
  const versions = await restart.listVersions(original.id);
  assert.equal(versions.length, 1);
  assert.deepEqual((await restart.readVersion(original.id, versions[0].token)).session, changed);
});

test('same-byte-length replacement with a clock rollback still owns the newest revision', async t => {
  const dir = scratch(t);
  const store = createChatStore({ dir });
  const a = transcript('one'), b = transcript('two');
  const first = await put(store, a);
  const next = await put(store, b, {durable:false});
  assert.equal(first.bytes, next.bytes);
  const past = new Date(Date.now() - 60000);
  utimesSync(join(store.root, 's_one.json'), past, past);
  const again = createChatStore({dir});
  assert.equal(again.rev('s_one'), 2);
  assert.deepEqual((await read(again)).session, b);
  await assert.rejects(put(again, a, {baseRev:1}), { code:'chat-conflict' });
});

test('failed directory sync withholds confirmation, retry confirms once, and deletion commits the marker first', async t => {
  const dir = scratch(t);
  let deny = true;
  const calls = [], confirmed = [];
  const store = createChatStore({dir, io:{...realIo, async syncDirectory(path) {
    calls.push(path);
    if (deny) throw Object.assign(new Error('interrupted sync'), {code:'EIO'});
    await realIo.syncDirectory(path);
  }}, onSaved(id, body, rev) {
    confirmed.push([id, body, rev]);
    throw new Error('auxiliary cleanup failed');
  }});
  const body = transcript('partial');
  await assert.rejects(put(store, body, {baseRev:0}), {code:'EIO'});
  assert.equal(store.rev(body.id), 1);
  assert.deepEqual(confirmed, []);
  deny = false;
  assert.equal((await put(store, body, {baseRev:0})).rev, 1);
  assert.deepEqual(confirmed, [[body.id, body, 1]]);
  deny = true;
  await assert.rejects(store.remove(body.id, {baseRev:1}), {code:'EIO'});
  assert.equal(calls.at(-1), join(store.root, '.deleted'));
  assert.deepEqual((await read(store)).session, body);
  deny = false;
  await store.remove(body.id, {baseRev:1});
  // A stale local write must never resurrect an explicit deletion.
  const path = join(store.root, 's_one.json.tmp-' + process.pid + '-123');
  writeFileSync(path, JSON.stringify({v:1, rev:1, session:body}));
  const again = createChatStore({dir});
  assert.equal(await again.read(body.id), null);
  assert.equal(existsSync(path), false);
  await assert.rejects(put(again, body, {baseRev:0}), {code:'chat-deleted'});
});

test('another host starting during a write cannot consume the live temporary file', async t => {
  const dir = scratch(t);
  const enter = Promise.withResolvers(), release = Promise.withResolvers();
  const store = createChatStore({dir, io:{...realIo, async rename(from, to) {
    if (to.endsWith('s_one.json')) { enter.resolve(from); await release.promise; }
    await realIo.rename(from, to);
  }}});
  const pending = put(store, transcript('in progress'));
  const temp = await enter.promise;
  try {
    assert.equal(createChatStore({dir}).has('s_one'), false);
    assert.ok(existsSync(temp));
  } finally { release.resolve(); await pending; }
  assert.equal(createChatStore({dir}).rev('s_one'), 1);
});

test('misdirected leftovers cannot create another chat and valid IDs containing .tmp- stay visible', async t => {
  const dir = scratch(t);
  const store = createChatStore({dir});
  const body = transcript('saved', 'My chat', 's.tmp-123-45');
  await put(store, body);
  writeFileSync(join(store.root, 's_wrong.json.tmp-' + process.pid + '-123'), JSON.stringify({v:1, rev:1, session:body}));
  const restarted = createChatStore({dir});
  assert.deepEqual(restarted.list().chats.map(row => row.id), [body.id]);
  assert.deepEqual((await read(restarted, body.id)).session, body);
});
