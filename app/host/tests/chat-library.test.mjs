/** Integration and crash tests for the shipped storage worker. Every path is temporary. */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { takeFileNotices } from '../server/atomic-file.mjs';
import { libraryPaths, openChatStore, readCommittedChat } from '../server/chat-library.mjs';
import { createChatStore } from '../server/chat-store.mjs';
import { createSqlChats, readEnvelope, schema } from '../server/chat-sql.mjs';

function profile(t) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-library-'));
  const stores = [];
  t.after(async () => {
    for (const store of stores) await store.close();
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  });
  return {
    dir, paths: libraryPaths(dir),
    async open(options = {}) {
      const store = await openChatStore({ dir, ...options });
      stores.push(store);
      return store;
    },
  };
}

const sample = id => ({
  id, title: '岩 • Café', workspace: 'local', createdAt: '2021-01-01', updatedAt: '2021-01-02',
  messages: [{ id: 'human', role: 'user', content: 'hidden archive\nNew years', promptOffset: 15,
    attachments: [{ name: 'Résultats.md' }], photos: [{ id: 'shared', name: 'first.jpg' }] },
  { id: 'answer', role: 'assistant', content: 'day 你好 from Vienna' }],
});
const json = JSON.stringify;
const code = expected => error => error.code === expected;

test('incremental receipts, private files and aliases survive restart without changing old messages', async t => {
  const { dir, paths, open } = profile(t);
  const receipts = [];
  const first = await open({ onSaved: (id, session) => receipts.push([id, session.messages.at(-1)?.id]) });
  await assert.rejects(open(), code('chat-busy'));
  const original = sample('one');
  await first.save('one', json(original), { baseRev: 0 });
  assert.equal(first.summary('one').needsRecovery, false);
  assert.equal(first.summary('one').messageCount, 2);
  assert.ok(!json(first.list()).includes('hidden archive'));
  assert.ok(!json(first.list()).includes('Résultats'));
  await assert.rejects(first.save('ONE', json(sample('ONE')), { baseRev: 0 }), code('chat-conflict'));
  assert.equal(await first.read('ONE'), null);
  const { messages, ...meta } = original;
  const live = { ...messages[1], requestId: 'live', streaming: true, content: 'interim' };
  const body = json({ meta, from: 1, messages: [live] });
  const options = { baseRev: 1, delta: true, operationId: 'receipt' };
  const inspect = new DatabaseSync(paths.database);
  try {
    inspect.exec(`CREATE TRIGGER forbid_prefix BEFORE UPDATE ON messages WHEN old.seq=0
      BEGIN SELECT RAISE(ABORT, 'unchanged turn rewritten'); END;`);
    assert.equal((await first.save('one', body, options)).rev, 2);
    assert.equal(first.summary('one').needsRecovery, true);
    assert.deepEqual(receipts, [['one','answer'],['one','answer']]);
    await first.close();
    const second = await open();
    const retry = await second.save('one', body, options);
    assert.equal(retry.rev, 2);
    assert.equal(retry.bytes, Buffer.byteLength(await second.read('one')));
    await assert.rejects(second.save('one', body, { ...options, operationId: 'other' }), code('chat-conflict'));
    await assert.rejects(second.save('one', body + ' ', { ...options, baseRev: 2 }), code('chat-conflict'));
    await assert.rejects(second.save('one', json({ meta, from: 999, messages: [] }), { delta: true, baseRev: 2 }), code('chat-conflict'));
    await assert.rejects(second.save('one', json({ meta, from: 1, messages: [] }), { delta: true }), code('bad-chat'));
    await assert.rejects(second.save('one', json({ meta: { ...meta, id: 'two' }, from: 1, messages: [] }), options), code('bad-chat'));
    assert.equal(second.rev('one'), 2);
    assert.deepEqual((await readCommittedChat(dir, 'one')).session.messages, [messages[0], live]);
    const edit = json({ meta: { ...meta, archived: true }, from: 2, messages: [] });
    assert.equal((await second.save('one', edit, { baseRev: 2, delta: true, operationId: 'archive' })).rev, 3);
    const cut = json({ meta, from: 1, messages: [] });
    await second.save('one', cut, { baseRev: 3, delta: true, operationId: 'cut' });
    assert.deepEqual((await readCommittedChat(dir, 'one')).session.messages, [messages[0]]);
    assert.equal(second.summary('one').needsRecovery, false);
    assert.equal(second.summary('one').preview, 'New years');
    if (process.platform !== 'win32') {
      assert.equal(statSync(paths.home).mode & 0o777, 0o700);
      assert.equal(statSync(paths.database).mode & 0o777, 0o600);
    }
    assert.throws(() => createChatStore({ dir }), 'a superseded host cannot open a divergent JSON store');
  } finally { inspect.close(); }
});

test('migrates interrupted snapshots, conflicts, archival metadata, journals, damage and deletion fences', async t => {
  const { dir, paths, open } = profile(t);
  const legacy = createChatStore({ dir });
  const old = { ...sample('old'), archived: true, archivedAt: '2020-05-01', opaque: { fields: [1, true, null] } };
  const disputed = { ...old, messages: [{ id: 'alternative', photos: [{ id: 'conflict' }] }] };
  await legacy.save('old', json(old));
  await assert.rejects(legacy.save('old', json(disputed), { baseRev: 0 }), code('chat-conflict'));
  await legacy.remove('deleted');
  const next = { ...old, messages: [...old.messages, { id: 'done', role: 'assistant', content: 'ready' }] };
  writeFileSync(join(legacy.root, 'old.json.tmp-2147483647-1'), json({ v: 1, rev: 2, session: next }));
  writeFileSync(join(legacy.root, 'old.reply.jsonl'), 'recovery-record');
  writeFileSync(join(legacy.root, 'bad.json'), '{"v":1');
  writeFileSync(join(legacy.root, 'future.json'), '{"v":2}');
  writeFileSync(join(legacy.root, 'index.json'), '{"bogus":true}');
  const store = await open();
  assert.equal(store.rev('old'), 2);
  assert.deepEqual((await readCommittedChat(dir, 'old')).session, next);
  assert.equal(readFileSync(join(store.root, 'old.reply.jsonl'), 'utf8'), 'recovery-record');
  assert.equal(existsSync(join(store.root, 'old.json')), false);
  assert.deepEqual(store.list().damaged, ['bad']);
  assert.deepEqual(store.list().newer, ['future']);
  await assert.rejects(store.save('bad', json(sample('bad'))), code('chat-conflict'));
  await assert.rejects(store.remove('future'), code('newer-format'));
  assert.equal(store.deleted('deleted'), true);
  assert.deepEqual((await store.importMany([sample('deleted')])).skipped, ['deleted']);
  const [backup] = await store.listVersions('old');
  assert.deepEqual((await store.readVersion('old', backup.token)).session, disputed);
  assert.deepEqual(store.photoIds(), new Set(['shared', 'conflict']));
  await store.save('second', json(sample('second')), { baseRev: 0 });
  await store.trash('old', { baseRev: 2, restore: false });
  await store.close();
  const rollback = await open({ target: 'rollback' });
  assert.equal(rollback.incremental, false);
  assert.equal(existsSync(paths.database), false);
  assert.equal(rollback.rev('old'), 3);
  assert.equal(rollback.summary('old').archived, true);
  assert.ok(rollback.summary('old').trashedAt);
  assert.deepEqual((await rollback.readVersion('old', backup.token)).session, disputed);
  await rollback.remove('second', { baseRev: 1 });
  await rollback.save('new', json(sample('new')), { baseRev: 0 });
  await rollback.close();
  const upgraded = await open({ target: 'sqlite' });
  assert.equal(upgraded.incremental, true);
  assert.equal(upgraded.deleted('second'), true);
  assert.equal(upgraded.deleted('deleted'), true);
  assert.equal(upgraded.rev('new'), 1);
  assert.equal(existsSync(paths.rollback), false);
  assert.ok(upgraded.summary('old').trashedAt);
  await upgraded.trash('old', { baseRev: 3, restore: true });
  assert.deepEqual((await readCommittedChat(dir, 'old')).session, next);
  await upgraded.remove('old', { baseRev: 4 });
  assert.deepEqual(upgraded.photoIds(), new Set(['shared']));
  assert.equal(await upgraded.readVersion('old', backup.token), null);
  await assert.rejects(upgraded.save('OLD', json(sample('OLD')), { baseRev: 0 }), code('chat-deleted'));
  assert.equal(readFileSync(join(upgraded.root, 'bad.json'), 'utf8'), '{"v":1');
  assert.equal(readFileSync(join(upgraded.root, 'future.json'), 'utf8'), '{"v":2}');
});

test('all term matches use visible content, filenames, Unicode and message boundaries, including degraded filters', async t => {
  const { open, paths } = profile(t);
  const db = await open();
  const one = sample('a');
  one.archived = true;
  await db.save('a', json(one), { baseRev: 0 });
  assert.deepEqual(await db.search('hidden archive'), []);
  assert.equal((await db.search('résULTATS'))[0].excerpt, 'Résultats.md');
  assert.equal((await db.search('你好'))[0].messageId, 'answer');
  assert.equal((await db.search('års'))[0], undefined);
  assert.equal((await db.search('years day'))[0].messageId, 'answer');
  assert.equal((await db.search('café new years day'))[0].messageId, 'answer');
  const direct = new DatabaseSync(paths.database);
  try { direct.exec('UPDATE filters SET bits=zeroblob(2048)'); } finally { direct.close(); }
  assert.equal((await db.search('vienna'))[0].rev, 1);
  await assert.rejects(db.trash('a', { baseRev: 0, restore: false }), code('chat-conflict'));
  const { rev, trashedAt } = await db.trash('a', { baseRev: 1, restore: false });
  assert.ok(Date.parse(trashedAt));
  assert.deepEqual(await db.search('vienna'), []);
  await db.trash('a', { baseRev: rev, restore: true });
  assert.equal((await db.search('vienna'))[0].rev, 3);
  const aborted = new AbortController();
  const pending = db.search('years', aborted.signal);
  aborted.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal((await db.search('years'))[0].messageId, 'human');
});

test('a stale window cannot delete or replace another revision, including after Trash and expiry', async t => {
  const { dir, open } = profile(t);
  const original = sample('one');
  const old = { ...sample('expired'), trashedAt: '2020-01-01T00:00:00.000Z' };
  await createChatStore({ dir }).save('expired', json(old));
  const store = await open();
  await assert.rejects(store.trash('expired', { baseRev: 1, restore: true }), code('trash-expired'));
  await store.save('one', json(original), { baseRev: 0 });
  const outcomes = await Promise.allSettled(['a','b'].map(title => store.save('one', json({ ...original, title }), { baseRev: 1 })));
  assert.equal(outcomes.filter(o => o.status === 'fulfilled').length, 1);
  assert.equal(outcomes.filter(o => o.reason?.code === 'chat-conflict').length, 1);
  assert.deepEqual(store.list().conflicts, ['one']);
  for (let i = 0; i < 7; i++) {
    await assert.rejects(store.save('one', json({ ...original, title: String(i) }), { baseRev: 1 }), code('chat-conflict'));
  }
  assert.equal((await store.listVersions('one')).length, 5);
  await assert.rejects(store.remove('one', { baseRev: 1 }), code('chat-conflict'));
  assert.equal(store.rev('one'), 2);
  await store.trash('one', { baseRev: 2, restore: false });
  await assert.rejects(store.save('one', json(original), { baseRev: 3 }), code('chat-conflict'));
});

test('SQLITE_FULL aborts all changes to a revision, including summaries and photo references', () => {
  const db = new DatabaseSync(':memory:');
  try {
    db.exec('PRAGMA foreign_keys=ON; ' + schema);
    const chats = createSqlChats(db);
    const tiny = sample('one');
    chats.save('one', json(tiny), { baseRev: 0 });
    const pages = db.prepare('PRAGMA page_count').get().page_count;
    db.exec('PRAGMA max_page_count=' + pages);
    const large = { ...tiny, title: 'failed', messages: [{ role: 'user', content: 'a'.repeat(200000), photos: [{ id: 'new' }] }] };
    assert.throws(() => chats.save('one', json(large), { baseRev: 1 }), err => (err.errcode & 255) === 13);
    assert.deepEqual(readEnvelope(db, 'one').session, tiny);
    assert.equal(chats.list().chats[0].summary.title, tiny.title);
    assert.deepEqual(chats.list().chats[0].summary.photoIds, ['shared']);
    db.exec('PRAGMA max_page_count=10000');
    assert.equal(chats.save('one', json(large), { baseRev: 1 }).entry.rev, 2);
  } finally { db.close(); }
});

test('a missing or newer active database never creates an empty replacement', async t => {
  const { paths, open } = profile(t);
  const store = await open();
  await store.save('one', json(sample('one')), { baseRev: 0 });
  await store.close();
  const db = new DatabaseSync(paths.database);
  db.exec('PRAGMA user_version=65535');
  db.close();
  await assert.rejects(open(), code('newer-format'));
  const reader = new DatabaseSync(paths.database, { readOnly: true });
  try { assert.deepEqual(readEnvelope(reader, 'one').session, sample('one')); } finally { reader.close(); }
  rmSync(paths.database);
  await assert.rejects(open(), code('storage-layout'));
  assert.equal(existsSync(paths.database), false);
});

test('a damaged marker file is written again from what lies there, but never while a copy was under way', async t => {
  const { dir, paths, open } = profile(t), first = await open(), names = [paths.mode, paths.legacy]; await first.save('one', json(sample('one')), { baseRev: 0 }); await first.close();
  const check = async where => {
    const whole = names.map(f => readFileSync(f, 'utf8'));
    for (const bad of ['', '\0'.repeat(6), 'x'.repeat(400)]) {
      for (const f of names) writeFileSync(f, bad);
      const store = await open(); assert.deepEqual(JSON.parse(await store.read('one')).session ?? JSON.parse(await store.read('one')), sample('one'), where); await store.close();
      assert.deepEqual(names.map(f => readFileSync(f, 'utf8')), whole, where);
    }
  };
  await check('sqlite'); await (await open({ target: 'rollback' })).close(); await check('rollback'); await (await open({ target: 'sqlite' })).close();
  writeFileSync(paths.mode, ''); writeFileSync(join(paths.home, 'copying'), 'rollback');
  await assert.rejects(open(), code('storage-layout')); assert.equal(readFileSync(paths.mode, 'utf8'), '');
});

const migration = new URL('../server/chat-migration.mjs', import.meta.url).href;
const library = new URL('../server/chat-library.mjs', import.meta.url).href;
function killAt(dir, action) {
  const child = spawnSync(process.execPath, ['--input-type=module', '--eval', `
    import fs, { mkdirSync } from 'node:fs';
    import { syncBuiltinESMExports } from 'node:module';
    import { activate, lockProfile } from '` + migration + `';
    import { libraryPaths, openChatStore } from '` + library + `';
    const dir = process.argv[1];
    const paths = libraryPaths(dir);
    mkdirSync(paths.home, {recursive:true, mode:0o700});
    function stop() { process.kill(process.pid,'SIGKILL'); }
    ` + action, dir], { timeout: 15000, encoding: 'utf8' });
  // Windows has no signals: a process that kills itself ends with code 1.
  assert.ok(child.signal === 'SIGKILL' || (process.platform === 'win32' && child.status === 1), child.stderr);
}

test('a refused Windows directory move can recover empty and populated profiles', { skip: process.platform !== 'win32' }, async t => {
  for (const [name, populated, phase] of [
    ['fresh', false, 'published'],
    ['existing before copying files', true, 'backup'],
    ['existing during file copy', true, 'copy-files'],
    ['existing after publication', true, 'published'],
  ]) {
    await t.test(name, async t => {
      const { dir, open, paths } = profile(t);
      const original = sample('kept');
      if (populated) {
        await createChatStore({ dir }).save(original.id, json(original));
        writeFileSync(join(paths.legacy, 'bad.json'), '{"v":1');
        writeFileSync(join(paths.legacy, 'keep.reply.jsonl'), 'journal');
      }
      const action = `
        const rename = fs.renameSync;
        const mkdir = fs.mkdirSync;
        let refused = 0;
        fs.renameSync = (from, to) => {
          if (from === paths.legacy && to === paths.root) {
            refused++;
            throw Object.assign(new Error('simulated directory move refusal'), { code: '${populated ? "EPERM" : "EACCES"}' });
          }
          rename(from, to);
          if ('${phase}' === 'backup' && from === paths.legacy && refused === 1) stop();
        };
        fs.mkdirSync = (path, options) => {
          mkdir(path, options);
          if ('${phase}' === 'copy-files' && path === paths.root && refused === 1) stop();
        };
        syncBuiltinESMExports();
        const owner = lockProfile(paths.home);
        try {
          await activate(paths, 'sqlite', event => {
            if (event.phase === '${phase}' && refused === 1) stop();
          });
        } catch (error) {
          console.error(error);
          process.exitCode = 2;
        } finally { owner.close(); }
      `;
      killAt(dir, action);
      assert.equal(existsSync(paths.mode), phase === 'published');
      assert.ok(existsSync(paths.legacy + '.migration-backup'));
      const store = await open();
      assert.equal(store.list().chats.length, populated ? 1 : 0);
      if (populated) {
        assert.equal(store.rev(original.id), 1);
        assert.deepEqual((await readCommittedChat(dir, original.id)).session, original);
        assert.deepEqual(store.list().damaged, ['bad']);
        assert.equal(readFileSync(join(paths.root, 'keep.reply.jsonl'), 'utf8'), 'journal');
      }
      assert.equal(existsSync(paths.legacy + '.migration-backup'), false);
      assert.equal(existsSync(join(paths.home, 'legacy-copy')), false);
      assert.throws(() => createChatStore({ dir }), 'the old host remains fenced off');
      await store.close();
      assert.deepEqual((await open()).list().chats, store.list().chats);
    });
  }
});

test('SIGKILL during copy, publication, rollback and re-upgrade chooses exactly one authority', async t => {
  const { dir, open, paths } = profile(t);
  const initial = sample('q');
  await createChatStore({ dir }).save('q', json(initial));
  for (const [target, phase, expected] of [
    ['sqlite', 'copy', null], ['sqlite', 'published', true],
    ['rollback', 'export', true], ['rollback', 'published', false],
    ['sqlite', 'verified', false], ['sqlite', 'published', true],
  ]) {
    killAt(dir, `const owner=lockProfile(paths.home);
        await activate(paths, '` + target + `', e => { if(e.phase === '` + phase + `' && (e.phase !== 'copy' || e.done > 0)) stop(); });`);
    if (expected === null) {
      assert.equal(existsSync(paths.mode), false);
      assert.deepEqual(JSON.parse(readFileSync(join(paths.legacy, 'q.json'))).session, initial);
      continue;
    }
    const after = await open();
    assert.equal(after.incremental, expected);
    assert.deepEqual((await readCommittedChat(dir, 'q')).session, initial);
    assert.equal(after.rev('q'), 1);
    await after.close();
  }
});

test('SIGKILL after the commit and before receipt processing preserves one revision and its retry', async t => {
  const { dir, open } = profile(t);
  const body = json({ meta: { id: 'q', title: 'Crash' }, from: 0, messages: sample('q').messages });
  const options = { baseRev: 0, operationId: 'first-op', delta: true };
  killAt(dir, `const store=await openChatStore({dir,onSaved:stop});
    await store.save('q', ` + json(body) + ', ' + json(options) + ');');
  const after = await open();
  assert.equal(after.rev('q'), 1);
  assert.equal((await after.save('q', body, options)).rev, 1);
  assert.deepEqual((await readCommittedChat(dir, 'q')).session.messages, sample('q').messages);
});

test('offline preflight inspects the source without converting and reports stable counts after both switches', async t => {
  const { dir, paths, open } = profile(t);
  const old = createChatStore({ dir });
  await old.save('one', json(sample('one')));
  await old.remove('gone');
  function cli(action) {
    return spawnSync(process.execPath, [join(import.meta.dirname, '..', 'scripts', 'chat-storage.mjs'), action, '--data-dir', dir],
      { encoding: 'utf8', timeout: 15000 });
  }
  for (const storage of ['legacy', 'sqlite', 'rollback']) {
    if (storage !== 'legacy') assert.equal(cli(storage).status, 0);
    const result = cli('check');
    assert.equal(result.status, 0, result.stderr);
    assert.ok(!result.stdout.includes('Café'));
    const report = JSON.parse(result.stdout);
    assert.equal(report.storage, storage);
    assert.equal(report.conversations, 1);
    assert.equal(report.messages, 2);
    assert.equal(report.deleted, 1);
    assert.ok(report.estimatedCopyBytes > 0);
    assert.equal(report.pending, null);
    if (storage === 'legacy') assert.equal(existsSync(paths.home), false);
    if (storage === 'sqlite') assert.equal(report.quickCheck, 'ok');
  }
  const live = await open();
  assert.equal(live.incremental, false);
  assert.equal(cli('sqlite').status, 1);
  assert.equal(live.rev('one'), 1);
});

test('a damaged summary is rebuilt from the stored turns, without revising the transcript', async t => {
  const { dir, paths, open } = profile(t);
  const store = await open();
  const original = sample('one');
  original.messages[1].tools = [{ state: 'proposed', live: true }];
  await store.save('one', json(original), { baseRev: 0 });
  await store.close();
  const inspect = new DatabaseSync(paths.database);
  inspect.exec("UPDATE chats SET summary='{'");
  inspect.close();
  const recovered = await open();
  assert.equal(recovered.rev('one'), 1);
  assert.equal(recovered.summary('one').title, original.title);
  assert.equal(recovered.summary('one').needsRecovery, true);
  assert.deepEqual(recovered.photoIds(), new Set(['shared']));
  assert.deepEqual((await readCommittedChat(dir, 'one')).session, original);
});

test('one damaged page of the library: Strata opens, what can be read goes into a new library, the damaged one is kept and the person is told', async t => {
  const { paths, open } = profile(t), first = await open(), N = 12, name = i => 'chat' + String(i).padStart(2, '0');
  const chat = i => ({ ...sample(name(i)), title: 'Chat ' + i, messages: Array.from({ length: 8 }, (_, k) => ({ id: 'm' + k, role: k % 2 ? 'assistant' : 'user', at: '2026-01-0' + (k + 1), content: `word${i} ` + 'text of this chat '.repeat(60) })) });
  for (let i = 0; i < N; i++) await first.save(name(i), json(chat(i)), { baseRev: 0 });
  await first.save('gone', json(sample('gone')), { baseRev: 0 }); await first.remove('gone', { baseRev: 1 }); await first.close();
  const whole = readFileSync(paths.database), look = new DatabaseSync(paths.database, { readOnly: true }), pages = look.prepare('SELECT name,pageno,pagetype FROM dbstat').all(); look.close();
  const page = (table, type) => pages.filter(p => p.name === table && p.pagetype === type).at(-1).pageno, files = () => readdirSync(paths.home).filter(f => f.startsWith('library')).sort();
  const hurt = no => { for (const f of files()) rmSync(join(paths.home, f)); const bytes = Buffer.from(whole); bytes.fill(0, (no - 1) * 4096, no * 4096); writeFileSync(paths.database, bytes); takeFileNotices(); };
  const read = async (store, i) => JSON.parse(await store.read(name(i))).session;
  for (const [table, type] of [['chats', 'leaf'], ['chats', 'internal'], ['unique_name', 'leaf'], ['sqlite_autoindex_chats_1', 'leaf'], ['sqlite_autoindex_messages_1', 'internal'], ['filters', 'leaf'], ['messages', 'leaf']]) {
    const what = table + ' ' + type; if (!pages.some(p => p.name === table && p.pagetype === type)) { assert.equal(type, 'internal', what); continue; }
    hurt(page(table, type)); const store = await open(); let lost = 0;
    for (let i = 0; i < N; i++) {
      const { messages, title } = await read(store, i), want = chat(i).messages; assert.ok(title, what);
      assert.deepEqual(messages, want.filter(m => messages.some(x => x.id === m.id)), what); lost += want.length - messages.length;
      const more = { ...chat(i), messages: [...messages, { id: 'new', role: 'user', content: 'more' }] };
      assert.equal((await store.save(name(i), json(more), { baseRev: store.rev(name(i)) })).conflict, false, what); assert.equal((await read(store, i)).messages.length, messages.length + 1, what);
    }
    assert.ok(table === 'messages' && type === 'leaf' ? lost > 0 && lost < 9 : !lost, `${what}: ${lost} messages lost`);
    assert.equal((await store.search('word3')).length, 1, what); assert.equal(store.deleted('gone'), true, what);
    await store.close(); const kept = files(); assert.equal(kept.length, 2, what + ' ' + kept); assert.match(kept[1], /^library\.sqlite\.damaged-\d+$/);
    assert.deepEqual(takeFileNotices(), [{ kind: 'damaged', file: 'library.sqlite', kept: kept[1], rest: 'part' }], what);
    const again = await open(); assert.equal(again.list().chats.length, N, what); await again.close(); assert.deepEqual(files(), kept, 'mended once');
  }
  // The file was cut off.
  hurt(1); writeFileSync(paths.database, whole.subarray(0, Math.floor(whole.length * 0.7 / 4096) * 4096)); const cut = await open(); assert.ok(cut.list().chats.length > N / 2); await cut.close();
  // The first page is gone: nothing can be read, so nothing is changed.
  hurt(1); await assert.rejects(open(), code('storage-damaged')); assert.deepEqual(files(), ['library.sqlite']); assert.deepEqual(takeFileNotices(), []);
  // The app ended after the damaged library was set aside and before the new one had its name; its old log lies there.
  writeFileSync(paths.database, whole); renameSync(paths.database, paths.database + '.new'); writeFileSync(paths.database + '-wal', 'the log of the damaged one');
  const late = await open(); assert.deepEqual(await read(late, 3), chat(3)); assert.equal(existsSync(paths.database + '.new'), false);
});

test('completed tool and helper histories stay on demand but a pending permission recovers immediately', async t => {
  const { open } = profile(t);
  const store = await open();
  const session = sample('finished');
  session.agents = [{ status:'completed', replies:[{text:'long historical detail'}] }];
  session.messages[1].tools = [{name:'read', state:'done', live:true}];
  await store.save(session.id,json(session),{baseRev:0});
  assert.equal(store.summary('finished').needsRecovery,false);
  assert(!JSON.stringify(store.summary('finished')).includes('long historical detail'));
  assert.deepEqual(JSON.parse(await store.read('finished')).session,session);
  session.messages[1].tools.push({name:'edit',state:'proposed',live:true});
  await store.save(session.id,json(session),{baseRev:1});
  assert.equal(store.summary('finished').needsRecovery,true);
});

test('late pagehide receipt preserves the live checkpoint and allows the exact resumed request to finish', async t => {
  const { open } = profile(t);
  const db = await open(), original = sample('resume');
  const { messages, ...meta } = original;
  const live = { ...messages[1], requestId:'turn-1', streaming:true, content:'partial' };
  const crash = { ...live, streaming:false, interrupted:true, completedAt:null, error:'network error' };
  await db.save(meta.id, json(original), {baseRev:0});
  await db.save(meta.id, json({...meta,messages:[messages[0],live]}), {baseRev:1});
  const send = (answer, first=messages[0], opts={}) => db.save(meta.id, json({meta:{...meta,updatedAt:'2026-12-26'},
    from:0, messages:[first,answer]}), {delta:true,baseRev:1,operationId:'recover',...opts});
  const receipt = await send(crash);
  assert.equal(receipt.rev, 2);
  assert.equal(receipt.preservedCheckpoint, true);
  assert.deepEqual(db.list().conflicts, []);
  assert.equal(db.summary(meta.id).needsRecovery, true);
  await assert.rejects(send({...crash,requestId:'another'}), code('chat-conflict'));
  await assert.rejects(send(crash,{...messages[0],content:'different'}), code('chat-conflict'));
  await assert.rejects(send({...crash,content:'partial plus'}), code('chat-conflict'));
  await assert.rejects(send({...crash,tools:[{id:'one',state:'done'}]}), code('chat-conflict'));
  const finished = {...live,streaming:false,content:'partial and final',completedAt:1};
  const done = await db.save(meta.id,json({meta, from:1, messages:[finished]}),{delta:true,baseRev:receipt.rev,operationId:'complete'});
  assert.equal(done.rev,3);
  assert.equal(done.preservedCheckpoint, undefined);
  assert.equal(db.summary(meta.id).needsRecovery, false);
  await assert.rejects(send(crash,messages[0],{baseRev:2}),code('chat-conflict'));
  assert.equal(JSON.parse(await db.read(meta.id)).session.messages.at(-1).content,'partial and final');
});
