/**
 * The move of the chats from JSON files to history/library.sqlite. A reply that was still being written when Strata ended is held in a side file,
 * `<id>.delta.json` (#7435). It is part of its chat: not one word of it may be lost, and it is never a damaged chat of its own.
 * Every path is temporary.
 */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, lstatSync, mkdtempSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { libraryPaths, openChatStore, readCommittedChat } from '../server/chat-library.mjs';
import { createChatStore } from '../server/chat-store.mjs';
import { removeLast, stopFirst } from './helpers/scratch.mjs';

const chat = (id, messages = 2, size = 10) => ({
  id, title: 'Chat ' + id, workspace: 'w', createdAt: '2026-01-01T00:00:00.000Z', updatedAt: '2026-01-02T00:00:00.000Z',
  messages: Array.from({ length: messages }, (_, i) => ({ id: `${id}-m${i}`, role: i % 2 ? 'assistant' : 'user', content: String.fromCharCode(97 + i % 26).repeat(size) })),
});
const reply = (id, content) => ({ id, role: 'assistant', content, streaming: true, requestId: 'r1' });

function profile(t) {
  const dir = removeLast(t, mkdtempSync(join(tmpdir(), 'strata-delta-')));
  return {
    dir, paths: libraryPaths(dir), legacy: createChatStore({ dir }), files: join(dir, 'chats'),
    async open(options = {}) { const store = await openChatStore({ dir, ...options }); stopFirst(t, () => store.close()); return store; },
  };
}
const session = async (dir, id) => (await readCommittedChat(dir, id)).session;
/** The names in a folder. After the move the old folder is a small guard file, which keeps an older Strata from starting a second history there. */
const names = folder => existsSync(folder) && lstatSync(folder).isDirectory() ? readdirSync(folder) : [];

test('words that only the side file holds are in the library, and neither file is left behind', async t => {
  const { dir, legacy, files, open } = profile(t);
  const appended = chat('appended'), grown = chat('grown', 4);
  await legacy.save('appended', JSON.stringify(appended));
  await legacy.save('grown', JSON.stringify(grown));
  await legacy.save('plain', JSON.stringify(chat('plain')));
  // A new message, and a longer version of the last one; with the title and counts of that moment.
  await legacy.saveMessageDelta('appended', { baseRev: 1, message: reply('new', 'The first half of an answer, 岩 •'), updatedAt: '2026-01-03T00:00:00.000Z', tokensOut: 42 });
  await legacy.saveMessageDelta('grown', { baseRev: 1, message: { ...grown.messages[3], content: 'grown further' }, title: 'Renamed meanwhile' });

  const store = await open();
  const a = await session(dir, 'appended'), g = await session(dir, 'grown');
  assert.deepEqual(a.messages, [...appended.messages, reply('new', 'The first half of an answer, 岩 •')]);
  assert.equal(a.updatedAt, '2026-01-03T00:00:00.000Z');
  assert.equal(a.tokensOut, 42);
  assert.deepEqual(g.messages.map(m => m.content), [...grown.messages.slice(0, 3).map(m => m.content), 'grown further']);
  assert.equal(g.title, 'Renamed meanwhile');
  const list = store.list();
  assert.deepEqual(list.chats.map(c => c.id).sort(), ['appended', 'grown', 'plain'], 'a side file is not a chat');
  assert.deepEqual(list.damaged, []);
  assert.deepEqual(list.newer, []);
  assert.equal(lstatSync(files).isFile(), true);
  for (const folder of [files, store.root]) assert.deepEqual(names(folder).filter(n => n.endsWith('.json')), [], folder);
});

test('a side file from before the last full save adds nothing; one that cannot be read is kept, and the chat is whole', async t => {
  const { dir, legacy, files, open } = profile(t);
  for (const id of ['stale', 'torn', 'ahead']) await legacy.save(id, JSON.stringify(chat(id)));
  await legacy.save('stale', JSON.stringify({ ...chat('stale'), title: 'Second save' }), { baseRev: 1 });
  writeFileSync(join(files, 'stale.delta.json'), JSON.stringify({ v: 1, baseRev: 1, message: reply('old', 'overtaken') }));
  writeFileSync(join(files, 'torn.delta.json'), '{"v":1,"baseRev":1,"message":{"id":"x","cont');
  writeFileSync(join(files, 'ahead.delta.json'), JSON.stringify({ v: 1, baseRev: 9, message: reply('future', 'of a revision that is not here') }));
  writeFileSync(join(files, 'orphan.delta.json'), JSON.stringify({ v: 1, baseRev: 1, message: reply('x', 'no chat') }));
  const kept = Object.fromEntries(['torn', 'ahead', 'orphan'].map(id => [id, readFileSync(join(files, id + '.delta.json'), 'utf8')]));

  const store = await open();
  for (const id of ['stale', 'torn', 'ahead']) assert.deepEqual((await session(dir, id)).messages, chat(id).messages, id);
  assert.equal((await session(dir, 'stale')).title, 'Second save');
  assert.deepEqual(store.list().damaged, [], 'none of them is offered as a damaged chat');
  const left = [files, store.root].flatMap(folder => names(folder).filter(n => n.endsWith('.delta.json')).map(n => join(folder, n)));
  assert.deepEqual(Object.fromEntries(left.map(p => [p.split(/[\\/]/).pop().replace('.delta.json', ''), readFileSync(p, 'utf8')])), kept);
});

test('a hard stop at any moment of the move leaves the words in the old files or in the library, never in neither', async t => {
  const migration = new URL('../server/chat-migration.mjs', import.meta.url).href, library = new URL('../server/chat-library.mjs', import.meta.url).href;
  for (const phase of ['copy', 'verified', 'published']) {
    const { dir, legacy, files, paths, open } = profile(t);
    await legacy.save('q', JSON.stringify(chat('q')));
    await legacy.saveMessageDelta('q', { baseRev: 1, message: reply('late', 'kept through ' + phase) });
    const before = readFileSync(join(files, 'q.delta.json'), 'utf8');
    const child = spawnSync(process.execPath, ['--input-type=module', '--eval', `
      import { mkdirSync } from 'node:fs';
      import { activate, lockProfile } from '${migration}';
      import { libraryPaths } from '${library}';
      const paths = libraryPaths(process.argv[1]);
      mkdirSync(paths.home, { recursive: true, mode: 0o700 });
      const owner = lockProfile(paths.home);
      await activate(paths, 'sqlite', e => { if (e.phase === '${phase}') process.kill(process.pid, 'SIGKILL'); });
      console.log('not stopped');`, dir], { timeout: 15000, encoding: 'utf8' });
    assert.doesNotMatch(child.stdout, /not stopped/, phase + child.stderr);
    if (!existsSync(paths.mode)) assert.equal(readFileSync(join(files, 'q.delta.json'), 'utf8'), before, phase + ': nothing was removed before the library is in use');
    const store = await open();
    assert.deepEqual((await session(dir, 'q')).messages, [...chat('q').messages, reply('late', 'kept through ' + phase)], phase);
    assert.deepEqual(store.list().damaged, []);
    assert.equal(existsSync(join(files, 'q.delta.json')), false, phase);
    await store.close();
  }
});

test('the way back to JSON files has the words too', async t => {
  const { dir, paths, legacy, open } = profile(t);
  await legacy.save('q', JSON.stringify(chat('q')));
  await legacy.saveMessageDelta('q', { baseRev: 1, message: reply('late', 'and back again') });
  await (await open()).close();
  const back = await open({ target: 'rollback' });
  assert.equal(back.incremental, false);
  assert.equal(JSON.parse(readFileSync(join(paths.rollback, 'chats', 'q.json'), 'utf8')).session.messages.at(-1).content, 'and back again');
  assert.equal((await session(dir, 'q')).messages.length, 3);
});

test('a reply streamed into a large chat writes the reply, not the chat, and a deleted chat gives its space back', async t => {
  const { paths, open } = profile(t);
  const store = await open();
  const big = chat('big', 40, 50_000);                       // 2 MB
  const { messages, ...meta } = big;
  await store.save('big', JSON.stringify({ meta, from: 0, messages }), { baseRev: 0, delta: true, operationId: 'all' });
  const size = () => ['', '-wal'].reduce((n, s) => n + (existsSync(paths.database + s) ? statSync(paths.database + s).size : 0), 0);
  const start = size();
  let rev = 1, sent = 0;
  for (let i = 1; i <= 20; i++) {
    const body = JSON.stringify({ meta, from: 40, messages: [reply('live', 'word '.repeat(i * 20))] });
    sent += body.length;
    rev = (await store.save('big', body, { baseRev: rev, delta: true, operationId: 'step' + i, durable: false })).rev;
  }
  const written = size() - start;
  assert.ok(sent < 40_000, 'the page sends only the new message: ' + sent);
  // 20 saves of the whole chat would be 40 MB. What is written is pages of the reply, its row and its search filter.
  assert.ok(written < 4_000_000, 'written for 20 saves: ' + written);

  await store.save('small', JSON.stringify(chat('small')), { baseRev: 0 });
  await store.remove('big', { baseRev: rev });
  await store.close();
  assert.equal(existsSync(paths.database + '-wal') ? statSync(paths.database + '-wal').size : 0, 0, 'closing empties the log');
  const db = new DatabaseSync(paths.database, { readOnly: true });
  try {
    assert.equal(db.prepare('PRAGMA auto_vacuum').get().auto_vacuum, 2);
    assert.equal(db.prepare('PRAGMA quick_check').get().quick_check, 'ok');
  } finally { db.close(); }
  assert.ok(statSync(paths.database).size < 300_000, 'after the 2 MB chat was deleted: ' + statSync(paths.database).size);
});
