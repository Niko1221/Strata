#!/usr/bin/env node
/** Disposable migration and churn benchmark. Uses the same 80-turn shape as
 * docs/chat-scale-review/storage-model.mjs. No GPU, inference or personal data. */
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, statfsSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { libraryPaths, openChatStore, readCommittedChat } from '../server/chat-library.mjs';

const createdAt = '2026-03-16T12:15:00.000Z';
const turns = 80;
function metadata(id) {
  return { id, title: 'Weekly project review', workspace: '/Projects/Survey', createdAt, updatedAt: createdAt, tokensIn: 0, tokensOut: 0 };
}
function prompt(i) {
  return { id: 'msg' + i, role: 'user', at: createdAt, content: 'Q'.repeat(400) };
}
function answer(i, done) {
  const turn = { id: 'answer' + i, role: 'assistant', content: '', at: createdAt, requestId: 'request' + i, streaming: true };
  return done ? { ...turn, content: 'A'.repeat(4600), streaming: false, tokens: 1150, inputTokens: 2500,
    usageSource: 'reported', model: 'Synthetic', durationMs: 2600 } : turn;
}
const round = value => Math.round(value * 10) / 10;
const size = path => statSync(path).size;

async function measure(history) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-storage-probe-'));
  const { legacy, database } = libraryPaths(dir);
  const result = { history };
  const id = 'thread000000';
  const wal = database + '-wal';
  let store, reader;
  try {
    const { bavail, bsize } = statfsSync(dir);
    if (bavail * bsize < 1024 ** 3 + history * 1_500_000) throw new Error('Insufficient free space for the disposable benchmark.');
    mkdirSync(legacy);
    const messages = Array.from({ length: turns }, (_, i) => [prompt(i), answer(i, true)]).flat();
    result.originalBytes = 0;
    for (let i = 1; i <= history; i++) {
      const session = { ...metadata('thread' + String(i).padStart(6, '0')), messages, tokensIn: 200000, tokensOut: 92000 };
      const path = join(legacy, session.id + '.json');
      writeFileSync(path, JSON.stringify({ v: 1, rev: 160, savedAt: createdAt, session }), { mode: 0o600 });
      result.originalBytes += size(path);
    }
    const start = performance.now();
    const before = process.memoryUsage.rss();
    store = await openChatStore({ dir });
    result.firstOpenMs = round(performance.now() - start);
    assert.equal(store.list().chats.length, history);
    result.firstOpenRssDelta = process.memoryUsage.rss() - before;
    await store.close();
    result.migratedDatabaseBytes = size(database);
    const second = performance.now();
    store = await openChatStore({ dir });
    result.reopenMs = round(performance.now() - second);
    result.indexWireBytes = Buffer.byteLength(JSON.stringify(store.list()));
    const query = performance.now();
    assert.deepEqual(await store.search('missing-term'), []);
    result.negativeSearchMs = round(performance.now() - query);

    // Keep a read transaction open to prevent WAL recycling, then measure the
    // WAL growth. Database checkpoints and device writes are separate costs.
    reader = new DatabaseSync(database, { readOnly: true });
    reader.exec('BEGIN; SELECT id FROM chats LIMIT 1;');
    const startWal = size(wal);
    const meta = metadata(id);
    const durations = [];
    let rev = 0, payload = 0;
    async function put(from, messages) {
      const text = JSON.stringify({ meta, from, messages });
      payload += Buffer.byteLength(text);
      const at = performance.now();
      const saved = await store.save(id, text, { baseRev: rev, operationId: crypto.randomUUID(), delta: true });
      durations.push(performance.now() - at);
      assert.equal(saved.rev, ++rev);
    }
    for (let i = 0; i < turns; i++) {
      await put(i * 2, [prompt(i), answer(i, false)]);
      meta.tokensIn += 2500;
      meta.tokensOut += 1150;
      await put(i * 2 + 1, [answer(i, true)]);
    }
    assert.deepEqual((await readCommittedChat(dir, id)).session, { ...meta, messages });
    result.saves = rev;
    result.addedDeltaBytes = payload;
    result.addedWalBytes = size(wal) - startWal;
    result.saveP95Ms = round(durations.sort((a, b) => a - b)[Math.ceil(0.95 * rev) - 1]);
    reader.close();
    reader = null;
    await store.close();
    result.addedDatabaseBytes = size(database) - result.migratedDatabaseBytes;
    return result;
  } finally {
    reader?.close();
    await store?.close();
    rmSync(dir, { recursive: true, force: true, maxRetries: 3 });
  }
}

const cases = [];
for (const n of [0, 100, 1000]) cases.push(await measure(n));
console.log(JSON.stringify({ node: process.version, platform: process.platform, arch: process.arch, turns, textBytesPerConversation: turns * 5000, cases }, null, 2));
