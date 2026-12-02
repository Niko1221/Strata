// 0.2.24 release blocker (REL-0224): archived chats expire seven days after they were archived, but a chat archived by 0.2.23 has no archivedAt
// and was judged by its last update, so the first start deleted every chat archived more than a week ago. Such a chat is stamped first.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = join(import.meta.dirname, '..');
const built = await build({
  stdin: {
    contents: `export { splitExpiredArchivedSessions, stampLegacyArchivedSessions, pruneExpiredArchivedSessions, toggleArchive, newSession, getState, ARCHIVED_CHAT_RETENTION_MS, archivedChatRetentionEnabled, setArchivedChatRetentionEnabled } from './src/lib/store';`,
    resolveDir: root, loader: 'ts',
  },
  bundle: true, write: false, format: 'esm', platform: 'node', jsx: 'automatic', logLevel: 'silent',
  loader: { '.json': 'json', '.tsx': 'tsx', '.css': 'empty', '.woff2': 'empty', '.woff': 'empty', '.ttf': 'empty' },
  banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" },
});
const tmp = mkdtempSync(join(tmpdir(), 'strata-archive-expiry-'));
writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
const { splitExpiredArchivedSessions, stampLegacyArchivedSessions, pruneExpiredArchivedSessions, toggleArchive, newSession, getState, ARCHIVED_CHAT_RETENTION_MS, archivedChatRetentionEnabled, setArchivedChatRetentionEnabled } =
  await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
rmSync(tmp, { recursive: true, force: true });

const DAY = 24 * 60 * 60 * 1000;
const NOW = Date.parse('2026-12-10T12:00:00Z');
const base = { title: 't', createdAt: '2026-10-01T00:00:00Z', updatedAt: '2026-10-02T00:00:00Z', messages: [], workspace: 'w', tokensIn: 0, tokensOut: 0 };

test('a chat archived before archivedAt existed is never judged by its last update', () => {
  const legacy = { ...base, id: 'legacy', archived: true };                  // updated 69 days ago, no archivedAt
  const { kept, expired } = splitExpiredArchivedSessions([legacy], NOW);
  assert.deepEqual(kept.map(s => s.id), ['legacy']);
  assert.deepEqual(expired, []);
});

test('stamping gives a legacy archived chat archivedAt = now and leaves every other chat as it is', () => {
  const nowIso = new Date(NOW).toISOString();
  const sessions = [
    { ...base, id: 'legacy', archived: true },
    { ...base, id: 'dated', archived: true, archivedAt: '2026-12-01T00:00:00.000Z' },
    { ...base, id: 'active', archived: false },
  ];
  const out = stampLegacyArchivedSessions(sessions, nowIso);
  assert.equal(out.stamped, 1);
  assert.equal(out.sessions[0].archivedAt, nowIso);
  assert.equal(out.sessions[1], sessions[1]);
  assert.equal(out.sessions[2], sessions[2]);
  assert.equal(sessions[0].archivedAt, undefined, 'the input is not changed');
  assert.equal(stampLegacyArchivedSessions(out.sessions, nowIso).stamped, 0, 'a second stamp has nothing to do');
  const dated = sessions.slice(1);
  assert.equal(stampLegacyArchivedSessions(dated, nowIso).sessions, dated, 'nothing to stamp: the same list comes back');
});

test('archives are kept until retention is explicitly enabled', () => {
  const values = new Map();
  globalThis.localStorage = { getItem: key => values.get(key) ?? null, setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key) };
  const chat = newSession();
  toggleArchive(chat.id, new Date(NOW - 100 * DAY).toISOString());
  assert.equal(archivedChatRetentionEnabled(), false);
  assert.equal(pruneExpiredArchivedSessions(NOW), 0);
  assert.ok(getState().sessions.find(s => s.id === chat.id));
  setArchivedChatRetentionEnabled(true, NOW);
  assert.equal(archivedChatRetentionEnabled(), true);
  assert.equal(getState().sessions.find(s => s.id === chat.id).archivedAt, new Date(NOW).toISOString());
  assert.equal(pruneExpiredArchivedSessions(NOW + 6 * DAY), 0);
  setArchivedChatRetentionEnabled(false, NOW);
  assert.equal(pruneExpiredArchivedSessions(NOW + 100 * DAY), 0);
  toggleArchive(chat.id);
  setArchivedChatRetentionEnabled(true, NOW);
});

test('a legacy chat survives the first load and the next hourly pass, is stamped, and expires seven days after the stamp', () => {
  const state0 = getState();
  const chat = newSession();
  const id = chat.id;
  // archived by 0.2.23: archived true, no archivedAt, last updated long ago
  toggleArchive(id, '2026-10-02T00:00:00.000Z');
  const mine = () => getState().sessions.find(s => s.id === id);
  assert.ok(mine(), 'the chat exists');
  Object.assign(mine(), { archived: true, updatedAt: '2026-10-02T00:00:00.000Z', createdAt: '2026-10-01T00:00:00.000Z' });
  delete mine().archivedAt;
  assert.equal(mine().archivedAt, undefined);

  assert.equal(pruneExpiredArchivedSessions(NOW), 0, 'first load: nothing is deleted');
  assert.ok(mine(), 'the legacy chat is still there');
  assert.equal(mine().archivedAt, new Date(NOW).toISOString(), 'and it is stamped with now');

  assert.equal(pruneExpiredArchivedSessions(NOW + 60 * 60 * 1000), 0, 'the next hourly pass keeps it');
  assert.ok(mine());
  assert.equal(pruneExpiredArchivedSessions(NOW + 7 * DAY - 1000), 0, 'just before seven days it is still kept');
  assert.ok(mine());
  assert.equal(pruneExpiredArchivedSessions(NOW + 7 * DAY), 1, 'seven days after the stamp it expires');
  assert.equal(mine(), undefined, 'and is deleted');
  assert.ok(state0.sessions.length >= 0);
});

test('a chat archived with archivedAt keeps the seven-day rule, and a pass that stamps deletes nothing', () => {
  const dated = newSession(), legacy = newSession();
  toggleArchive(dated.id, new Date(NOW - 8 * DAY).toISOString());            // archived 8 days ago, with its date
  toggleArchive(legacy.id, '2026-10-02T00:00:00.000Z');
  delete getState().sessions.find(s => s.id === legacy.id).archivedAt;       // the other one is a legacy chat
  assert.equal(pruneExpiredArchivedSessions(NOW), 0, 'this pass stamps the legacy chat, so it deletes nothing, not even the dated one');
  assert.ok(getState().sessions.find(s => s.id === dated.id));
  assert.ok(getState().sessions.find(s => s.id === legacy.id)?.archivedAt);
  assert.equal(pruneExpiredArchivedSessions(NOW + 1000), 1, 'the next pass deletes the chat archived with a date 8 days ago');
  assert.equal(getState().sessions.find(s => s.id === dated.id), undefined);
  assert.ok(getState().sessions.find(s => s.id === legacy.id), 'the legacy chat has a week from its stamp');
  assert.equal(ARCHIVED_CHAT_RETENTION_MS, 7 * DAY);
});

test('the load and the hourly pass both go through the one function that stamps first', () => {
  const src = readFileSync(join(root, 'src/lib/store.ts'), 'utf8');
  assert.match(src, /const stamp = stampLegacyArchivedSessions\(state\.sessions/);
  assert.doesNotMatch(src, /s\.archivedAt \?\? s\.updatedAt \?\? s\.createdAt/, 'no fallback to the last update or the creation date');
  assert.equal((src.match(/pruneExpiredArchivedSessions\(\)/g) ?? []).length >= 3, true, 'start (online and offline) and the hourly sweep');
});
