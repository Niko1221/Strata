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
    contents: `export { expiredTrash, pruneExpiredTrash, toggleArchive, newSession, getState, TRASH_RETENTION_MS } from './src/lib/store';`,
    resolveDir: root, loader: 'ts',
  },
  bundle: true, write: false, format: 'esm', platform: 'node', jsx: 'automatic', logLevel: 'silent',
  loader: { '.json': 'json', '.tsx': 'tsx', '.css': 'empty', '.woff2': 'empty', '.woff': 'empty', '.ttf': 'empty' },
  banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" },
});
const tmp = mkdtempSync(join(tmpdir(), 'strata-archive-expiry-'));
writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
const { expiredTrash, pruneExpiredTrash, toggleArchive, newSession, getState, TRASH_RETENTION_MS } =
  await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
rmSync(tmp, { recursive: true, force: true });

const DAY = 24 * 60 * 60 * 1000;
const NOW = Date.parse('2026-12-10T12:00:00Z');
const base = { title: 't', createdAt: '2026-10-01T00:00:00Z', updatedAt: '2026-10-02T00:00:00Z', messages: [], workspace: 'w', tokensIn: 0, tokensOut: 0 };

test('old, undated and malformed archives remain permanent after an offline year', () => {
  const sessions = [undefined, 'bad', base.createdAt].map((archivedAt,i) => ({...base,id:String(i),archived:true,archivedAt}));
  assert.deepEqual(expiredTrash(sessions, NOW + 365 * DAY, new Set()), []);
  assert.equal(sessions[0].archivedAt, undefined);
});

test('only an explicit move to Trash can expire, exactly at the seven-day boundary', () => {
  assert.equal(TRASH_RETENTION_MS, 7*DAY);
  const old = {...base,id:'a',archived:true,archivedAt:base.createdAt,trashedAt:new Date(NOW).toISOString()};
  const restored = {...old,id:'b',trashedAt:undefined};
  const rows = [old,restored,{...old,id:'c',trashedAt:'broken'}, {...old,id:'d'}];
  assert.deepEqual(expiredTrash(rows, NOW + 7*DAY-1, new Set()), []);
  assert.deepEqual(expiredTrash(rows, NOW + 7*DAY, new Set(['d'])), [old]);
});

test('archiving and restoring do not create a deadline or erase an offline conversation', () => {
  const s = newSession();
  toggleArchive(s.id,base.createdAt);
  const saved = () => getState().sessions.find(row=>row.id === s.id);
  assert.equal(saved().archived,true);
  assert.equal(saved().trashedAt,undefined);
  pruneExpiredTrash(NOW);
  assert.equal(saved().archivedAt,base.createdAt);
  toggleArchive(s.id);
  assert.equal(saved().archived,false);
  assert.equal(saved().archivedAt,undefined);
});

test('only a connected window with a completed read can sweep trash', () => {
  const src = readFileSync(join(root, 'src/lib/store.ts'),'utf8');
  assert.match(src,/trashSweep = setInterval/);
  assert.match(src,/if \(!chatsRead \|\| state.historyOffline\) return;/);
  assert.doesNotMatch(src,/pruneExpiredArchivedSessions|stampLegacyArchivedSessions/);
});
