/**
 * #11352: files stay with the chat they were added to.
 * Files that wait or are still being read are kept by chat id (src/lib/draft-files.ts), so switching from chat A to chat B (or going to
 * Models and back) before sending, or before a file has been read, never loses A's files and never drops them into B.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const read = p => readFileSync(here(`../${p}`), 'utf8');

async function loadModule() {
  const memory = new Map();
  globalThis.sessionStorage = { getItem: k => memory.get(k) ?? null, setItem: (k, v) => void memory.set(k, String(v)), removeItem: k => void memory.delete(k) };
  globalThis.localStorage ??= globalThis.sessionStorage;
  const result = await build({
    entryPoints: [here('../src/lib/draft-files.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') },
    loader: { '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}
const noPictures = { ok: false, message: '' };
const names = list => list.files.map(f => f.name);

test('#11352: files stay with their chat across chat switches and unmount/remount', async () => {
  const d = await loadModule();
  await d.addDraftFiles('chatA', [new File(['hello A'], 'notes.txt'), new File(['%PDF-1.7'], 'spec.pdf')], noPictures);

  // Switch to chat B: B has no files; A keeps both.
  assert.deepEqual(names(d.draftFiles('chatB')), []);
  assert.deepEqual(names(d.draftFiles('chatA')), ['notes.txt', 'spec.pdf']);

  await d.addDraftFiles('chatB', [new File(['hello B'], 'b.md')], noPictures);
  assert.deepEqual(names(d.draftFiles('chatA')), ['notes.txt', 'spec.pdf']);
  assert.deepEqual(names(d.draftFiles('chatB')), ['b.md']);

  // Removing one file from A does not touch B.
  d.removeDraftFile('chatA', d.draftFiles('chatA').files[0].id);
  assert.deepEqual(names(d.draftFiles('chatA')), ['spec.pdf']);
  assert.deepEqual(names(d.draftFiles('chatB')), ['b.md']);

  // Deleting chat B drops only B's files.
  d.clearDraftFiles('chatB');
  assert.deepEqual(names(d.draftFiles('chatB')), []);
  assert.deepEqual(names(d.draftFiles('chatA')), ['spec.pdf']);
  d.clearDraftFiles('chatA');
  assert.deepEqual(names(d.draftFiles('chatA')), []);
});

test('#11352: a file that is still being read when the person goes to chat B ends up in chat A only', async () => {
  const d = await loadModule();
  let release;
  const slow = Object.assign(new File(['late text'], 'late.txt'), { text: () => new Promise(r => { release = () => r('late text'); }) });
  const adding = d.addDraftFiles('chatA', [slow], noPictures);
  assert.equal(d.draftFiles('chatA').files[0].state, 'reading');

  // The person is on chat B now and adds a file of their own there.
  await d.addDraftFiles('chatB', [new File(['b'], 'b.txt')], noPictures);
  release();
  await adding;
  assert.deepEqual(names(d.draftFiles('chatB')), ['b.txt'], 'chat B never receives the file of chat A');
  assert.deepEqual(names(d.draftFiles('chatA')), ['late.txt'], 'chat A has it when the person returns');
  assert.equal(d.draftFiles('chatA').files[0].state, 'ready');

  // Clearing the chat while its file is read does not bring the file back.
  const again = d.addDraftFiles('chatA', [slow], noPictures);
  d.clearDraftFiles('chatA');
  release();
  await again;
  assert.deepEqual(names(d.draftFiles('chatA')), []);
});

test('#11352: the composer reads and writes the files of its own chat', () => {
  const chatSrc = read('src/screens/Chat.tsx');
  const controlsSrc = read('src/components/ComposerControls.tsx');
  const storeSrc = read('src/lib/store.ts');

  assert.match(chatSrc, /useDraftFiles\(session\?\.id\)/);
  assert.doesNotMatch(chatSrc, /setAttachedFiles/, 'no file list lives in the component, where a chat switch would clear it');
  assert.match(controlsSrc, /const owner = ensureChat\(\);\s*const issues = await addDraftFiles\(owner,/, 'the chat is fixed before the first file is read');
  assert.match(storeSrc, /clearDraftFiles\(id\)/, 'deleting a chat drops its waiting files');
});
