import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { build, transform } from 'esbuild';

const { code } = await transform(await readFile(new URL('../src/lib/chat-attach-file.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' });
const { uploadChatFile, FILE_ACCEPT } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

const root = resolve(import.meta.dirname, '..');
const draftBundle = await build({
  entryPoints: [resolve(root, 'src/lib/draft-files.ts')],
  bundle: true, write: false, platform: 'node', format: 'esm',
  plugins: [{ name: 'stub', setup(b) {
    b.onResolve({ filter: /^\.\/(ui-resume|chat-photos)$/ }, a => ({ path: a.path, namespace: 'stub' }));
    b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
      contents: 'export const syncMissingFiles = () => {}; export const attachChatPhoto = async () => {}; export const pendingChatPhotos = () => []; export const photoBlob = () => null;',
      loader: 'js',
    }));
  } }],
});
const { addDraftFiles, clearDraftFiles, draftFiles, localPreview } = await import(`data:text/javascript;base64,${Buffer.from(draftBundle.outputFiles[0].text).toString('base64')}`);

test('the file dialog lists PDFs and text on Linux: the types sit next to the extensions (#3838, #10316)', () => {
  for (const t of ['image/*', 'application/pdf', 'text/*', '.pdf', '.md', '.rpy']) assert.ok(FILE_ACCEPT.split(',').includes(t), t);
});
test('RenPy .rpy scripts attach and preview as plain text while rejecting binary .rpy and compiled .rpyc (#10316)', async () => {
  const owner = 'test-rpy-owner';
  clearDraftFiles(owner);
  const pics = { ok: false, reason: 'none' };
  const script = new File(['label start:\n    "hello"\n'], 'script.rpy', { type: '' });
  const upper = new File(['label scene:\n    "world"\n'], 'SCENE.RPY', { type: '' });
  const binary = new File(['label bin:\n\u0000\n'], 'binary.rpy', { type: '' });
  const compiled = new File(['RENPY RPC2'], 'script.rpyc', { type: '' });
  await addDraftFiles(owner, [script, upper, binary, compiled], pics);
  const draft = draftFiles(owner);
  assert.deepEqual(draft.files.map(f => f.name), ['script.rpy', 'SCENE.RPY']);
  assert.equal(draft.files[0].state, 'ready');
  assert.match(draft.files[0].content, /label start:/);
  assert.deepEqual(draft.issues.map(i => i.name).sort(), ['binary.rpy', 'script.rpyc']);
  const preview = await localPreview(script);
  assert.equal(preview.kind, 'code');
  assert.match(preview.content, /label start:/);
  await assert.rejects(localPreview(compiled), /Preview is unavailable/);
  clearDraftFiles(owner);
});
test('a PDF is sent to the chat folder through the upload route and named back', async () => {
  let seen;
  const fake = async (url, init) => { seen = { url, init }; return { ok: true, json: async () => ({ files: [{ name: 'report-2.pdf', attached: true }] }) }; };
  const out = await uploadChatFile(new File(['%PDF-1.4'], 'report.pdf', { type: 'application/pdf' }), 's 1', fake);
  assert.equal(out.name, 'report-2.pdf');
  assert.match(seen.url, /\/api\/chat\/upload\?sessionId=s%201&name=report\.pdf&stage=1$/);
  assert.equal(new URL(seen.url, 'http://localhost').searchParams.get('stage'), '1');
  assert.equal(seen.init.method, 'POST'); assert.equal(seen.init.headers['content-type'], 'application/pdf');
});
test('a refused upload says why', async () => {
  await assert.rejects(uploadChatFile(new File(['x'], 'a.pdf'), 's', async () => ({ ok: false, json: async () => ({ error: '"a.pdf" is bigger than 12 MB.' }) })), /bigger than 12 MB/);
});
