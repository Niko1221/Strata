import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';

async function loadTs(path) {
  const { code } = await transform(await readFile(new URL(path, import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}
const { MEMORY_DOCUMENT_BYTES, memoryDocumentName, documentBytes, readMemoryDocument } = await loadTs('../src/lib/memory-documents.ts');
const { nativeDropPosition, readDroppedRefs, fetchDropped } = await loadTs('../src/lib/native-drop.ts');

test('document imports accept only the two canonical names without changing case-sensitive file paths', () => {
  assert.equal(memoryDocumentName('sOuL.Md'), 'SOUL.md');
  assert.equal(memoryDocumentName('memory.MD'), 'MEMORY.md');
  for (const name of ['OTHER.md', '../SOUL.md', 'SOUL.md.txt', ' SOUL.md', 'MEMORY.md/']) assert.equal(memoryDocumentName(name), null);
});

test('UTF-8 imports preserve Markdown and enforce the actual byte limit', async () => {
  const text = '# 記憶\n😀\n';
  assert.equal(await readMemoryDocument(new File([text], 'MEMORY.md')), text);
  assert.equal(documentBytes('記😀'), 7);
  assert.equal((await readMemoryDocument(new File(['a'.repeat(MEMORY_DOCUMENT_BYTES)], 'SOUL.md'))).length, MEMORY_DOCUMENT_BYTES);
  await assert.rejects(readMemoryDocument(new File(['あ'.repeat(22_000)], 'MEMORY.md')), /64 KiB/);
  await assert.rejects(readMemoryDocument(new File([new Uint8Array([0xc3, 0x28])], 'SOUL.md')), /UTF-8/);
  await assert.rejects(readMemoryDocument(new File(['text\0binary'], 'SOUL.md')), /UTF-8/);
  assert.equal(await readMemoryDocument(new File([], 'SOUL.md')), '');
});

test('native drops preserve old shells and read validated CSS coordinates with multiple files', async () => {
  const refs = ['SOUL.md', 'memory.MD'].map((name, index) => ({ id: `123e4567-e89b-12d3-a456-42661417400${index}`, name, type: 'text/markdown' }));
  const detail = { files: refs, position: { x: 120.5, y: 50 } };
  assert.deepEqual(readDroppedRefs(detail), refs);
  assert.deepEqual(readDroppedRefs(refs), refs);
  const compatible = Object.assign([...refs], { position: { x: 120.5, y: 50 } });
  assert.equal(Array.isArray(compatible), true, 'older Hosts still receive their original array payload');
  assert.deepEqual(readDroppedRefs(compatible), refs);
  assert.deepEqual(nativeDropPosition(compatible), { x: 120.5, y: 50 });
  assert.deepEqual(nativeDropPosition(detail), { x: 120.5, y: 50 });
  for (const value of [null, [], { position: { x: Infinity, y: 0 } }, { position: { x: 0, y: '3' } }]) assert.equal(nativeDropPosition(value), null);
  assert.deepEqual((await fetchDropped(readDroppedRefs(detail), async () => ({ ok: true, blob: async () => new Blob(['# staged']) }))).map(file => file.name), ['SOUL.md', 'memory.MD']);
});
