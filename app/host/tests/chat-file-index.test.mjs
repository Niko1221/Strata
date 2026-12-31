import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const { outputFiles } = await build({
    stdin: {
        contents: "export * from './src/lib/file-index.ts'; export * from './src/lib/table-preview.ts';",
        resolveDir: resolve(import.meta.dirname, '..'),
        loader: 'ts',
    },
    bundle: true, write: false, platform: 'node', format: 'cjs',
});
const module = { exports: {} };
new Function('require', 'module', 'exports', outputFiles[0].text)(createRequire(import.meta.url), module, module.exports);
const { collectFiles, parseCsv, visibleCsv } = module.exports;
const reply = (id, fields) => ({ id, content: '', role: 'assistant', ...fields });

test('filtered, sorted, paged CSV export serializes only the current page with headers, quoting and blank cells', () => {
    const source = 'Name,Value,Other\r\nA,"first, line",x\r\nB,"quote ""here""\nnext"\r\nC,excluded,z\r\n';
    const [headers, ...rows] = parseCsv(source);
    const sorted = rows.filter(row => row[0] !== 'C').reverse();
    const copied = visibleCsv(headers, sorted.slice(0, 1));
    assert.deepEqual(parseCsv(copied), [headers, ['B', 'quote "here"\nnext', '']]);
    assert.deepEqual(parseCsv(visibleCsv(headers, sorted)), [headers, ['B', 'quote "here"\nnext', ''], rows[0]]);
    assert.equal(visibleCsv(headers, []), '');
    assert.deepEqual(parseCsv('A,B\rx,"y\r"\r'), [['A', 'B'], ['x', 'y\r']]);
});

test('file index separates previews, drafts, generated files and sent attachments even with identical names', async () => {
    const title = 'plan.csv';
    const original = 'key,val\njuly,yes';
    const prefix = 'File: plan.csv\n\n';
    const message = {
        id: 'm1', role: 'user', content: prefix + original + '\n\nDo the review.',
        attachments: [{ id: 'a', name: title, kind: 'text', start: prefix.length, end: prefix.length + original.length }],
    };
    const generated = { id: 'generated', kind: 'table', title, content: 'v,2' };
    const files = collectFiles([message, reply('m2', { artifacts: [generated] })],
        [generated, { id: 'local', kind: 'table', title }], [{ id: 'draft', name: title, origin: 'draft' }]);
    assert.deepEqual(files.map(f => f.origin), ['draft', 'created', 'added', 'preview']);
    assert.equal(new Set(files.map(f => f.id)).size, 4);
    assert.deepEqual(await files[2].read('chat'), { id: 'a', kind: 'table', title, content: original });
    assert.equal(files[1].messageId, 'm2');
    assert.equal(files[2].messageId, 'm1');
    assert.equal(files[3].messageId, undefined);
});

test('older snapshots stay accessible without overwriting the fresh revision or duplicating open previews', async () => {
    const version = (id, content) => reply(id, { artifacts: [{ id: 'file:a.md', kind: 'markdown', title: 'a.md', content }] });
    const messages = [version('first', 'draft'), version('second', 'final')];
    const files = collectFiles(messages, [], []);
    assert.equal(files.length, 2);
    const current = await files[0].read('chat'), historical = await files[1].read('chat');
    assert.equal(current.content, 'final');
    assert.equal(historical.content, 'draft');
    assert.notEqual(current.id, historical.id);
    assert.equal(collectFiles(messages, [current, historical], []).length, 2);
});

test('legacy attachment prose is not proof of sending, invalid text offsets cannot copy unrelated content', async () => {
    const message = { id: 'u', role: 'user', content: 'Attached PDF: plan.pdf' };
    assert.deepEqual(collectFiles([message], [], []), []);
    const broken = { ...message, attachments: [{ id: 'bad', kind: 'text', name: 'data.txt', start: -1, end: 100 }] };
    await assert.rejects(collectFiles([broken], [], [])[0].read('chat'), /unavailable/);
});

test('media, photos and file paths are indexed without requesting file data or duplicating tabs', () => {
    const media = { title: 'Motion', src: '/examples/motion.mp4', kind: 'video' };
    const output = reply('m2', { media: [media], deliverables: [{ path: 'report.pdf', abs: '/x/report.pdf', name: 'report.pdf', kind: 'pdf' }, { path: 'old.pdf', abs: '/x/old.pdf', name: 'old.pdf', kind: 'pdf', status: 'deleted' }] });   // a deleted file is no file of the chat
    const files = collectFiles([{ role: 'user', id: 'm1', photos: [{ id: 'image', name: 'photo.png' }] }, output],
        [{ id: 'file:/x/report.pdf', title: 'report.pdf', kind: 'pdf' }], []);
    assert.deepEqual(files.map(f => f.kind), ['video', 'pdf', 'image']);
    assert.equal(files[0].messageId, 'm2');
    assert.equal(files[2].origin, 'added');
});


test('preview ids in grouped responses match the adjacent text block, without duplicating open previews', () => {
    const { messageCodePreviews } = module.exports;
    const content = '```html\n<h1>Launch</h1>\n```';
    const message = reply('m', { content, blocks: [{ kind: 'group', id: 'tool' }, { kind: 'text', text: content }] });
    const previews = messageCodePreviews(message);
    assert.equal(previews.length, 1);
    assert.match(previews[0].id, /^m-b1-/);
    assert.equal(messageCodePreviews(message), previews);
    assert.equal(collectFiles([message], previews, []).length, 1);
    assert.deepEqual(messageCodePreviews({ ...message, streaming: true }), []);
});

test('same-name attachments use per-message labels and retain distinct preview contents', async () => {
    const attachment = (id, start) => ({ id, name:'rates.csv', kind:'text', start, end:start + 3 });
    const first = { id:'one', role:'user', content:'100,200', attachments:[attachment('a',0),attachment('b',4)] };
    const next = { id:'two', role:'user', content:'300', attachments:[attachment('c',0)] };
    const files = collectFiles([first,next],[],[]);
    assert.deepEqual(files.map(f=>f.name),['rates.csv','1 · rates.csv','2 · rates.csv']);
    const previews = await Promise.all(files.map(f=>f.read('chat')));
    assert.deepEqual(previews.map(p=>p.title),files.map(f=>f.name));
    assert.deepEqual(previews.map(p=>p.content),['300','100','200']);
    assert.equal(first.attachments[1].name,'rates.csv');
});
