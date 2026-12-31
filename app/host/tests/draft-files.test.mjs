import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { join } from 'node:path';

const { outputFiles } = await build({
    entryPoints: [join(import.meta.dirname, '../src/lib/draft-files.ts')],
    bundle: true, write: false, format: 'esm',
});
const {
    acknowledgeDraftFiles, addDraftFiles, clearDraftFiles, dismissFileIssue, draftFiles,
    numberedNames, draftPreview, localPreview, removeDraftFile, prepareDraftPdfs, checkExpiredDraft,
} = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].contents).toString('base64'));

const pictures = { ok: false };
const file = (name, body = name, type = 'text/plain') => new File([body], name, { type });
const names = id => draftFiles(id).files.map(f => f.name);
const uploaded = name => Response.json({ files: [{ staged: true, name }] });

test('a late PDF and CSV belong only to the initial chat and preserve any new selections', async t => {
    const upload = Promise.withResolvers();
    const calls = [];
    t.mock.method(globalThis, 'fetch', url => { calls.push(url); return upload.promise; });
    await addDraftFiles('one', [file('budget.pdf'), file('sales.csv')], pictures);
    assert.deepEqual(draftFiles('one').files.map(f => f.state), ['ready', 'ready']);
    assert.equal(calls.length, 0, 'drafting and previewing keep the file local');
    const batch = prepareDraftPdfs('one', draftFiles('one').files, () => true);
    assert.equal(draftFiles('one').files[0].state, 'uploading');
    assert.ok(calls[0].includes('sessionId=one'));
    await addDraftFiles('two', [file('notes.md')], pictures);
    upload.resolve(uploaded('budget-2.pdf'));
    assert.equal(await batch, true);
    assert.deepEqual(names('one'), ['budget-2.pdf', 'sales.csv']);
    assert.deepEqual(names('two'), ['notes.md']);
    assert.equal(draftFiles('one').files[1].content, 'File: sales.csv\n\nsales.csv');
    const sent = draftFiles('one').files.map(f => f.id);
    await addDraftFiles('one', [file('sales.csv', 'new data')], pictures);
    acknowledgeDraftFiles('one', sent);
    assert.deepEqual(names('one'), ['sales.csv']);
    assert.equal(draftPreview(draftFiles('one').files[0]).content, 'new data');
});

test('removing an in-flight chip and deleting the chat suppress both pending work and late errors', async t => {
    const upload = Promise.withResolvers();
    const calls = [];
    t.mock.method(globalThis, 'fetch', (url, init) => { calls.push(init); return upload.promise; });
    await addDraftFiles('deleted', [file('budget.pdf'), file('numbers.csv')], pictures);
    const batch = prepareDraftPdfs('deleted', draftFiles('deleted').files, () => true);
    removeDraftFile('deleted', draftFiles('deleted').files[1].id);
    clearDraftFiles('deleted');
    assert(calls[0].signal.aborted);
    upload.reject(new Error('Network failed'));
    await batch;
    assert.deepEqual(draftFiles('deleted'), { files: [], issues: [] });
});

test('the text budget spans picker invocations and skipped entries are never attached', async () => {
    await addDraftFiles('limits', [file('one.txt', 'x'.repeat(250 * 1024))], pictures);
    await addDraftFiles('limits', [
        file('two.txt', 'y'.repeat(10 * 1024)), file('clipped.csv', '\0 binary'), file('empty.md', ''), file('three.md'),
    ], pictures);
    assert.deepEqual(names('limits'), ['one.txt', 'three.md']);
    assert.deepEqual(draftFiles('limits').issues.map(i => i.name).sort(), ['clipped.csv', 'empty.md', 'two.txt']);
    dismissFileIssue('limits');
    assert.equal(draftFiles('limits').issues.length, 0);
});

test('failed uploads cannot become phantom PDF chips or prevent later valid files', async t => {
    t.mock.method(globalThis, 'fetch', async () => Response.json({ files: [] }));
    await addDraftFiles('failed', [file('damaged.pdf'), file('notes.md')], pictures);
    await assert.rejects(prepareDraftPdfs('failed', draftFiles('failed').files, () => true), /draft is still here/);
    assert.deepEqual(names('failed'), ['damaged.pdf', 'notes.md']);
    assert.equal(draftFiles('failed').files[0].state, 'ready');
    assert.equal(draftFiles('failed').files[0].uploaded, undefined);
});

test('incompatible images and videos are preview only, unknown binaries cannot become text previews', async () => {
    const image = file('poster.jpg', 'jpeg', 'image/jpeg');
    const video = file('clip.mp4', 'mp4', 'video/mp4');
    await addDraftFiles('media', [image, video], pictures);
    assert.deepEqual(names('media'), []);
    assert.deepEqual(draftFiles('media').issues.map(i => i.preview), [image, video]);
    const preview = await localPreview(video);
    assert.equal(preview.kind, 'video');
    URL.revokeObjectURL(preview.url);
    await assert.rejects(() => localPreview(file('binary.zip', 'binary', 'application/zip')), /unavailable/);
    await assert.rejects(() => localPreview(file('binary.txt', 'some\0bytes')), /Binary/);
});

test('a concurrent text selection cannot exceed the combined budget', async () => {
    await Promise.all(['A', 'B'].map(name =>
        addDraftFiles('parallel', [file(name + '.txt', 'x'.repeat(192 * 1024))], pictures)
    ));
    const { files, issues } = draftFiles('parallel');
    assert.equal(files.length, 1);
    assert.equal(issues.length, 1);
    assert.match(issues[0].reason, /256 KB/);
});

test('removing, previewing and reattaching a PDF leaves the workspace untouched until Send', async t => {
    const calls = t.mock.method(globalThis, 'fetch', async () => uploaded('brief.pdf'));
    await addDraftFiles('preview', [file('brief.pdf')], pictures);
    const item = draftFiles('preview').files[0];
    const preview = draftPreview(item);
    assert.equal(preview.kind, 'pdf');
    URL.revokeObjectURL(preview.url);
    removeDraftFile('preview', item.id);
    await addDraftFiles('preview', [file('brief.pdf')], pictures);
    assert.equal(calls.mock.callCount(), 0);
    const sent = await prepareDraftPdfs('preview', draftFiles('preview').files, () => true);
    assert.equal(sent, true);
    assert.equal(calls.mock.callCount(), 1);
    assert.deepEqual(names('preview'), ['brief.pdf']);
});

test('editing the selection while sending never submits the new selection or uploads acknowledged files twice', async t => {
    const uploadedFirst = Promise.withResolvers();
    const calls = t.mock.method(globalThis, 'fetch', () => uploadedFirst.promise);
    await addDraftFiles('modified', [file('a.pdf'), file('b.pdf')], pictures);
    const sent = prepareDraftPdfs('modified', draftFiles('modified').files, () => true);
    removeDraftFile('modified', draftFiles('modified').files[1].id);
    uploadedFirst.resolve(uploaded('a-2.pdf'));
    assert.equal(await sent, false);
    assert.equal(await prepareDraftPdfs('modified', draftFiles('modified').files, () => true), true);
    assert.equal(calls.mock.callCount(), 1);
    assert.deepEqual(names('modified'), ['a-2.pdf']);
});

test('numbering disambiguates duplicates without changing names or IDs', () => {
    const rows = ['a', 'b', 'c', 'd'].map(id => ({ id, name: id === 'c' ? 'Other.csv' : 'Rates.csv' }));
    const first = numberedNames(rows);
    assert.deepEqual(rows.map(f => first.get(f.id)), ['1 · Rates.csv', '2 · Rates.csv', undefined, '3 · Rates.csv']);
    assert.equal(numberedNames(rows.slice(1)).get('b'), '1 · Rates.csv');
    assert.equal(numberedNames(rows.slice(2)).size, 0);
    assert.equal(rows[1].name, 'Rates.csv');
});

test('file reminders persist through exclusions and partial replacement without storing contents', async t => {
    const original = globalThis.sessionStorage;
    const key = 'strata.unsent-files.recovered';
    const data = new Map([[key,'2']]);
    globalThis.sessionStorage = {getItem:k=>data.get(k),setItem:(k,v)=>data.set(k,v),removeItem:k=>data.delete(k)};
    t.after(()=>{ globalThis.sessionStorage = original; });
    checkExpiredDraft('recovered');
    assert.equal(draftFiles('recovered').missing,2);
    assert.equal(data.get(key),'2');
    await addDraftFiles('recovered',[file('broken.csv','x\0y')],pictures);
    dismissFileIssue('recovered');
    assert.equal(draftFiles('recovered').missing,2);
    await addDraftFiles('recovered',[file('first.md')],pictures);
    const first = draftFiles('recovered').files[0].id;
    assert.equal(draftFiles('recovered').missing,1);
    assert.equal(data.get(key),'2');
    removeDraftFile('recovered',first);
    assert.equal(draftFiles('recovered').missing,1);
    assert.equal(data.get(key),'1');
    await addDraftFiles('recovered',[file('last.md')],pictures);
    assert.equal(draftFiles('recovered').missing,0);
    assert.equal(data.get(key),'1');
    acknowledgeDraftFiles('recovered',draftFiles('recovered').files.map(f=>f.id));
    assert.equal(data.has(key),false);
});
