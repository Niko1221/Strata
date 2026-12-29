// The sidebar browser of one chat with several users: the chat itself, its helpers, and the next message after Stop. And what the page server gives out.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, ftruncateSync, closeSync, openSync, realpathSync, writeFileSync } from 'node:fs';
import { createServer, request } from 'node:http';
import { join } from 'node:path';
import { serveFolder } from '../server/visual-browser.mjs';
import { browser, listen, project, shut, skip } from './helpers/browser-project.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

test('a page belongs to the one who opened it; the chat itself takes the page of its helper with a look, and typed text is still there', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), searcher = { search: async () => { throw new Error('No source answers.'); } }, call = await browser(t, { ws, closed: tools.closed, searcher }); t.after(() => removeFolder(dir));
  const files = createServer((q, r) => { r.writeHead(200, { 'content-type': 'application/zip', 'content-disposition': 'attachment; filename="a.zip"' }); r.end('PK'); }), file = `http://127.0.0.1:${await listen(files)}/a.zip`; t.after(() => shut(files));
  const helper = (name, args, owner = 'h1') => call(name, args, 'c', { owner }), chat = (name, args) => call(name, args, 'c', { owner: 'chat', main: true });
  writeFileSync(join(ws, 'form.html'), '<title>Form</title><h1>FORM</h1><input oninput="document.title=this.value">');
  const field = /@(e\d+)/.exec(await helper('browser_open', { url: 'form.html' }))[1]; await helper('browser_type', { ref: field, text: 'typed by the helper' });
  for (const [name, args] of [['browser_snapshot'], ['browser_press', { key: 'Tab' }], ['browser_set_viewport', { preset: 'mobile' }], ['browser_inspect_design']]) assert.match(await helper(name, args, 'h2'), /^ERROR This page \(.*\) was opened by another helper of this chat\. Open your own page again first\.$/, name);
  for (const [name, args, owner] of [['browser_open', { url: 'closedplace/index.html' }, 'h2'], ['browser_search', { query: 'x' }, 'h2'], ['browser_update_html', { html: '' }, 'h2'], ['browser_open', { url: file }, 'h2']]) {
    assert.match(await helper(name, args, owner), /^ERROR/, name); assert.match(await helper('browser_snapshot', {}, 'h2'), /^ERROR .* another helper/, 'a step that loaded nothing gives no page: ' + name);
    assert.doesNotMatch(await helper('browser_press', { key: 'Tab' }), /^ERROR/, 'it is still the page of the first one: ' + name);
  }
  assert.match(await chat('browser_press', { key: 'Tab' }), /^ERROR This page \(.*\) was opened by a helper of this chat\. Call browser_snapshot first, then act on it\.$/, 'no press on a page it has not seen');
  assert.match(await chat('browser_snapshot'), /typed by the helper/); assert.doesNotMatch(await chat('browser_press', { key: 'Tab' }), /^ERROR/);
  assert.match(await helper('browser_press', { key: 'Tab' }), /^ERROR .* another helper/, 'now it is the page of the chat');
});

test('steps in the browser wait for each other; Stop ends the search and every step that waits, and the next message goes on at once', { skip, timeout: 120_000 }, async t => {
  const holds = [], searcher = { search: (_q, signal) => new Promise((ok, no) => { holds.push(ok); signal?.addEventListener('abort', () => no(new Error('The search was cancelled.'))); }) };
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed, searcher }); t.after(() => removeFolder(dir));
  const asked = async n => { for (let i = 0; i < 300 && holds.length < n; i++) await new Promise(r => setTimeout(r, 50)); assert.equal(holds.length, n); };
  const first = call('browser_search', { query: 'one' }); await asked(1);
  let done = false; const open = call('browser_open', { url: 'site' }).then(text => { done = true; return text; });
  await new Promise(r => setTimeout(r, 1500)); assert.equal(done, false, 'the page of the search is not taken away under it');
  holds[0]({ sources: [{ title: 'FOUND', url: 'https://example.com/' }] }); assert.match(await first, /FOUND/); assert.match(await open, /SITE/);

  const stop = new AbortController(), turn = { signal: stop.signal }, search = call('browser_search', { query: 'two' }, 'c', turn); await asked(2);
  const write = call('browser_update_html', { html: '<h1>LATE</h1>', filePath: 'late.html' }, 'c', { ...turn, owner: 'h1' });
  t.after(() => holds.forEach(ok => ok({ sources: [] }))); stop.abort(); const next = call('browser_open', { url: 'notes.md' });
  assert.match(await Promise.race([next, new Promise(r => setTimeout(r, 15_000, 'still behind the stopped search'))]), /# NOTES/);
  assert.match(await search, /^ERROR .*cancelled/); assert.equal(await write, 'ERROR Stopped. This step was not done.'); assert.equal(existsSync(join(ws, 'late.html')), false);
});

test('a page opens directly after an address that failed', { skip, timeout: 120_000 }, async t => {
  // While Chrome changes to its error page it does not know the history: one of three opens met that. Here it is always so.
  const Socket = globalThis.WebSocket; let failed = false, refused = 0; t.after(() => { globalThis.WebSocket = Socket; });
  globalThis.WebSocket = class extends Socket {
    send(text) {
      const { id, sessionId, method } = JSON.parse(text); if (method !== 'Page.getNavigationHistory' || !failed) return super.send(text);
      failed = false; refused++; queueMicrotask(() => this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ id, sessionId, error: { code: -32000, message: 'Not attached to an active page' } }) })));
    }
  };
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const gone = createServer(), port = await listen(gone); await shut(gone);
  assert.match(await call('browser_open', { url: `http://127.0.0.1:${port}/` }), /^ERROR The page could not be opened/); failed = true;
  assert.match(await call('browser_open', { url: 'site' }), /SITE/); assert.equal(refused, 1);
});

test('the page server answers only under its own address, and sends a video in the parts the player asks for', async t => {
  const { dir, ws } = project(), root = realpathSync(ws), pages = await serveFolder(root); t.after(async () => { pages.close(); await removeFolder(dir); });
  const video = join(root, 'v.mp4'), address = new URL(pages.url(video)), fd = openSync(video, 'w'); ftruncateSync(fd, 300 * 2 ** 20); closeSync(fd);
  const get = (path, headers) => new Promise((ok, no) => request({ host: '127.0.0.1', port: address.port, path, headers }, r => { let n = 0; r.on('data', d => { n += d.length; if (n > 2 ** 20) r.destroy(); }); r.on('close', () => ok({ code: r.statusCode, n, range: r.headers['content-range'], length: r.headers['content-length'] })); }).on('error', no).end());
  assert.equal((await get('/plain.txt', {})).code, 200);
  for (const host of [`evil.example:${address.port}`, `localhost:${address.port}`, '127.0.0.1']) assert.equal((await get('/plain.txt', { host })).code, 403, 'a foreign name that leads to this computer: ' + host);
  const size = 300 * 2 ** 20, memory = process.memoryUsage().arrayBuffers;
  assert.deepEqual(await get('/v.mp4', { range: 'bytes=5-104' }), { code: 206, n: 100, range: `bytes 5-104/${size}`, length: '100' });
  assert.deepEqual(await get('/v.mp4', { range: 'bytes=-10' }), { code: 206, n: 10, range: `bytes ${size - 10}-${size - 1}/${size}`, length: '10' });
  assert.equal((await get('/v.mp4', { range: `bytes=${size}-` })).code, 416);
  for (const name of ['a.mov', 'a.m4v', 'a.ogv', 'a.wav', 'a.ogg', 'a.m4a', 'a.flac']) { writeFileSync(join(root, name), '0123456789'); assert.equal((await get('/' + name, { range: 'bytes=2-4' })).range, 'bytes 2-4/10', name); }
  const whole = await get('/v.mp4', {}); assert.equal(whole.code, 200); assert.equal(whole.length, String(size)); assert.ok(process.memoryUsage().arrayBuffers - memory < 100 * 2 ** 20, 'not read in one piece');
});
