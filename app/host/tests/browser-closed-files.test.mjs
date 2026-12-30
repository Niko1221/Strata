// The sidebar browser and the files of the project: what is closed for the tools is closed for a page too, under every spelling of its name.
// And fields that take no typed letters (date, time, colour, range): their value is set, or the step says that the field refuses it.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs, { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { blockedDecision } from '../server/agent/closed-places.mjs';
import { serveFolder } from '../server/visual-browser.mjs';
import { browser, linkFile, listen, project, refOf, short, shut, skip } from './helpers/browser-project.mjs';
import { removeFolder, stopHost } from './helpers/stop-host.mjs';

test('a page of the project gets 404 for blocked folders, files with saved keys and hidden names, whatever the spelling', async t => {
  const { dir, ws, tools } = project(), root = realpathSync(ws), pages = await serveFolder(root, tools.closed);
  t.after(async () => { pages.close(); await removeFolder(dir); });
  const base = pages.url(join(root, 'index.html')).replace(/index\.html$/, ''), get = async name => { const r = await fetch(base + name); return `${r.status} ${await r.text()}`; };
  assert.equal(await get('plain.txt'), '200 PLAIN'); assert.equal(await get('data/other.json'), '200 OTHER'); assert.match(await get('site/'), /^200 .*SITE/);
  const names = ['closedplace/secret.txt', 'CLOSEDPLACE/secret.txt', 'closedplace/', 'link/secret.txt', 'site/..%2fclosedplace/secret.txt', 'data/model-providers.json', 'data/state.json.damaged-2026', '.env', '..%2foutside.txt'];
  if (short) names.push('CLOSED~1/secret.txt', 'data/MODEL-~1.JSO', 'ENV~1');
  for (const name of names) { const got = await get(name); assert.match(got, /^404 /, name); assert.doesNotMatch(got, /ZEBRA/, name); }
  if (linkFile(join(dir, 'outside.txt'), join(ws, 'empty/index.html'))) assert.match(await get('empty/'), /^404 /, 'an index.html that is a link out of the project');
  // A drive that does not tell the real name of a file (some RAM disks), and a drive letter that stands for a folder below a dot folder.
  const native = fs.realpathSync.native; t.after(() => { fs.realpathSync.native = native; });
  const plain = await serveFolder(root), ask = async name => (await fetch(plain.url(join(root, name)))).status; t.after(() => plain.close());
  fs.realpathSync.native = () => { throw new Error('EISDIR'); }; assert.equal(await ask('plain.txt'), 200, 'no real names'); assert.equal(await ask('ENV~1'), 404, 'a short name is not trusted there');
  fs.realpathSync.native = x => native(x).replace(native(root), 'C:\\Users\\x\\.work\\ws'); assert.equal(await ask('plain.txt'), 200, 'a dot name above the project'); if (short) assert.equal(await ask('ENV~1'), 404);
  fs.realpathSync.native = native;
  tools.update({ blockedFolders: { remove: tools.view().blockedFolders[0] } });
  assert.equal(await get('closedplace/secret.txt'), '200 ZEBRA', 'the settings of this moment count, while the page is open');
});

test('the gate refuses a page address that leads into a blocked folder by another spelling; web addresses stay free', { skip: process.platform !== 'win32' || !short }, async t => {
  const { dir, ws, tools } = project(); t.after(() => removeFolder(dir));
  const blocked = tools.profileView().blockedFolders, open = url => blockedDecision({ name: 'mcp__strata-visual-browser__browser_open', arguments: { url } }, blocked, ws)?.kind ?? 'free';
  for (const url of ['closed~1/secret.txt', './link/secret.txt', pathToFileURL(ws).href + '/CLOSED~1/secret.txt', pathToFileURL(ws).href + '/closed%70lace/secret.txt', 'data/MODEL-~1.JSO']) assert.equal(open(url), 'deny', url);
  const share = `127.0.0.1/${ws.replaceAll('\\', '/').replace(':', '$')}/CLOSED~1/secret.txt`;
  if (existsSync('//' + share)) assert.equal(open('file://' + share), 'deny', 'the share of this computer');
  for (const url of ['index.html', 'https://example.com/closedplace', 'http://localhost:3000/', 'current_html', pathToFileURL(join(ws, 'index.html')).href]) assert.equal(open(url), 'free', url);
});

test('a page opened by file address, a folder and a text file lead nowhere outside the open part of the project', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  for (const link of ['secret', 'outside']) {
    const page = await call('browser_open', { url: pathToFileURL(join(ws, 'index.html')).href }); assert.match(page, /Start/);
    const next = await call('browser_click', { ref: refOf(page, new RegExp(`link "${link}"`)) });
    assert.match(next, /Not shown\. There is no such file here, or it is closed/, link); assert.doesNotMatch(next, /ZEBRA/, link);
  }
  assert.match(await call('browser_open', { url: 'site' }), /SITE/, 'a folder opens its index.html');
  assert.match(await call('browser_open', { url: 'empty' }), /^ERROR empty is a folder without an index\.html/);
  assert.match(await call('browser_open', { url: 'notes.md' }), /# NOTES/, 'a text file is shown, not downloaded');
  assert.match(await call('browser_open', { url: join(ws, 'plain.txt') }), /PLAIN/, 'a full path of a text file');
  for (const url of ['closedplace/secret.txt', 'closedplace', 'closedplace/bare', 'link/page.html', 'data/model-providers.json', 'closedplace/page.html#/x', 'data/model-providers.json?x']) assert.match(await call('browser_open', { url }), /^ERROR .* is closed to you/, url);
  assert.match(await call('browser_update_html', { html: '<h1>x</h1>', filePath: 'link/page.html' }), /NOT saved to link\/page\.html: this place is closed/);
  assert.equal(readFileSync(join(ws, 'closedplace/page.html'), 'utf8'), 'ZEBRA');
});

test('date, time, colour, range and number fields take their value, or the step says no and the old value stays', { skip, timeout: 120_000 }, async t => {
  const { dir, ws, tools } = project(), call = await browser(t, { ws, closed: tools.closed }); t.after(() => removeFolder(dir));
  const good = { date: '2026-01-31', time: '08:30', 'datetime-local': '2026-01-31T08:30', month: '2026-02', week: '2026-W05', color: '#00ff00', range: '30', number: '12' };
  const bad = { date: '31.12.2026', time: 'half past eight', month: 'May', color: 'no colour', range: '500', number: 'many' };
  const html = `<!doctype html><title>Form</title><form onsubmit="log.textContent+=' SENT';return false">${Object.keys(good).map(k => `<p><label>${k} <input type=${k === 'date' ? 'DATE' : k} name=${k}></label>`).join('')}<p><input type=date aria-label=late min=2026-06-01><input type=date aria-label=locked value=2026-05-05 readonly><button>Send</button></form><pre id=log></pre><script>document.addEventListener('change',e=>log.textContent+=' '+e.target.name+'='+e.target.value);document.addEventListener('input',e=>log.textContent+=' in:'+e.target.name)</script>`;
  const page = await call('browser_open', { html, title: 'Form' }), at = name => refOf(page, new RegExp(`"${name}"`));
  for (const [name, text] of Object.entries(good)) assert.doesNotMatch(await call('browser_type', { ref: at(name), text }), /^ERROR|does not accept/, name);
  let look = await call('browser_snapshot');
  for (const [name, text] of Object.entries(good)) { assert.ok(look.includes(`"${name}" value="${text}"`), `${name}: ${look}`); assert.ok(look.includes(`in:${name} ${name}=${text}`), `the page is told: ${name}`); }
  for (const [name, text] of Object.entries(bad)) assert.match(await call('browser_type', { ref: at(name), text }), new RegExp(`^ERROR The ${name} field @e\\d+ does not take "${text.replace('.', '\\.')}"\\. Its value is still "${good[name]}"\\. Write it like this: `), name);
  look = await call('browser_snapshot');
  for (const [name, text] of Object.entries(good)) assert.ok(look.includes(`"${name}" value="${text}"`), `${name} stays: ${look}`);
  assert.match(await call('browser_type', { ref: at('late'), text: '2026-01-01' }), /^The field took the value, but the page does not accept it: ./);
  assert.match(await call('browser_type', { ref: at('locked'), text: '2026-01-01' }), /^ERROR The date field @e\d+ is locked on this page\. Its value is still "2026-05-05"/);
  await call('browser_type', { ref: at('late'), text: '2026-07-01' });
  assert.match(await call('browser_type', { ref: at('time'), text: '09:15', submit: true }) + await call('browser_snapshot'), /time=09:15 SENT/, 'Enter still sends the form');
});

test('the real host and a page in its browser: the page reads no saved keys and no blocked folder, and gets no rights of the app', { skip, timeout: 150_000 }, async t => {
  const home = mkdtempSync(join(tmpdir(), 'strata-vb-host-')), KEY = 'sk-page-test-0123456789', VB = [['browser_open', { url: 'index.html' }], ['browser_snapshot', {}]], results = [];
  mkdirSync(join(home, 'dist')); writeFileSync(join(home, 'dist/index.html'), '<!doctype html><html><head></head><body></body></html>');
  mkdirSync(join(home, 'private')); writeFileSync(join(home, 'private/notes.txt'), KEY); writeFileSync(join(home, 'plain.txt'), 'plain words');
  const model = createServer(async (q, r) => {
    let raw = ''; for await (const c of q) raw += c;
    if (q.method === 'GET') { r.writeHead(200, { 'content-type': 'application/json' }); return r.end('{"object":"list","data":[{"id":"m1","object":"model"}]}'); }
    const done = JSON.parse(raw).messages.filter(m => m.role === 'tool'), next = VB[done.length]; if (!next && done.length) results.push(...done.map(m => m.content));
    r.writeHead(200, { 'content-type': 'text/event-stream' });
    const delta = next ? { tool_calls: [{ index: 0, id: 'c' + done.length, type: 'function', function: { name: next[0], arguments: JSON.stringify(next[1]) } }] } : { content: 'Done.' };
    r.end(`data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: next ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`);
  }), modelPort = await listen(model);
  const ports = createServer(), port = await listen(ports); await shut(ports);
  // No Harness here: the direct chat uses the same browser manager, and no gate stands before it.
  const env = { ...process.env, STRATA_HOME: home, STRATA_WORKSPACE: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_SHARE_PORT: '0', STRATA_TUNNEL_PORT: '0', STRATA_DIST: join(home, 'dist'), STRATA_REAL_ENGINE: '0', STRATA_HARNESS_DIR: join(home, 'no-harness'), HOME: home, USERPROFILE: home };
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdio: 'ignore', windowsHide: true, env }), base = `http://127.0.0.1:${port}`;
  t.after(async () => { try { await fetch(`${base}/api/visual-browser/close`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: '{}' }); } catch { /* the host is gone */ } await stopHost(host); await shut(model); await removeFolder(home); });
  let up = false; for (let i = 0; i < 300 && !up; i++) { try { up = (await fetch(`${base}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 200)); } } assert.ok(up, 'the host started');
  const send = async (path, body, method = 'POST') => (await fetch(base + path, { method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })).text();
  const saved = JSON.parse(await send('/api/model-providers', { kind: 'custom', name: 'S', baseUrl: `http://127.0.0.1:${modelPort}/v1`, protocol: 'openai-chat', apiKey: KEY, models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }));
  await send('/api/agent/tools', { blockedFolders: { add: join(home, 'private') } }, 'PUT');
  const find = dir => readdirSync(dir, { withFileTypes: true }).flatMap(e => e.isDirectory() ? (e.name.startsWith('strata-vbrowser') ? [] : find(join(dir, e.name))) : e.name === 'model-providers.json' ? [join(dir, e.name)] : []);
  const keys = relative(home, find(home)[0]).replaceAll('\\', '/'); assert.match(readFileSync(join(home, keys), 'utf8'), new RegExp(KEY), 'the key is in this file');
  // A page of the project, and one that the assistant hands over as text, try to use the app: its secret, its chats, a change.
  const rights = `const app=async()=>{const a=[];try{localStorage.a='1';a.push('storage works')}catch(e){a.push('storage '+e.name)}let k;try{k=/strata-token" content="(\\w+)/.exec(await(await fetch('${base}/')).text())?.[1];a.push('app read')}catch{a.push('app closed')}
    for(const [u,o] of [['chat/active'],['chat/mode',{method:'POST',headers:{'content-type':'application/json','x-strata-token':k},body:'{"sessionId":"p1","requestId":"r1","mode":"bypass"}'}]])try{a.push(u+' '+(await fetch('${base}/api/'+u,o)).status)}catch{a.push(u+' closed')}return a.join(', ')};`;
  VB.push(['browser_open', { html: `<!doctype html><title>T</title><h1>Text</h1><p id=o></p><script>${rights}app().then(x=>o.textContent=x)</script>` }], ['browser_snapshot', {}]);
  writeFileSync(join(home, 'index.html'), `<!doctype html><title>P</title><h1>Page</h1><p id=o></p><script>${rights}(async()=>{for(const u of ['plain.txt','private/notes.txt','${keys}']){const r=await fetch('/'+u),x=await r.text();o.textContent+=u+' '+r.status+(x.includes('${KEY}')?' KEY READ':'')+'; '}o.textContent+=await app()})()</script>`);
  const chat = await send('/api/chat/stream', { sessionId: 'p1', requestId: 'r1', message: 'Open the page in the browser', remoteModel: { connectionId: saved.connections[0].id, modelId: 'm1' }, workspaceId: null, history: [], mode: 'bypass' });
  const pages = [results[1] ?? chat, results[3] ?? chat];
  assert.match(pages[0], /storage works, app closed, chat\/active closed, chat\/mode closed/, 'a file of the project'); assert.match(pages[1], /app closed, chat\/active closed, chat\/mode closed/, 'a page handed over as text');
  assert.match(pages[0], new RegExp(`plain\\.txt 200; private/notes\\.txt 404; ${keys.replaceAll('.', '\\.')} 404;`));
});
