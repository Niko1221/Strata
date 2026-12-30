// One real host with the real Harness and a scripted online model: pictures that the model server refuses, two helpers in the browser, Stop while a browser step waits, a page file that cannot be read.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { listen, shut, skip as noBrowser } from './helpers/browser-project.mjs';
import { removeFolder, stopHost } from './helpers/stop-host.mjs';

const skip = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok ? false : 'STRATA_HARNESS_DIR is not set to a built Harness';
const text = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join(' ');
// The file is there, and reading it fails, as with a program that holds it. The rest of the host is untouched.
const HELD = 'data:text/javascript,' + encodeURIComponent(`import fs from 'node:fs'; import { syncBuiltinESMExports } from 'node:module'; const read = fs.createReadStream;
fs.createReadStream = (path, options) => read(String(path).endsWith('held.js') ? path + '.gone' : path, options); syncBuiltinESMExports();`);

test('one host', { skip, timeout: 120_000 }, async main => {
  const home = mkdtempSync(join(tmpdir(), 'strata-around-')), dist = join(home, 'dist'), asked = [], read = {}, pages = [];
  mkdirSync(dist); writeFileSync(join(dist, 'index.html'), '<!doctype html><title>x</title>'); writeFileSync(join(dist, 'held.js'), '1'); writeFileSync(join(dist, 'free.js'), '2');
  let refuses = () => null;   // the pictures of a request, and all of it -> [status, words], or null
  const both = Promise.withResolvers(), slow = Promise.withResolvers(), opened = new Set();
  const until = async ready => { for (let i = 0; i < 300 && !ready(); i++) await new Promise(r => setTimeout(r, 100)); return ready(); };
  const model = createServer(async (q, r) => {
    let raw = ''; for await (const c of q) raw += c;
    const json = (code, body) => { r.writeHead(code, { 'content-type': 'application/json' }); r.end(JSON.stringify(body)); };
    if (/^\/(?:page|slow|late)/.test(q.url)) pages.push(q.url);
    if (q.url === '/slow') return void slow.promise.then(() => r.end('<h1>SLOW</h1>'));
    if (/^\/(?:page|late)/.test(q.url)) { r.writeHead(200, { 'content-type': 'text/html' }); return r.end(`<!doctype html><title>${q.url}</title><h1>This is ${q.url}</h1>`); }
    if (q.method === 'GET') return json(200, { object: 'list', data: [{ id: 'm1', object: 'model' }] });
    const { messages } = JSON.parse(raw), users = messages.filter(m => m.role === 'user').map(text).join('\n'), results = messages.filter(m => m.role === 'tool').map(text), pictures = raw.match(/data:image\/\w+;base64,[\w+/=]+/g) ?? [], no = refuses(pictures, raw);
    asked.push({ users, pictures });
    if (no) return json(no[0], { error: { message: no[1] } });
    const job = /JOB (page-one|page-two|slow|late)/.exec(users)?.[1]; let calls = null;
    if (/WAIT HERE/.test(users)) calls = results.length ? null : ['slow', 'late'].map(p => ['subagent', { description: p, prompt: 'JOB ' + p }]);
    else if (/^LOOK/.test(text(messages.at(-1)))) calls = [['mcp__strata-visual-browser__browser_snapshot', {}]];
    else if (/LOOK AT IT/.test(users)) read.chat = results.at(-1);
    else if (/BOTH PAGES/.test(users)) calls = results.length ? null : ['page-one', 'page-two'].map(p => ['subagent', { description: p, prompt: 'JOB ' + p }]);
    else if (job && !results.length && (job !== 'late' || await until(() => pages.includes('/slow')))) calls = [['mcp__strata-visual-browser__browser_open', { url: `http://127.0.0.1:${model.address().port}/${job}` }]];
    else if (job && results.length === 1) { opened.add(job); if (opened.size === 2) both.resolve(); await both.promise; calls = [['mcp__strata-visual-browser__browser_snapshot', {}]]; }
    else if (job) read[job] = results[1];
    r.writeHead(200, { 'content-type': 'text/event-stream' });
    const delta = calls ? { tool_calls: calls.map(([name, args], index) => ({ index, id: `c${asked.length}_${index}`, type: 'function', function: { name, arguments: JSON.stringify(args) } })) } : { content: 'Fine, words only.' };
    r.end(`data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: calls ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`);
  }), modelPort = await listen(model), ports = createServer(), port = await listen(ports); await shut(ports);
  const env = { ...process.env, STRATA_HOME: home, STRATA_WORKSPACE: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_SHARE_PORT: '0', STRATA_TUNNEL_PORT: '0', STRATA_DIST: dist, STRATA_REAL_ENGINE: '0', HOME: home, USERPROFILE: home };
  const host = spawn(process.execPath, ['--import', HELD, 'server/index.mjs'], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdio: 'ignore', windowsHide: true, env }), base = `http://127.0.0.1:${port}`;
  main.after(async () => { both.resolve(); slow.resolve(); await stopHost(host); await shut(model); await removeFolder(home); });
  let up = false; for (let i = 0; i < 300 && !up; i++) { try { up = (await fetch(`${base}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 100)); } } assert.ok(up, 'the host started');
  const post = async (path, body) => (await fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })).text();
  const saved = JSON.parse(await post('/api/model-providers', { kind: 'custom', name: 'S', baseUrl: `http://127.0.0.1:${modelPort}/v1`, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm1', name: 'M', contextMax: 64000, vision: true }] })), save = more => post('/api/model-providers', { ...saved.connections[0], ...more });
  let n = 0; const say = async (sessionId, message, more = {}) => (await post('/api/chat/stream', { sessionId, requestId: 'r' + ++n, message, remoteModel: { connectionId: saved.connections[0].id, modelId: 'm1' }, workspaceId: null, history: [], mode: 'bypass', ...more })).split('\n').filter(Boolean).map(l => JSON.parse(l));
  const words = frames => frames.filter(f => f.type === 'delta').map(f => f.text).join('');

  const [A, B, C] = ['M4wcDwHwAEJAHIBqHEeA', 'NgOMHwHwADXAHInah2yg', 'NgYDjxHwAClAHINXEx7A'].map(x => 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nG' + x + 'AAAABJRU5ErkJggg==');
  const send = url => ({ images: [{ name: 'a.png', url }] }), note = frames => frames.filter(f => f.noteReason === 'pictures-refused').length, failed = frames => frames.find(f => f.type === 'error')?.message;
  /** One message: what each of its requests held, how often the person was told, and the answer. */
  const turn = async (...args) => { const from = asked.length, frames = await say(...args); return { sent: asked.slice(from).map(q => q.pictures.length), told: note(frames), answered: /words only/.test(words(frames)), failed: failed(frames), frames }; };
  const rest = ({ sent, told, answered }) => ({ sent, told, answered }), picturesOn = async () => JSON.parse(await (await fetch(base + '/api/model-providers')).text()).connections[0].models[0].reads;
  await main.test('a model server that refuses every picture: the same turn answers without it and says so, in whatever words it refuses', async () => {
    for (const [i, no] of [[400, 'image_url is not supported by this model'], [400, 'messages[1].content must be a string'], [404, 'No endpoints found that support this input'], [413, 'Request Entity Too Large'], [500, 'image input is not supported - hint: mmproj']].entries()) {
      refuses = pictures => (pictures.length ? no : null);
      const first = await turn('no' + i, 'What is on it?', send(A));
      assert.deepEqual(rest(first), { sent: [1, 0], told: 1, answered: true }, no[1] + ' ' + first.failed);
      assert.deepEqual(rest(await turn('no' + i, 'Say hello then.')), { sent: [0], told: 0, answered: true }, no[1]);
    }
    assert.deepEqual(rest(await turn('no0', 'And this one?', send(B))), { sent: [1, 0], told: 1, answered: true }, 'a new picture is tried');
    assert.equal(await picturesOn(), true, 'nothing is said about the model');
  });
  await main.test('a server that takes two pictures in a request, or cannot read one of them: the chat goes on, with the newest, and no other chat loses its own', async () => {
    refuses = pictures => (pictures.length > 2 ? [400, 'At most 2 image(s) may be provided in one prompt.'] : pictures.includes(B) ? [400, 'Could not process image'] : null);
    for (const sent of [[1], [2], [3, 1]]) assert.deepEqual(rest(await turn('many', 'Picture', send(A))), { sent, told: sent.length - 1, answered: true });
    assert.deepEqual(rest(await turn('many', 'Say hello then.')), { sent: [1], told: 0, answered: true });
    assert.deepEqual(rest(await turn('good', 'What is on it?', send(A))), { sent: [1], told: 0, answered: true });
    assert.deepEqual(rest(await turn('bad', 'What is on it?', send(B))), { sent: [1, 0], told: 1, answered: true });
    assert.deepEqual(rest(await turn('bad', 'And this one?', send(C))), { sent: [1], told: 0, answered: true }, 'only the broken one is left out');
    assert.deepEqual(rest(await turn('good', 'And this one?', send(C))), { sent: [2], told: 0, answered: true });
  });
  await main.test('the same in a chat without the agent; a request refused for another reason takes no picture away', async () => {
    const history = [A, B].map(url => ({ role: 'user', content: [{ type: 'text', text: 'What is on it?' }, { type: 'image_url', image_url: { url } }] })), plain = more => turn('plain', 'Hello?', { mode: 'chat', ...more });
    assert.deepEqual(rest(await plain({ history })), { sent: [2, 1, 0], told: 1, answered: true }, 'an older picture is the broken one');
    assert.deepEqual(rest(await plain({ history })), { sent: [0], told: 0, answered: true });
    await save(); assert.deepEqual(rest(await plain({ history: history.slice(0, 1) })), { sent: [1], told: 0, answered: true }, 'the connection was saved again: they are tried again');
    refuses = (_pictures, raw) => (raw.includes('"content":[') ? [400, 'messages[1].content must be a string'] : null); assert.deepEqual(rest(await plain(send(C))), { sent: [1, 0], told: 1, answered: true });
    refuses = pictures => (pictures.length ? [413, 'Request Entity Too Large'] : null); assert.deepEqual(rest(await plain(send(C))), { sent: [1, 0], told: 1, answered: true }, 'sent once more by the person: tried once more');
    for (const mode of ['bypass', 'chat']) {
      refuses = () => [400, 'The field seed is unknown']; const no = await turn('other-' + mode, 'Look', { mode, ...send(A) });
      assert.ok(no.failed); assert.deepEqual(rest(no), { sent: [1, 0], told: 0, answered: false });
    }
    refuses = () => null; assert.deepEqual(rest(await turn('other-bypass', 'Look again')), { sent: [1], told: 0, answered: true }, 'it is still there');
  });
  await main.test('two helpers with a page each: none is shown the page of the other as its own', { skip: noBrowser }, async () => {
    await say('par', 'BOTH PAGES please'); for (let i = 0; i < 100 && Object.keys(read).length < 2; i++) await new Promise(r => setTimeout(r, 100));
    const own = p => (read[p] ?? '').includes(`This is /${p}`), refused = p => /was opened by another helper of this chat\. Open your own page again first/.test(read[p] ?? '');
    for (const p of ['page-one', 'page-two']) assert.ok(own(p) || refused(p), `${p}: ${JSON.stringify(read)}`);
    assert.ok(own('page-one') || own('page-two'), 'one of them reads its page');
    await say('par', 'LOOK AT IT'); assert.match(read.chat ?? '', /This is \/page-/, 'the chat itself looks at the page of its helper');
  });
  await main.test('Stop ends a browser step of a helper that waits behind another one', { skip: noBrowser }, async () => {
    const turn = say('halt', 'WAIT HERE please'); assert.ok(await until(() => pages.includes('/slow') && asked.some(q => /JOB late/.test(q.users))));
    await new Promise(r => setTimeout(r, 1500)); await post('/api/chat/stop', { sessionId: 'halt' }); await turn;
    slow.resolve(); await new Promise(r => setTimeout(r, 2500)); assert.ok(!pages.includes('/late'), 'the page was opened after Stop');
  });
  await main.test('a file that is attached to a new goal goes with it', async () => {
    writeFileSync(join(home, 'prices.csv'), 'a;1'); const { files } = JSON.parse(await post('/api/chat/attachments', { sessionId: 'goal', path: 'prices.csv' })); assert.equal(files?.length, 1, JSON.stringify(files));
    const from = asked.length, run = say('goal', '/goal ADD THEM UP'), sent = () => asked.slice(from).find(q => /ADD THEM UP/.test(q.users));
    assert.ok(await until(sent), 'the goal reached the model'); await post('/api/chat/stop', { sessionId: 'goal' }); await run;
    assert.match(sent().users, /prices\.csv/);
  });
  await main.test('a page file that cannot be read ends its own answer only', async () => {
    await assert.rejects(fetch(base + '/held.js').then(r => r.text()));
    await new Promise(r => setTimeout(r, 200));
    assert.equal(host.exitCode, null, 'the host lives'); assert.equal(await (await fetch(base + '/free.js')).text(), '2');
  });
});
