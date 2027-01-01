// One real host with the real Harness and a played model: which skills a chat gets, and that nothing is lost or deleted behind the person's back.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { listen, shut } from './helpers/browser-project.mjs';
import { removeFolder, stopHost } from './helpers/stop-host.mjs';

const skip = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok ? false : 'STRATA_HARNESS_DIR is not set to a built Harness';
const text = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('\n');
const put = (file, words) => { mkdirSync(dirname(file), { recursive: true }); writeFileSync(file, words); };
const skill = (name, body) => `---\nname: ${name}\ndescription: "About ${name}"\n---\n\n${body}\n`;
// The file is there, and reading it fails, as with a program that holds it, for as long as the file "held" stands beside it.
const HELD = 'data:text/javascript,' + encodeURIComponent(`import fs from 'node:fs'; import { syncBuiltinESMExports } from 'node:module'; const read = fs.readFileSync;
fs.readFileSync = (path, ...more) => { if (/kept-by-a-scanner.SKILL\\.md$/.test(String(path)) && fs.existsSync(String(path).replace('SKILL.md', 'held'))) throw Object.assign(new Error('EBUSY: resource busy or locked'), { code: 'EBUSY' }); return read(path, ...more); }; syncBuiltinESMExports();`);

test('one host', { skip, timeout: 120_000 }, async main => {
  const home = mkdtempSync(join(tmpdir(), 'strata-skills-of-')), work = join(home, 'work'), other = join(home, 'other'), own = join(home, 'data', 'skills'), live = join(home, 'data', 'agent', 'skills-live');
  put(join(home, 'dist', 'index.html'), '<!doctype html><title>x</title>'); for (const d of [work, other]) mkdirSync(d);
  for (const name of ['aaa', 'bbb', 'kept-by-a-scanner', 'lll', 'mmm', 'zzz']) put(join(own, name, 'SKILL.md'), skill(name, `TEXT ${name}`));
  const held = join(own, 'kept-by-a-scanner', 'held'); put(held, '');
  put(join(home, '.agents', 'skills', 'release-notes', 'SKILL.md'), skill('release-notes', 'MY-OWN-RELEASE-NOTES'));   // the app has one of this name, switched off
  /** The model: `play(results, users, raw)` gives the next call, or nothing for a last word. */
  let play = () => null, ids = 0;
  const model = createServer(async (q, r) => {
    let raw = ''; for await (const c of q) raw += c;
    if (q.method === 'GET') { r.writeHead(200, { 'content-type': 'application/json' }); return r.end(JSON.stringify({ object: 'list', data: [{ id: 'm1', object: 'model' }] })); }
    const { messages, tools } = JSON.parse(raw), users = messages.filter(m => m.role === 'user').map(text).join('\n');
    const call = tools?.length ? await play(messages.filter(m => m.role === 'tool').map(text), users, raw) : null;
    r.writeHead(200, { 'content-type': 'text/event-stream' });
    r.end(`data: ${JSON.stringify({ choices: [{ index: 0, delta: call ? { tool_calls: [{ index: 0, id: 'c' + ++ids, type: 'function', function: { name: call[0], arguments: JSON.stringify(call[1]) } }] } : { content: 'Done.' }, finish_reason: call ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`);
  }), modelPort = await listen(model), ports = createServer(), port = await listen(ports); await shut(ports);
  const env = { ...process.env, STRATA_HOME: home, STRATA_WORKSPACE: work, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_SHARE_PORT: '0', STRATA_TUNNEL_PORT: '0', STRATA_DIST: join(home, 'dist'), STRATA_REAL_ENGINE: '0', HOME: home, USERPROFILE: home };
  const host = spawn(process.execPath, ['--import', HELD, 'server/index.mjs'], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdio: 'ignore', windowsHide: true, env }), base = `http://127.0.0.1:${port}`;
  main.after(async () => { await stopHost(host); await shut(model); await removeFolder(home); });
  let up = false; for (let i = 0; i < 300 && !up; i++) { try { up = (await fetch(`${base}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 100)); } } assert.ok(up, 'the host started');
  const post = async (path, body) => { const r = await fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }), words = await r.text(); assert.ok(r.ok, `${path}: ${words.slice(0, 300)}`); return words; };
  const saved = JSON.parse(await post('/api/model-providers', { kind: 'custom', name: 'S', baseUrl: `http://127.0.0.1:${modelPort}/v1`, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm1', name: 'M', contextMax: 128000 }] }));
  let n = 0;
  /** One message in a chat of its own. Returns the cards and the results that the model read. */
  const say = async (message, next, workspaceId = 'root') => {
    const read = []; let sent = '';
    const mine = play = async (results, users, raw) => { sent = raw; read.splice(0, read.length, ...results); return next(results); };
    const frames = (await post('/api/chat/stream', { sessionId: 's' + ++n, requestId: 'r' + n, message, remoteModel: { connectionId: saved.connections[0].id, modelId: 'm1' }, workspaceId, history: [], mode: 'bypass' })).split('\n').filter(Boolean).map(l => JSON.parse(l));
    if (play === mine) play = () => null;
    const cards = [...new Map(frames.filter(f => f.type === 'agent-tool').map(f => [f.tool.id, f.tool])).values()];
    assert.equal(frames.at(-1).type, 'done', JSON.stringify(frames.at(-1)));
    return { cards, read, sent };
  };

  await main.test('a skill file that another program holds takes no other skill away, and comes with the next message', async () => {
    const there = () => ['aaa', 'bbb', 'kept-by-a-scanner', 'lll', 'mmm', 'zzz'].filter(name => existsSync(join(live, name, 'SKILL.md')));
    assert.deepEqual(there(), ['aaa', 'bbb', 'lll', 'mmm', 'zzz']);
    rmSync(held); await say('Hello.', () => null);
    assert.ok(there().includes('kept-by-a-scanner'), 'without a look at the Skills page');
  });

  const project = JSON.parse(await post('/api/workspaces', { path: other })).id;
  await post('/api/skills', { name: 'other rules', description: 'Rules of the other project', body: 'OTHER-RULE-TEXT', onlyIn: project });
  await post('/api/skills', { name: 'root rules', description: 'Rules of the first project', body: 'ROOT-RULE-TEXT', onlyIn: 'root' });
  await post('/api/skills', { name: 'cleanup', description: 'Old steps', body: 'CLEANUP-OFF-TEXT', enabled: false });
  await post('/api/skills', { name: 'my rules', description: 'My working rules', body: 'MY-RULE-TEXT' });

  await main.test('work in one project keeps the skills of that project while a message is sent in another one', async () => {
    let first = true;
    // A skill of one project is no file that the agent finds by itself: the first message of a chat in that project names it, or carries it when the words fit.
    const { read, sent } = await say('Do the long work.', async results => {
      if (first) {   // the other chat, and the second that the Harness needs to see changed skill files
        first = false; const mine = play; await say('Hello from the first project.', () => null); play = mine; await new Promise(r => setTimeout(r, 1200));
      }
      return [['skill', { name: 'other-rules' }], ['skill', { name: 'root-rules' }]][results.length];
    }, project);
    assert.equal(read.length, 2); assert.doesNotMatch(read.join(), /OTHER-RULE-TEXT|ROOT-RULE-TEXT/); assert.match(sent, /Workspace-scoped skills available for this workspace\]\\n- other rules: Rules of the other project \(/); assert.doesNotMatch(sent, /root rules/);
    const path = /other rules: Rules of the other project \((.*?SKILL\.md)\)/.exec(sent)[1].replace(/\\\\/g, '\\'); assert.match(readFileSync(path, 'utf8'), /OTHER-RULE-TEXT/, 'the file is still there after the message in the other project');
  });

  await main.test('a path such as /name in a message loads no skill that is off or belongs to another project', async () => {
    const { sent } = await say('Add a limit to the /other-rules route and call /cleanup there.', () => null);
    assert.doesNotMatch(sent, /OTHER-RULE-TEXT|CLEANUP-OFF-TEXT/);
    assert.match((await say('Use /my-rules please.', () => null)).sent, /MY-RULE-TEXT/, 'one that is on still loads');
  });

  await main.test('a skill that is off in the app does not hide the own skill of the person with the same name', async () => {
    const { read } = await say('Write the notes.', results => (results.length ? null : ['skill', { name: 'release-notes' }]));
    assert.match(read[0], /MY-OWN-RELEASE-NOTES/);
  });

  await main.test('an edit of the copy of a skill is refused with the right place, or it is still there after the next message', async () => {
    const file = join(live, 'my-rules', 'SKILL.md');
    const { cards, read } = await say('Learn from this.', results => [['read', { file_path: file }], ['edit', { file_path: file, old_string: 'MY-RULE-TEXT', new_string: 'MY-RULE-TEXT\nLESSON-ONE' }]][results.length]);
    await say('Hello again.', () => null);
    assert.ok(readFileSync(file, 'utf8').includes('LESSON-ONE') || (cards[1].state !== 'done' && /\.agents\/skills/.test(read[1])), `${cards[1].state}: ${read[1]}`);
  });

  await main.test('asked to forget something that is not stored, the assistant deletes no other note, and the card does not say Removed', async () => {
    await post('/api/memory', { title: 'Answers', content: 'Answer in short sentences.', kind: 'preference', confirmed: true });
    const { cards } = await say('Forget what I said about Kubernetes.', results => (results.length ? null : ['mcp__strata-memory__memory_forget', { query: 'kubernetes' }]));
    assert.equal(cards.length, 1); assert.notEqual(cards[0].state, 'done', cards[0].verb);
    assert.deepEqual((await (await fetch(`${base}/api/memory`)).json()).memories.map(m => m.title), ['Answers']);
  });
});
