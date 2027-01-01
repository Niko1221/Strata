/**
 * A model server drops the connection in the middle of an answer. Real Harness, scripted server: what the page is told to take away.
 *  - a message sent while the app waits to ask again: the frame counts the lost half and puts the message after the text that stays;
 *    a window that opens later, while the turn runs or after it, is told that an answer began anew;
 *  - a research run hides its notes while it gathers: nothing that the page has is lost;
 *  - what the app wrote after the half (the line about a summary, the gap before the next round of a goal) stays whole, and only the half goes.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const wait = ms => new Promise(r => setTimeout(r, ms));

async function rig(t, answer) {
  let n = 0;
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') { res.setHeader('content-type', 'application/json'); return res.end('{"object":"list","data":[{"id":"m"}]}'); }
    const { text, drop, after, refuse } = /evolving goals/.test(raw) ? { text: 'Summary: small things.' } : JSON.parse(raw).tools?.length ? await answer(++n) : { text: 'Title' };
    if (refuse) { res.writeHead(400, { 'content-type': 'application/json' }); return res.end(JSON.stringify({ error: { message: refuse } })); }
    const send = (delta, end = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason: end }] })}\n\n`);
    res.writeHead(200, { 'content-type': 'text/event-stream' }); send({ role: 'assistant', content: '' }); send({ content: text });
    if (drop) { await wait(150); res.socket.destroy(); return; }
    await after?.(); send({}, 'stop'); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = mkdtempSync(join(tmpdir(), 'strata-lost-')), ws = join(dir, 'ws'), frames = []; mkdirSync(ws);
  const bridge = createAgentBridge({ dataDir: join(dir, 'data'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${server.address().port}/v1`, modelId: 'm', context: 32768, slots: 1 }], connections: () => [], env: process.env });
  t.after(async () => { await bridge.close(); server.closeAllConnections(); await new Promise(r => server.close(r)); rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 }); });
  return { bridge, frames, turn: { chatId: 'a', requestId: 'r1', workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) } };
}

/** The text of a page that was there: the rule of catchUpText and catchUpTurn (store.ts) for a reply without a message in it. */
const pageText = frames => frames.reduce((s, f) => f.type === 'delta' ? s + f.text : f.type === 'resync' ? (f.lost === undefined ? f.content : s.slice(0, s.length - f.lost)) : s, '');
const summaryKey = /^Older messages were summarized/, big = 'The pagoda has many floors and each colour tells a story. '.repeat(120);
const tooLong = "This model's maximum context length is 32768 tokens. However, your messages resulted in 40000 tokens.";

/** Three long answers, then one that breaks off; the attempt after it is refused as too long, so the Harness summarizes. `next` answers from there on. */
async function summarized(t, next) {
  const r = await rig(t, n => n <= 3 ? { text: `Answer ${n}. ${big}` } : n === 4 ? { text: 'FIRST half because', drop: true } : n === 5 ? { refuse: tooLong } : next(n));
  for (const i of [1, 2, 3]) await r.bridge.runTurn({ ...r.turn, requestId: 'q' + i, message: `Question ${i}. ${big}` });
  r.frames.length = 0;
  return r;
}

test('a summary between the lost half and the new attempt: the half goes, the line of the app stays whole, also for a window that opens then', { skip, timeout: 120_000 }, async t => {
  const window = [], message = 'and the colour';
  const r = await summarized(t, n => n === 6
    ? { text: 'SECOND whole answer.', after: () => r.bridge.steerMessage({ chatId: 'a', requestId: 'r1', text: message }) }
    : { text: 'THIRD whole answer.', after: async () => { for (let i = 0; i < 100 && !/THIRD/.test(pageText(r.frames)); i++) await wait(50); r.bridge.attach({ chatId: 'a', requestId: 'r1', onFrame: f => window.push(f) }); } });
  await r.bridge.runTurn({ ...r.turn, message: 'what is it' });
  const text = pageText(r.frames), line = r.frames.find(f => f.type === 'delta' && summaryKey.test(f.key ?? ''))?.text.trim();
  assert.ok(line, 'the Harness summarized');
  assert.deepEqual(text.split(/\n\s*\n/).filter(Boolean), [line, 'SECOND whole answer.', 'THIRD whole answer.']);
  const sync = window.find(f => f.type === 'resync');
  assert.equal(sync.content, text, 'the window has the line of the app too');
  assert.deepEqual(sync.said.map(l => l.text), [line], 'with its key, once');
  assert.deepEqual(sync.followUps.map(p => [p.text, sync.content.slice(0, p.offset).trimEnd().endsWith('SECOND whole answer.'), sync.content.slice(p.offset).trim()]), [[message, true, 'THIRD whole answer.']]);
});

test('a summary after the lost half, and the new attempt is refused for good: the half stays', { skip, timeout: 120_000 }, async t => {
  const r = await summarized(t, () => ({ refuse: 'The slot is not ready.' }));
  await r.bridge.runTurn({ ...r.turn, message: 'what is it' });
  assert.match(pageText(r.frames), /^FIRST half because\n\nOlder messages were summarized[^\n]*\.\s*$/);
});

test('a goal goes on by itself after a lost half and a refusal: the half goes, what stood before it stays', { skip, timeout: 120_000 }, async t => {
  for (const before of [[], ['Round one.']]) {   // the rounds that ended well before it
    const r = await rig(t, n => n <= before.length ? { text: before[n - 1] } : [null, { text: 'FIRST half because', drop: true }, { refuse: 'The slot is not ready.' }][n - before.length] ?? { text: 'SECOND whole answer.' });
    const run = r.bridge.goalCommand({ ...r.turn, message: '/goal Say what it is', line: 'Say what it is' });
    for (let i = 0; i < 1000 && !/SECOND whole answer\./.test(pageText(r.frames)); i++) await wait(50);
    const text = pageText(r.frames);
    await r.bridge.stop('a'); await run;
    assert.equal(text.slice(0, text.indexOf('SECOND')), before.map(x => x + '\n\n').join(''));
  }
});

test('a message during the wait: the lost half is counted, the message stands after what stays', { skip, timeout: 120_000 }, async t => {
  const running = [], ended = [], opened = onFrame => r.bridge.attach({ chatId: 'a', requestId: 'r1', onFrame });
  const r = await rig(t, async n => {
    if (n === 1) return { text: 'FIRST half because', drop: true };
    if (n === 2) { await r.bridge.steerMessage({ chatId: 'a', requestId: 'r1', text: 'and the colour' }); await wait(500); }
    return { text: 'SECOND whole answer.', after: async () => { for (let i = 0; i < 100 && !r.frames.some(f => f.replace); i++) await wait(50); if (n === 2) opened(f => running.push(f)); } };
  });
  await r.bridge.runTurn({ ...r.turn, message: 'what is it' });
  opened(f => ended.push(f));
  for (const page of [running, ended]) {
    const sync = page.find(f => f.type === 'resync');
    assert.equal(sync.replace, true, 'the saved chat may still hold the lost half'); assert.match(sync.content, /^SECOND/); assert.equal(sync.followUps[0].offset, 0);
  }
  const frame = r.frames.find(f => f.type === 'resync' && f.replace);
  assert.equal(frame.lost, 'FIRST half because'.length); assert.equal(frame.content, '');
  assert.deepEqual(frame.followUps.map(p => [p.text, p.offset]), [['and the colour', 0]]);
});

test('a research run that hides its notes: a break in them takes nothing from the page', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t, n => (n === 1 ? { text: 'NOTES half because', drop: true } : { text: 'Whole words.' }));
  await r.bridge.researchCommand({ ...r.turn, message: '/research pagodas', line: 'pagodas' });
  const frame = r.frames.find(f => f.type === 'resync' && f.replace);
  assert.ok(frame, 'the attempt was replaced'); assert.equal(frame.lost, 0);
  assert.doesNotMatch(frame.content, /NOTES/);
});
