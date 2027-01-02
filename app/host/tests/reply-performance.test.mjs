import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';
import { proxyCompletion } from '../server/inference.mjs';

async function library(name) {
  const source = await readFile(new URL('../src/lib/' + name + '.ts', import.meta.url), 'utf8');
  const js = await transform(source, { loader: 'ts', format: 'esm' });
  return import('data:text/javascript;base64,' + Buffer.from(js.code).toString('base64'));
}

const { withReplyStats, replyPerformance } = await library('reply-performance');
const { chatMetrics, matchesTurn } = await library('chat-metrics');
const reply = { id: 'm', requestId: 'r', role: 'assistant', at: new Date(5000).toISOString(), streaming: true };
const stats = (elapsedMs, tps, options) => ({ type: 'stats', elapsedMs, tps, source: 'stream', ...options });

test('request identity wins over session proximity, and retired or remote turns never pick up live counters', () => {
  const session = { id: 'chat', messages: [{ ...reply, tps: 22, tpsEstimated: true }] };
  const host = { phase: 'generating', outputTps: 77, promptTps: 220, sampledAt: 9000, context: { sessionId: 'chat' } };
  const matching = { ...host, context: { sessionId: 'other', requestId: 'r' } };
  assert.equal(matchesTurn(session, matching, 10000), true);
  assert.equal(matchesTurn(session, host, 10000), false);
  assert.equal(matchesTurn(session, { ...host, context: { sessionId: 'chat', requestId: 'previous' } }, 10000), false);
  assert.equal(matchesTurn({ ...session, messages: [ { ...reply, requestId: undefined } ] }, matching, 10000), false);
  for (const change of [{ streaming: false }, { remoteModel: true }, { local: true }, { timeSkipId: 'skip' }]) {
    assert.equal(matchesTurn({ ...session, messages: [{ ...reply, ...change }] }, matching, 10000), false);
  }
  for (const change of [{ sampledAt: 1 }, { queue: { running: 2 } }, { telemetry: { throughput: 'unavailable' } }]) {
    const m = chatMetrics(session, { ...matching, ...change }, undefined, 11000);
    assert.equal(m.speed, 22);
    assert.equal(m.speedEstimated, true);
    assert.equal(m.promptSpeed, null);
  }
  const m = chatMetrics(session, matching, undefined, 10000);
  assert.equal(m.speed, 77);
  assert.equal(m.speedEstimated, false);
});

test('each chart uses ordered observations from one request, with no synthetic endpoint for the average', () => {
  const a = withReplyStats(reply, stats(1200, 40, { requestId: 'r', ttftMs: 485, tokensOut: 25 }), 20000);
  const old = withReplyStats(a, stats(800, 700));
  assert.equal(old, a);
  const conflict = withReplyStats(a, stats(2600, 700, { requestId: 'other' }));
  assert.equal(conflict, a);
  const b = withReplyStats(a, stats(2000, 50, { promptTps: 411 }));
  assert.equal(replyPerformance(b).estimated, true);
  const c = withReplyStats(b, stats(6000, 55));
  const finished = withReplyStats(c, { type: 'done', tps: 47, source: 'engine', tokensOut: 275, cachedTokens: 110, hitRate: 0.4 });
  const result = replyPerformance({ ...finished, inputTokens: 200, durationMs: 6300, streaming: false, quant: 'Q4_K_M' });
  assert.deepEqual(result.samples.map(s => s.ms), [1200, 2000, 6000]);
  assert.ok(result.samples.every(s => s.estimated));
  assert.equal(result.samples[2].gap, true);
  assert.equal(result.peak, 55);
  assert.equal(result.average, 47);
  assert.equal(result.speed, 47);
  assert.equal(result.promptSpeed, 411);
  assert.equal(result.estimated, false);
  assert.equal(result.elapsedMs, 6300);
  assert.equal(result.ttftMs, 485);
  assert.equal(result.cachedTokens, 110);
  assert.equal(result.hitRate, 55);
  assert.equal(result.expertHitRate, 40);
  assert.equal(result.quant, 'Q4_K_M');
  assert.equal(replyPerformance({ ...finished, remoteModel:true, quant:'Q4_K_M' }).quant, null);
  assert.equal(replyPerformance({ ...finished, quant:'/Users/someone/model.gguf' }).quant, null);
});

test('a long turn is bounded while its endpoints, peak and reporting gap survive compaction', () => {
  let m = reply;
  for (let i = 1; i <= 2500; i++) m = withReplyStats(m, stats(400 * i + (i >= 134 ? 4000 : 0), i === 86 ? 87 : 45));
  const { samples, peak } = replyPerformance(JSON.parse(JSON.stringify(m)));
  assert.ok(m.performanceSamples.length <= 96);
  assert.equal(peak, 87);
  assert.equal(samples[0].ms, 400);
  assert.equal(samples.at(-1).ms, 1004000);
  assert.ok(samples.every((s, i) => !i || s.ms > samples[i-1].ms));
  assert.ok(samples.every((s, i) => !i || s.ms - samples[i-1].ms < 50000));
  assert.equal(samples.filter(s => s.gap).length, 1);
});

test('unknowns remain missing and malformed observations cannot poison the chart', () => {
  const m = replyPerformance({
    ...reply, streaming: false, inputTokens: 1, cachedTokens: 999, hitRate: -1,
    tps: NaN, promptTps: -30, performanceSamples: [null, { ms: -1, tps: 0 }, { ms: 5, tps: Infinity }],
  });
  assert.deepEqual(m.samples, []);
  for (const k of ['peak', 'average', 'speed', 'promptSpeed', 'cachedTokens', 'hitRate', 'expertHitRate', 'elapsedMs', 'ttftMs']) assert.equal(m[k], null, k);
  const legacy = { ...reply, streaming: false, durationMs: 4321, tps: 50, usageSource: 'reported' };
  const finished = replyPerformance(legacy);
  assert.equal(finished.speed, 50);
  assert.deepEqual(finished.samples, []);
  assert.equal(replyPerformance(withReplyStats(reply, stats(undefined, 34), 7200), 7200).samples[0].ms, 2200);
});

test('context uses the final measured occupancy, never cumulative agent usage or a different model', () => {
  const last = { ...reply, inputTokens: 55000, tokens: 22, agentTurn: true, streaming: false };
  const session = { messages: [last] };
  assert.equal(chatMetrics(session, null, 32768).used, null);
  const recorded = chatMetrics({ messages: [{ ...last, contextUsed: 9500, contextMax: 32768 }] }, null, 131072);
  assert.equal(recorded.max, 32768, 'the saved context limit matches the saved occupancy after a model switch');
  assert.equal(chatMetrics({ messages: [{ ...last, contextUsed: 9500, inputTokens: undefined }] }, null, 32768).used, 9500);
  assert.equal(chatMetrics({ messages: [{ ...last, contextUsed: 9000 }, { ...reply, remoteModel: true }] }, null, 32768).used, null);
});

test('supervised chat streams provide request-local samples and replace them with measured final rates', async t => {
  let now = 10000;
  t.mock.method(Date, 'now', () => now);
  const frames = [];
  const packets = [
    { choices: [{ delta: { reasoning_content: 'first' } }] },
    { choices: [{ delta: { content: 'next' } }] },
    { choices: [{ delta: {}, finish_reason: 'stop' }] },
    { usage: { prompt_tokens: 200, completion_tokens: 12, prompt_tokens_details: { cached_tokens: 150 } },
      timings: { prompt_per_second: 380, predicted_per_second: 21, hit_rate: 0.63 } },
  ];
  t.mock.method(globalThis, 'fetch', async () => new Response(packets.map(p => 'data: ' + JSON.stringify(p) + '\n').join('')));
  await proxyCompletion({
    supervised: true, baseUrl: 'http://localhost/v1', message: 'Hello',
    onFrame: frame => {
      frames.push(frame);
      if (frame.type === 'start') now += 100;
      if (frame.type === 'reasoning') now += 550;
      if (frame.type === 'delta') now += 480;
    },
  });
  const samples = frames.filter(f => f.type === 'stats');
  assert.ok(samples.length > 0);
  assert.ok(samples.every(f => f.source === 'stream' && f.elapsedMs >= 650 && f.ttftMs === 100));
  const final = frames.at(-1);
  assert.equal(final.type, 'done');
  assert.equal(final.source, 'engine');
  assert.equal(final.tps, 21);
  assert.equal(final.promptTps, 380);
  assert.equal(final.cachedTokens, 150);
  assert.equal(final.hitRate, 0.63);
});
