import test from 'node:test';
import assert from 'node:assert/strict';
import { benchmarkSummary, replyComparison, replyTimeline } from '../src/lib/performance-insights.ts';

const reply = (id, fields = {}) => ({
  id, role: 'assistant', at: '2026-03-16T12:15:00Z', content: 'Private reply', model: 'Qwen3.8-Flash-Next',
  usageSource: 'reported', tps: 50, ...fields,
});

test('only earlier measured replies of this model and route contribute to its average', () => {
  const first = reply('first', { tps: 30, requestId: 'earlier', model: 'Qwen3.8-Flash-Next · Q4_K_M', quant: 'Q4_K_M' });
  const selected = reply('selected', { tps: 48, requestId: 'current', quant: 'Q2_0' });
  const unrelated = [
    { role: 'system' }, { role: 'user' }, { demo: true }, { example: true }, { timeSkipId: 'job' }, { local: true },
    { usageSource: 'demo' }, { usageSource: 'estimated' }, { tpsEstimated: true }, { usageSource: 'unavailable' }, { streaming: true },
    { error: 'failed' }, { remoteModel: true }, { tps: 0 }, { tps: NaN }, { tps: -2 }, { tps: Infinity },
    { model: 'Qwen3.8-Flash' }, { requestId: 'current' },
  ].map((fields, i) => reply('ignore' + i, fields));
  const chat = [first, ...unrelated, { ...first, id: 'copy' }, reply('another'), selected, reply('later', { tps: 150 })];
  assert.deepEqual(replyComparison(chat, { ...selected }), { count: 2, averageTps: 40, changePct: 20 });
  assert.equal(replyComparison(chat, first), null);
  assert.equal(replyComparison(chat, reply('absent')), null);
  for (const skipped of unrelated) assert.equal(replyComparison([skipped, selected], selected), null);
});

test('live turns do not scan the transcript, and model identity must be known', () => {
  const chat = new Proxy([], { get() { throw Error('traversed'); } });
  assert.equal(replyComparison(chat, reply('live', { streaming: true })), null);
  assert.equal(replyComparison(chat, reply('missing', { model: 'undefined' })), null);
  const selected = reply('b', { tps: 20, remoteModel: true });
  assert.deepEqual(replyComparison([reply('a', { tps: 25, remoteModel: true }), selected], selected),
    { count: 1, averageTps: 25, changePct: -20 });
});

test('a stopped turn is labelled when copied and cannot be a benchmark or baseline', () => {
  const stopped = reply('partial', { stopped: true, tps: 25 });
  const chat = [reply('a'), stopped, reply('b')];
  assert.equal(replyComparison(chat, stopped), null);
  assert.deepEqual(replyComparison(chat, chat[2]), { count: 1, averageTps: 50, changePct: 0 });
  const text = benchmarkSummary(stopped, { tr: label => label === 'Stopped' ? 'Angehalten' : label });
  assert.equal(text, 'Strata · Performance · Angehalten\nLocal model\nDecode · 25 tok/s');
});

test('writing excludes both latency and thinking, and missing timings are not invented', () => {
  const measured = reply('turn', { durationMs: 4573, ttftMs: 852, reasoningMs: 1280 });
  assert.deepEqual(replyTimeline(measured).phases, [
    { kind: 'reading', ms: 852 }, { kind: 'thinking', ms: 1280 }, { kind: 'writing', ms: 2441 },
  ]);
  assert.equal(replyTimeline({ ...measured, ttftMs: 0, reasoningMs: undefined }).writingMs, 4573);
  assert.equal(replyTimeline({ ...measured, durationMs: 900 }).writingMs, null);
  assert.equal(replyTimeline({ ...measured, reasoning: 'Unmeasured', reasoningMs: undefined }).writingMs, null);
  assert.equal(replyTimeline({ ...measured, ttftMs: NaN }).writingMs, null);
  assert.deepEqual(replyTimeline(reply('old')).phases, []);
});

test('elapsed live reasoning uses the supplied clock and stops on historical turns', () => {
  const started = Date.parse(reply('a').at);
  const live = reply('agent', { content: '', streaming: true, reasoningStartedAt: started + 300 });
  const now = started + 1000;
  assert.equal(replyTimeline(live, now).durationMs, 1000);
  assert.equal(replyTimeline(live, now).thinkingMs, 700);
  assert.equal(replyTimeline(live, started - 1).durationMs, null);
  assert.equal(replyTimeline(live, started - 1).thinkingMs, null);
  assert.equal(replyTimeline({ ...live, streaming: false }, now).thinkingMs, null);
  assert.equal(replyTimeline({ ...live, streaming: false }, now).durationMs, null);
});

test('tool durations are cumulative and may overlap, denied and proposed calls never ran', () => {
  const tools = [{ state: 'done', durationMs: 900 }, { state: 'error', durationMs: 800 },
    { state: 'denied' }, { state: 'proposed' }];
  const turn = reply('agent', { durationMs: 1200, ttftMs: 110, tools });
  const result = replyTimeline(turn);
  assert.equal(result.toolCount, 2);
  assert.equal(result.toolMs, 1700);
  assert.equal(result.writingMs, null);
  assert.deepEqual(result.phases.at(-1), { kind: 'tools', ms: 1700 });
  assert.equal(replyTimeline({ ...turn, tools: [...tools, { state: 'running' }] }).toolMs, null);
});

test('benchmark copies metrics, a verified family name and a known quant only', () => {
  const turn = reply('secret-id', {
    model: 'Secret client model', requestId: 'secret-id', quant: 'UD-Q4_K_XL',
    reasoning: 'Private reasoning', tools: [{ state: 'done', target: '/Users/private' }],
    durationMs: 1200, inputTokens: 101, tokens: 10, cachedTokens: 0, hitRate: 0.62, promptTps: 201, ttftMs: 20,
  });
  const summary = benchmarkSummary(turn, { catalogName: 'Qwen3.8-Flash-Next', used: 111, max: 32768, peakTps: 51.8 });
  assert.equal(summary, [
    'Strata · Performance', 'Qwen3.8-Flash-Next · UD-Q4_K_XL', 'Decode · 50 tok/s', 'Prompt reading · 201 tok/s',
    'Peak speed · 51.8 tok/s', 'First token · 20 ms', 'Duration · 1,200 ms', 'Input tokens · 101', 'Output tokens · 10',
    'Cached tokens · 0', 'Expert cache hit rate · 62%', 'Context · 111 / 32,768',
  ].join('\n'));
});

test('benchmark omits raw labels, bogus values and suppressed readings, even for custom and remote models', () => {
  for (const unsafe of ['/Users/client', 'C:\\client', 'client.gguf', 'Q2_0\nclient', 'https://client', 'Q3_\u202eclient']) {
    const turn = reply('private', { model: unsafe, quant: unsafe, tokens: -4, inputTokens: '123', contextUsed: 92, contextMax: 512 });
    const text = benchmarkSummary(turn, { catalogName: unsafe, speed: null, used: null, promptSpeed: 0, peakTps: Infinity });
    assert.equal(text, 'Strata · Performance\nLocal model');
  }
  const remote = reply('api', { remoteModel: true, quant: 'IQ3_XXS', usageSource: 'estimated', tps: 4.5 });
  const text = benchmarkSummary(remote, { catalogName: 'Internal', locale: 'de', tr: label => label === 'Estimated' ? 'Geschätzt' : label });
  assert.equal(text, 'Strata · Performance · Geschätzt\nAPI model\nDecode · 4,5 tok/s');
});

test('a measured final average may have a sampled peak based on estimates', () => {
  const turn = reply('mix', { inputTokens: 10, cachedTokens: 100, performanceSamples: [{ ms: 310, tps: 60, estimated: true }] });
  const text = benchmarkSummary(turn, { peakTps: 60 });
  assert.match(text, /Estimated peak speed · 60 tok\/s/);
  assert.doesNotMatch(text, /Cached tokens/);
});
