// How full a chat is, and what may be summarized away: counted is what the model is sent, not what is stored.
import test from 'node:test';
import assert from 'node:assert/strict';
import { apply } from '../server/agent/plugins/strata-context.mjs';
import { guardPressureCompaction } from '../server/agent/plugins/strata-compaction.mjs';
import { projectResults } from '../server/agent/plugins/strata-results.mjs';
import { countTokens, estimateMessage, estimateTools } from '../server/agent/context-budget.mjs';
import { buildProfile } from '../server/agent/profile.mjs';

const price = messages => messages.reduce((n, m) => n + estimateMessage(m), 0);

test('a chat with long logs and a big tool server is counted by what is sent: previews, and only the tools of its view', () => {
  const tools = ['read', 'result_range', 'mcp__shop__orders'].map(name => ({ name, description: 'd'.repeat(name.startsWith('mcp') ? 40_000 : 40), parameters: {} })), view = tools.slice(0, 2);
  const log = [], add = (type, data, sourceEventSeqs) => log.push({ seq: log.length, type, data, sourceEventSeqs }) - 1;
  for (let i = 0; i < 6; i++) {
    const id = 'c' + i, args = JSON.stringify({ file_path: `run${i}.log` });
    add('assistant/message', { message: { id: 'a' + i, role: 'assistant', content: [{ type: 'tool-call', id, name: 'read', arguments: args }] } });
    const call = add('tool/call', { callId: id, name: 'read', arguments: args });
    add('tool/result', { message: { id: 'r' + i, role: 'tool', toolCallId: id, content: [{ type: 'text', text: Array.from({ length: 900 }, (_, k) => (k === 450 ? `FAIL case ${i} expected 4 but got 5` : `PASS case ${k} of the module that checks prices`)).join('\n') }] } }, [call]);
  }
  const events = log.filter(e => e.data.message), messages = events.map(e => e.data.message), header = { config: {}, tools };
  const session = { id: 'counted', log, surface: { nodes: events.map(e => e.seq) }, eventAt: seq => log[seq], requestHeader: () => header };
  const nodes = events.map(e => ({ seq: e.seq, tokens: estimateMessage(e.data.message), heuristicTokens: estimateMessage(e.data.message) }));
  const stored = { nodes, surfaceTokens: price(messages), totalTokens: price(messages) + estimateTools(header) }; let now = stored;
  const tokenMeter = { measure: () => now };
  apply({ tokenMeter, llm: { stream() {}, [Symbol.for('strata.requestView')]: options => ({ ...options, tools: options.tools.slice(0, 2) }) }, inject() {}, on() {} });
  const sent = projectResults({ sessionId: 'counted', messages, tools: view }).messages, real = price(sent) + estimateTools({ tools: view });
  assert.ok(stored.totalTokens > real * 5, `setup: ${stored.totalTokens} tokens are stored, ${real} are sent`);
  assert.equal(tokenMeter.measure(session, header).totalTokens, real);
  // The server counted the last prompt itself: only the result that came after it is still an estimate, and it never held the hidden tools.
  now = { ...stored, baseline: { kind: 'usage' }, totalTokens: 50_000 + price(messages.slice(-1)) };
  assert.equal(tokenMeter.measure(session, header).totalTokens, 50_000 + price(sent.slice(-1)));
});

test('a server that never says how much it read: the chat is counted by the app itself, not with four characters a token', () => {
  const words = 'const a7 = { x: 1, y: [2, 3] };\n'.repeat(800), message = { id: 'a', role: 'assistant', content: [{ type: 'text', text: words }] }, event = usage => ({ seq: 0, type: 'assistant/message', data: { message, usage } });
  const nodes = [{ seq: 0, tokens: estimateMessage(message), heuristicTokens: estimateMessage(message) }], held = { nodes, surfaceTokens: nodes[0].tokens, totalTokens: nodes[0].tokens };
  const session = { id: 'quiet', log: [], surface: { nodes: [0] }, eventAt: () => event(), deriveEventMessage: e => e.data.message, requestHeader: () => ({ config: {} }) };
  // The event that is reported is a new answer: the one above is what the server has read.
  const answered = usage => { on['session/event'](session, { ...event(usage), seq: 1 }); return tokenMeter.measure(session, { config: {} }).totalTokens; };
  const on = {}, tokenMeter = { measure: () => held }; apply({ tokenMeter, llm: { stream() {} }, inject() {}, on: (name, run) => { on[name] = run; } });
  const own = answered(undefined), real = countTokens(words);
  assert.ok(real > held.totalTokens * 1.3, 'setup: dense text'); assert.ok(Math.abs(own - real) < real * 0.1, `${own} for ${real}`);
  assert.equal(answered({ inputTokens: held.totalTokens * 2 }), held.totalTokens * 2, 'the word of the server counts more');
  assert.equal(answered(undefined), held.totalTokens * 2, 'and stays, when one answer was stopped before it');
});

/** How often a summary is asked for. Tokens are real ones; `density` of them stand in four characters. */
async function summaries({ density, sampled, limit, toolTokens, messages }) {
  const header = { config: { provider: 'p', model: 'm' }, tools: [{ name: 'x'.repeat(toolTokens * 4 / density) }] };
  const nodes = messages.map((real, i) => ({ seq: i + 1, heuristicTokens: real / density, tokens: sampled ? real : real / density }));
  let asked = 0;
  const compaction = { compactIfNeeded(agent, _, signal) { return this.compactRegion(1, nodes.length, agent, signal); }, async compactRegion() { asked++; return 'checkpoint'; } };
  guardPressureCompaction(compaction, { measure: () => ({ nodes, totalTokens: messages.reduce((a, b) => a + b, toolTokens) }) }, () => {}, { p: { m: limit } });
  await compaction.compactIfNeeded({ session: { requestHeader: () => header } }, 'pressure');
  return asked;
}
test('dense text that was only estimated is not taken for instructions and tools that no summary can remove', async () => {
  assert.equal(await summaries({ density: 2, sampled: false, limit: 20_071, toolTokens: 7000, messages: [15_000, 15_000] }), 1, 'a chat of 37,000 tokens loaded again with 32K');
  assert.equal(await summaries({ density: 2, sampled: true, limit: 10_036, toolTokens: 10_500, messages: [600, 900] }), 0, 'tools that really fill the limit: no summary helps');
});

test('the summary after a refused request ends before the message that has no answer yet', async () => {
  const event = (type, kind) => ({ type, data: { source: { kind } } }), user = event('user/message', 'user'), answer = event('assistant/message', 'model'), note = event('user/message', 'model-change');
  const ended = async (events, end, trigger = 'context-overflow') => {
    let last;
    const compaction = { compactIfNeeded(agent) { return this.compactRegion(0, end, agent); }, async compactRegion(_, to) { last = to; return 'checkpoint'; } };
    guardPressureCompaction(compaction, { measure: () => ({ nodes: events.map((_, seq) => ({ seq, tokens: 900 })) }) }, () => {});
    await compaction.compactIfNeeded({ session: { surface: { nodes: events.map((_, seq) => seq) }, eventAt: seq => events[seq] } }, trigger);
    return last;
  };
  assert.equal(await ended([user, answer, user, note], 2), 1, 'the Harness keeps the last node only, and that is a note');
  assert.equal(await ended([user, answer, event('user/message', 'goal'), note], 2), 1, 'the round of a goal');
  assert.equal(await ended([user, answer, user], 1), 1, 'the message is the last node: nothing to change');
  assert.equal(await ended([user, answer, user, answer, note], 3), 3, 'it was answered');
  assert.equal(await ended([user, answer, user, note], 2, 'pressure'), 2);
});

test('the rules file of a project takes at most half of the smallest local window', () => {
  const most = (...windows) => JSON.parse(buildProfile({ connections: [], local: windows.map((context, i) => ({ id: 'm' + i, modelId: 'm' + i, baseUrl: 'http://127.0.0.1:1/v1', context })) }).patch.split('\n').slice(1).join('\n'))
    .find(e => e.id === 'preset-standard').config.plugins.find(p => p.id === 'agent-instructions').config.maxBytes;
  // Bytes, and a token is about four of them: an eighth of the window. With 65,536 at 24K nearly every message was followed by a summary.
  assert.deepEqual([most(24_576), most(131_072, 32_768), most(262_144), most()], [12_288, 16_384, 65_536, 65_536]);
});
