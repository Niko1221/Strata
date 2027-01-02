// Pressure compaction on a window the fixed part of an agent chat (system prompt + tools, about 10.5K tokens) nearly fills.
// At a 16K window compaction started at 10,036 tokens (11,776 now), below that fixed part: every step started a compaction (a summary request that reads the
// conversation, then a rewritten history the engine reads again from the start). A range whose summary cannot bring the conversation under the
// limit is left alone. The scripted compaction service stands in for the Harness's.
import test from 'node:test';
import assert from 'node:assert/strict';
import { guardPressureCompaction } from '../server/agent/plugins/strata-compaction.mjs';
import { standardPreset } from '../server/agent/preset.mjs';
import { compactionThreshold, localOutputBudget } from '../server/agent/profile.mjs';

const limitOf = window => compactionThreshold(window, localOutputBudget(window));

function scripted({ total, nodes, provider = 'strata-local', model = 'inkling', range = [0, nodes.length - 1] }) {
  const attempts = [];
  const agent = { session: { requestHeader: () => ({ config: { provider, model } }) } };
  const meter = { measure: () => ({ nodes, totalTokens: total() }) };
  const compaction = {
    async compactIfNeeded(owner, trigger, signal) { return this.compactRegion(nodes[range[0]].seq, nodes[range[1]].seq, owner, signal); },
    async compactRegion() { attempts.push('summary request'); return 'checkpoint'; },
  };
  return { agent, meter, compaction, attempts, compact: trigger => compaction.compactIfNeeded(agent, trigger, new AbortController().signal) };
}

test('the limits the profile writes: 16K starts below the fixed part, 32K and 128K leave room', () => {
  assert.equal(limitOf(16384), 11776);
  assert.equal(limitOf(32768), 23593);
  assert.equal(limitOf(131072), 86016);
});

test('pressure compaction is left alone when the fixed part (instructions and tools) alone reaches the limit', async () => {
  const limits = { 'strata-local': { inkling: limitOf(16384) } };
  // 13,500 tokens in all: 1,500 in the conversation, 12,000 of instructions and tools (the limit is 11,776)
  const s = scripted({ total: () => 13500, nodes: [{ seq: 1, tokens: 600 }, { seq: 2, tokens: 900 }] });
  guardPressureCompaction(s.compaction, s.meter, () => {}, limits);
  assert.equal(await s.compact('pressure'), null);
  assert.equal(await s.compact('pressure'), null, 'and the next step does not start another one');
  assert.deepEqual(s.attempts, [], 'no summary request, so the engine keeps the conversation it holds');
  assert.equal(await s.compact('context-overflow'), 'checkpoint', 'a real overflow keeps its recovery');
  assert.deepEqual(s.attempts, ['summary request']);
});

test('a conversation the summary can bring under the limit is still summarised', async () => {
  const limits = { 'strata-local': { inkling: limitOf(32768) } };
  // 20,200 tokens in all (over the 20,071 limit): 8,000 in the conversation, 12,200 of instructions and tools, under the limit once it is a summary
  const s = scripted({ total: () => 20200, nodes: [{ seq: 1, tokens: 3000 }, { seq: 2, tokens: 5000 }] });
  guardPressureCompaction(s.compaction, s.meter, () => {}, limits);
  assert.equal(await s.compact('pressure'), 'checkpoint');
  assert.deepEqual(s.attempts, ['summary request']);
});

test('a huge newest message outside the range does not stop the summary that makes room for it (the retry after a refusal)', async () => {
  // The real-Harness test "a chat the model server refused once is not stuck" met this: the range is the older messages (22,491 tokens by the meter), the
  // newest message is huge (30,678 more outside the range), the fixed part is small. 991fe4fc5b judged by what was outside the RANGE, skipped the summary,
  // and the chat stayed refused.
  const limits = { 'strata-local': { inkling: limitOf(32768) } };
  const nodes = [{ seq: 1, tokens: 9000 }, { seq: 2, tokens: 8000 }, { seq: 3, tokens: 5491 }, { seq: 4, tokens: 30000 }, { seq: 5, tokens: 678 }];
  const s = scripted({ total: () => 53169, nodes, range: [0, 2] });               // the nodes add up to the total: no fixed part measured
  guardPressureCompaction(s.compaction, s.meter, () => {}, limits);
  assert.equal(await s.compact('pressure'), 'checkpoint');
  const withFixed = scripted({ total: () => 53169 + 10000, nodes, range: [0, 2] });   // a fixed part of 10,000 (under the 20,071 limit)
  guardPressureCompaction(withFixed.compaction, withFixed.meter, () => {}, limits);
  assert.equal(await withFixed.compact('pressure'), 'checkpoint');
  assert.deepEqual(withFixed.attempts, ['summary request']);
});

test('without a limit for the model, or without a measured total, nothing changes', async () => {
  const none = scripted({ total: () => 50000, nodes: [{ seq: 1, tokens: 600 }, { seq: 2, tokens: 900 }] });
  guardPressureCompaction(none.compaction, none.meter, () => {}, { 'strata-local': { other: 10036 } });
  assert.equal(await none.compact('pressure'), 'checkpoint');
  const unmeasured = scripted({ total: () => undefined, nodes: [{ seq: 1, tokens: 600 }, { seq: 2, tokens: 900 }] });
  guardPressureCompaction(unmeasured.compaction, unmeasured.meter, () => {}, { 'strata-local': { inkling: 10036 } });
  assert.equal(await unmeasured.compact('pressure'), 'checkpoint');
  const old = scripted({ total: () => 50000, nodes: [{ seq: 1, tokens: 600 }, { seq: 2, tokens: 900 }] });
  guardPressureCompaction(old.compaction, old.meter, () => {});
  assert.equal(await old.compact('pressure'), 'checkpoint', 'the three-argument call of before');
});

test('the preset hands the limits to the compaction plugin and stays deterministic', () => {
  const limits = { 'strata-local': { inkling: 10036 } };
  const row = standardPreset({ compactionLimits: limits }).plugins.find(p => p.id === 'compaction').config.find(p => p.id === 'strata-compaction');
  assert.deepEqual(row.config, { limits });
  assert.equal(JSON.stringify(standardPreset({ compactionLimits: limits })), JSON.stringify(standardPreset({ compactionLimits: limits })));
  assert.deepEqual(standardPreset().plugins.find(p => p.id === 'compaction').config.find(p => p.id === 'strata-compaction').config, { limits: {} });
});
