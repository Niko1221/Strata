import test from 'node:test';
import assert from 'node:assert/strict';
import { ChildProjector } from '../server/agent/children.mjs';
import { TurnProjector } from '../server/agent/events.mjs';
import { ActivityGroups } from '../server/agent/deliverables.mjs';
import { withReplyStats } from '../src/lib/reply-performance.ts';
import { benchmarkSummary, replyTimeline } from '../src/lib/performance-insights.ts';

const chunk = (chunk, attemptId = 'a') => ({ type: 'assistant-stream', frame: { type: 'chunk', chunk, attemptId } });
const event = (type, data = {}, time = 10) => ({ type: 'event', event: { type, time, data } });
const settled = (usage, time) => event('assistant/message', { usage }, time);
const reading = { inputTokens: 10, outputTokens: 3, cacheReadTokens: 12, cacheWriteTokens: 4 };
const measured = chunk({ type: 'usage', usage: reading });
function finish(parent, options = {}) {
  parent.ended = { kind: 'completed' };
  return parent.finish(options).at(-1);
}

test('usage is folded once across live and durable records, including reconnects without live usage', () => {
  const parent = new TurnProjector();
  parent.consume(measured);
  parent.consume(settled(reading));
  parent.consume(settled({ inputTokens: 7, outputTokens: 9, cacheReadTokens: 0 }));
  const done = finish(parent);
  assert.deepEqual([done.tokensIn, done.tokensOut, done.cachedTokens, done.contextTokens], [33, 12, 12, 16]);
  assert.deepEqual(done.agentUsage, {
    requests: 2, reported: 2, reportedTokens: 45, readReports: 2, cacheReads: 12, writeReports: 1, cacheWrites: 4, freshInput: 21,
  });
});

test('0 tokens in and 0 out is a server that reported nothing, 10 in and 0 out is a reading', () => {
  const done = usage => { const parent = new TurnProjector(); parent.consume(chunk({ type: 'usage', usage })); return finish(parent); };
  assert.equal(done({ inputTokens: 0, outputTokens: 0 }).usageSource, 'unavailable');
  assert.deepEqual([done({ inputTokens: 10, outputTokens: 0 }).usageSource, done({ inputTokens: 10, outputTokens: 0 }).tokensIn], ['reported', 10]);
});

test('a helper that was cut at the length limit has failed and says so', () => {
  const helper = new ChildProjector({ id: 'h', name: 'Review' });
  helper.consume(event('turn/end', { reason: { kind: 'max-tokens' } }));
  assert.equal(helper.status, 'failed'); assert.match(helper.failure, /length limit/);
});

test('missing cache metadata is distinct from a measured zero and partial coverage never claims a hit rate', () => {
  const parent = new TurnProjector();
  parent.consume(settled({ inputTokens: 8, outputTokens: 2, cacheReadTokens: 0 }));
  assert.equal(finish(parent).cachedTokens, 0);
  parent.consume(settled({ inputTokens: 7, outputTokens: 2 }));
  parent.consume(measured);
  const partial = finish(parent);
  assert.equal(partial.cachedTokens, undefined);
  assert.equal(partial.agentUsage.freshInput, undefined);
  assert.equal(partial.agentUsage.readReports, 2);
  assert.equal(partial.agentUsage.cacheReads, 12);
  assert.equal(partial.agentUsage.reportedTokens, 48);
});

test('helper histories and summary overhead stay out of parent occupancy and decode counts', () => {
  const cp = new ChildProjector({id: 'child', since: 9});
  cp.consume(settled({inputTokens: 999, outputTokens: 99}, 8));
  cp.consume(measured);
  cp.consume(settled(reading));
  cp.consume(event('compaction/start'));
  cp.consume(event('compaction/summary', {usage: reading}));
  assert.equal(cp.agent().tokens, 29);
  assert.equal(cp.usage.requests, 1);
  const parent = new TurnProjector();
  parent.consume(measured);
  parent.consume(settled(reading));
  const result = finish(parent, {children: [{cp}]});
  assert.deepEqual([result.tokensIn, result.tokensOut, result.contextTokens], [26, 3, 29]);
  assert.deepEqual([result.agentUsage.helperTokens, result.agentUsage.summaryTokens, result.agentUsage.compactions], [29, 29, 1]);
  assert.equal(result.agentUsage.reportedTokens, 87);
  assert.equal(finish(parent).agentUsage.reportedTokens, 29, 'reading a snapshot never mutates the parent counters');
});

test('lost and failed attempts contribute only real usage, with no inferred cache hits or speculative retries', () => {
  const parent = new TurnProjector();
  const stream = [{type:'chunk', chunk:measured.frame.chunk}];
  parent.consume(event('assistant/attempt', {turn:1,step:1,stream}));
  assert.equal(finish(parent).agentUsage.retries, undefined);
  parent.consume(event('assistant/message', {turn:1,step:1,usage:reading}));
  parent.consume(event('assistant/attempt', {turn:1,step:2}));
  parent.consume(event('assistant/message', {turn:2,step:2,usage:{inputTokens: NaN, outputTokens:-1}}));
  const done = finish(parent, {recoveryPrompts:1});
  assert.equal(done.agentUsage.requests, 4);
  assert.equal(done.agentUsage.reported, 2);
  assert.equal(done.agentUsage.retries, 2);
  assert.equal(done.agentUsage.reportedTokens, 58);
  assert.equal(done.cachedTokens, undefined);
});

test('first displayed text excludes empty chunks and thinking, measuring from enqueue when known', t => {
  t.mock.timers.enable({apis:['Date'],now:5000});
  const parent = new TurnProjector({startedAt:4000});
  parent.queuedAt = 3500;
  parent.consume(chunk({type:'reasoning-delta',text:'analysis'}));
  parent.consume(chunk({type:'text-delta',text:' '}));
  t.mock.timers.tick(250);
  parent.consume(chunk({type:'text-delta',text:'Answer'}));
  parent.consume(measured);
  parent.consume(settled(reading));
  const done = finish(parent);
  assert.equal(done.ttftMs, 1500);
  assert.equal(done.durationMs, 1750);
  assert.equal(done.agentUsage.firstTextMs, 1750);
});

test('reply telemetry validates counts, stays scoped to a request and copies no private provider strings', () => {
  const parent = new TurnProjector();
  parent.consume(measured);
  parent.consume(settled(reading));
  parent.consume(settled(reading));
  const done = finish(parent);
  done.agentUsage.privateTool = '/my/folder/secret';
  const reply = { role:'assistant', content:'secret', requestId:'r', durationMs:400, ttftMs:5 };
  assert.equal(withReplyStats(reply, {...done,requestId:'other'}), reply);
  const saved = withReplyStats(reply, done);
  assert.equal(saved.agentUsage.requests, 2);
  assert.ok(!JSON.stringify(saved.agentUsage).includes('secret'));
  assert.equal(replyTimeline(saved).writingMs, null, 'extra prefill time must not look like generation time');
  const summary = benchmarkSummary(saved);
  assert.match(summary, /Model requests · 2/);
  assert.doesNotMatch(summary, /secret|my\/folder/);
  assert.equal(withReplyStats(reply, {...done, agentUsage:{requests:3,reported:4}}).agentUsage, undefined);
});

test('a failed file edit cannot produce a successful activity label, including an exact retry', () => {
  const frames = [];
  const group = new ActivityGroups({emit:f=>frames.push(f)});
  const bad = {id:'a',name:'edit',state:'error'};
  group.card(bad);
  group.card(bad);
  assert.equal(frames.at(-1).line,'1 failed');
  group.card({id:'b',name:'read',state:'done'});
  assert.equal(frames.at(-1).line,'Read a file, 1 failed');
  group.card({id:'c',name:'edit',state:'done'});
  group.card({...bad,superseded:true});
  group.end();
  assert.equal(frames.at(-1).line,'Read a file, edited a file');
});

test('on-demand reads present plain labels and a failed range remains visible even after a long success', () => {
  const parent = new TurnProjector();
  const tool = (callId, name, args) => parent.consume(event('tool/call',{callId,name,arguments:JSON.stringify(args)}))[0].tool;
  const lookup = tool('a','find_tools',{query:'helper'});
  assert.deepEqual([lookup.scope,lookup.target,lookup.verb],['read','helper','Checking available tools']);
  const range = tool('b','result_range',{ref:'secret',line:88});
  assert.equal(range.scope,'read');
  assert.equal(range.target,'');
  const batch = tool('c','read_batch',{ranges:[{file_path:'/docs/one.md'},{file_path:'C:\\docs\\two.md'}]});
  assert.equal(batch.target,'one.md, two.md');
  const text = JSON.stringify([{range:1,ok:true,text:'x'.repeat(5000)},{range:2,ok:false,text:'Missing file'}]);
  const result = parent.consume(event('tool/result',{message:{toolCallId:'c',content:[{type:'text',text}]}}))[0].tool;
  assert.equal(result.state,'error');
  assert.match(result.result,/Missing file/);
  assert.equal(result.verb,"Couldn't read all sections");
});
