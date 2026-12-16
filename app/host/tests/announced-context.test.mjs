// The app reads the context the engine announces (0.2.25, reproc proposal 3). An engine can start with less than the Load asked for (Inkling-2-Mini
// sizes the context to what the card holds when K/V may not spill to host RAM: 131072 -> 256 on a 12 GB card); serve then refuses every prompt that does
// not fit. The agent's window and the compaction limit have to follow the announced number, or the Harness believes 128K, never compacts, and every
// request is a 400.
import test from 'node:test';
import assert from 'node:assert/strict';
import { announcedContext, effectiveContext, announcedContextNote, modelContextMax } from '../server/announced-context.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { compactionThreshold, localOutputBudget } from '../server/agent/profile.mjs';

test('the announced context is read from the names serve and other servers use', () => {
  assert.equal(announcedContext({ data: [{ context_length: 6656 }] }), 6656);
  assert.equal(announcedContext({ data: [{ max_model_len: 256 }] }), 256);
  assert.equal(announcedContext({ data: [{ meta: { n_ctx: 32768 } }] }), 32768);
  assert.equal(announcedContext({ data: [{ limit: { context: 8192 } }] }), 8192);
  assert.equal(announcedContext({ context_length: 4096 }), 4096, 'a single model object');
  for (const none of [null, undefined, {}, { data: [] }, { data: [{ context_length: 0 }] }, { data: [{ context_length: 'x' }] }]) assert.equal(announcedContext(none), 0);
});

test('the window is the smaller of what was asked for and what is announced, never more than asked', () => {
  assert.equal(effectiveContext(131072, 256), 256);
  assert.equal(effectiveContext(32768, 6656), 6656);
  assert.equal(effectiveContext(32768, 32768), 32768);
  assert.equal(effectiveContext(32768, 65536), 32768, 'a server that serves more than asked does not raise the window');
  assert.equal(effectiveContext(32768, 0), 32768, 'nothing announced: what was asked for');
  assert.equal(effectiveContext(0, 4096), 4096);
  assert.equal(effectiveContext(0, 0), 0);
});

test('the note says both numbers only when the server serves less', () => {
  assert.match(announcedContextNote(131072, 256), /256 tokens, not the 131,072 asked for/);
  assert.equal(announcedContextNote(32768, 32768), '');
  assert.equal(announcedContextNote(32768, 65536), '');
  assert.equal(announcedContextNote(32768, 0), '');
});

test('a provider row context is read from the fields servers actually send', () => {
  assert.equal(modelContextMax({ id: 'qwen4-35b-a3b', meta: { n_ctx: 1048576 } }), 1048576);
  assert.equal(modelContextMax({ context_length: 32768, meta: { n_ctx: 1048576 } }), 32768, 'an explicit context_length wins over meta');
  assert.equal(modelContextMax({ limit: { context: 8192 } }), 8192);
  assert.equal(modelContextMax({}), null);
  assert.equal(modelContextMax(null), null);
  assert.equal(modelContextMax({ max_model_len: 111, max_context_length: 222 }), 111, 'max_model_len wins over max_context_length (announcedContext order)');
  assert.equal(modelContextMax({ contextMax: 333, context_length: 444 }), 333, 'an explicitly saved contextMax wins');
  assert.equal(modelContextMax({ context_length: 0, meta: { n_ctx: 555 } }), 555, 'zero falls through to the next field');
  assert.equal(modelContextMax({ context_length: true, meta: { n_ctx: 2048 } }), 2048, 'booleans are not numbers');
  assert.equal(modelContextMax({ context_length: '4096' }), 4096, 'numeric strings are accepted');
  assert.equal(modelContextMax({ context_length: [4096] }), null, 'arrays are not numbers');
});

test('a Load whose engine announces less keeps the smaller window, the asked-for one and the note', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    f.setAnnouncedContext(6656);
    const job = f.control.operation('load', { model: 'iq2_xs', gpus: [0] });
    const done = await finishJob(f.control, job.id);
    assert.equal(done.state, 'done', done.error);
    const instance = f.control.resolveInstance(done.result.instanceId);
    assert.equal(instance.context, 6656);
    assert.equal(instance.askedContext, 32768);
    assert.match(String(done.details), /6,656 tokens, not the 32,768 asked for/);
  } finally { await f.cleanup(); }
});

test('a Load whose engine announces what was asked for, or nothing, is left as it was', async () => {
  for (const announced of [null, 32768, 65536]) {
    const f = nativeFixture();
    try {
      await f.control.refresh(true);
      f.setAnnouncedContext(announced);
      const done = await finishJob(f.control, f.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id);
      assert.equal(done.state, 'done', done.error);
      const instance = f.control.resolveInstance(done.result.instanceId);
      assert.equal(instance.context, 32768, `announced ${announced}`);
      assert.equal(instance.askedContext, undefined);
      assert.doesNotMatch(String(done.details ?? ''), /asked for/);
    } finally { await f.cleanup(); }
  }
});

test('with the announced window the compaction limit is the small window\'s, not the asked-for one\'s', () => {
  assert.equal(compactionThreshold(131072, localOutputBudget(131072)), 86016);
  assert.equal(compactionThreshold(6656, localOutputBudget(6656)), compactionThreshold(6656, 4096));
  assert.ok(compactionThreshold(6656, localOutputBudget(6656)) < 5000);
});
