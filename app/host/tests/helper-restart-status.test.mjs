/**
 * A helper that finished (it paused at a checkpoint) and is resumed must show as working again, even when its new turn
 * reaches the page as streamed text before any turn/start the row saw (#7456: "0/4" and "PAUSED at ..." while it ran).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { ChildProjector } from '../server/agent/children.mjs';

const ev = (type, data = {}, seq) => ({ type: 'event', event: { seq, time: 1000 * seq, type, data } });
const text = t => ({ type: 'assistant-stream', frame: { type: 'chunk', chunk: { type: 'text-delta', text: t } } });

test('a paused helper that streams again after its checkpoint is working, not completed', () => {
  const cp = new ChildProjector({ id: 'h1', name: 'Meetup helper', task: 'Process the batch' });
  cp.consume(ev('turn/start', {}, 1));
  cp.consume(ev('assistant/message', { message: { content: [{ type: 'text', text: 'PAUSED at Meetup checkpoint' }] } }, 2));
  cp.consume(ev('turn/end', { reason: { kind: 'completed' } }, 3));
  assert.equal(cp.agent().status, 'completed');

  // Resumed: its new turn's text arrives, and no turn/start reaches this row.
  cp.consume(text('Processing rows 1-400'));
  assert.equal(cp.agent().status, 'working', 'a resumed helper that streams is working');
  assert.notEqual(cp.agent().description, 'PAUSED at Meetup checkpoint');
});

test('a resumed helper that streamed without a turn/start still ends as completed when its turn ends', () => {
  const cp = new ChildProjector({ id: 'h2', name: 'Meetup helper', task: 'Process the batch' });
  cp.consume(ev('turn/start', {}, 1));
  cp.consume(ev('turn/end', { reason: { kind: 'completed' } }, 2));
  cp.consume(text('Processing rows 1-400'));
  cp.consume(ev('turn/end', { reason: { kind: 'completed' } }, 3));
  assert.equal(cp.agent().status, 'completed');
});
