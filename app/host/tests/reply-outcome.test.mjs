import test from 'node:test';
import assert from 'node:assert/strict';
import { replyOutcome } from '../server/reply-outcome.mjs';
import { agentHistory, conversationHandoff } from '../server/agent/handoff.mjs';

const done = more => replyOutcome({ type: 'done', finishReason: 'stop', ...more }, true, false);

test('the last reply of a goal that rests is whole; every other note of the app says that the reply was cut', () => {
  for (const goalPhase of ['paused', 'blocked', 'missed']) assert.equal(done({ goalPhase, noteReason: 'goal-stuck' }), 'complete', goalPhase);
  assert.equal(done({ goalPhase: 'active', noteReason: 'goal-stuck' }), 'interrupted');
  assert.equal(done({ noteReason: 'goal-stuck' }), 'interrupted');
  assert.equal(done({ goalPhase: 'paused', noteReason: 'repeated-work' }), 'interrupted');
  assert.equal(done({ goalPhase: 'paused', noteReason: 'goal-stuck', cut: true }), 'interrupted');
  assert.equal(done({ goalPhase: 'paused', noteReason: 'goal-stuck', cancelled: true }), 'stopped');
  assert.equal(done({}), 'complete');
});

test('a fresh session reads that a message was stopped, also when the message came with a file', () => {
  const note = '[The person stopped this message. Do not carry it out unless they ask again.]\n', file = 'File: data.csv\na,b\n1,2\n\n', wish = 'Delete every row.';
  const handed = (content, promptOffset, files) => conversationHandoff(agentHistory({
    history: [{ role: 'user', content }, { role: 'assistant', content: 'I began.' }],
    historyHints: { rows: [{ id: '1', files, promptOffset }, { id: '2' }], omitted: 0, interlude: 0 },
  }).history, 'Hello again').prompt;
  const withFile = handed(note + file + wish, note.length + file.length, 1);
  assert.match(withFile, /Do not carry it out unless they ask again\.\]\nDelete every row\./);
  assert.doesNotMatch(withFile, /a,b/, 'the text of the file stays out');
  assert.match(handed(note + wish), /Do not carry it out unless they ask again\.\]\nDelete every row\./);
  assert.doesNotMatch(handed(file + wish, file.length, 1), /stopped this message/);
});
