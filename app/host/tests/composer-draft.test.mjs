import test from 'node:test';
import assert from 'node:assert/strict';
import { draftWriter, insertCommand } from '../src/lib/composer-draft.ts';

test('leaving a chat during the debounce preserves the last edit in that chat exactly once', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const saved = [];
  const a = draftWriter(value => saved.push(['a', value]));
  const b = draftWriter(value => saved.push(['b', value]));
  a.write('te');
  a.write('text');
  t.mock.timers.tick(100);
  assert.deepEqual(saved, []);
  a.flush();
  b.write('other');
  a.flush();
  assert.deepEqual(saved, [['a', 'text']]);
  t.mock.timers.tick(250);
  assert.deepEqual(saved, [['a', 'text'], ['b', 'other']]);
});

test('sending or clearing a draft never restores stale text on navigation', t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const saved = [];
  const writer = draftWriter(value => saved.push(value));
  writer.write('old');
  writer.write('');
  writer.flush();
  assert.deepEqual(saved, ['']);
  t.mock.timers.tick(300);
  assert.deepEqual(saved, ['']);
});

test('command completions replace the query but preserve pre-existing messages', () => {
  assert.equal(insertCommand('/research ', '/rese'), '/research ');
  assert.equal(insertCommand('/plan ', '/'), '/plan ');
  assert.equal(insertCommand('/research ', 'Find the forecast\nfor Berlin'), '/research Find the forecast\nfor Berlin');
  assert.equal(insertCommand('/loop 10m ', 'My next step'), '/loop 10m My next step');
});
