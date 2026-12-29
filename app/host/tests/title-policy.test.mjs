// The auto title is not asked of a model loaded with one slot (0.2.25, reproc proposal 1b): on an Inkling-2-Mini engine that 24-token request replaces the
// chat in the only slot, and the next agent step reads the whole prompt again (12 GB RTX 3060: 0 of 11,151 cached, 29 s, against 1.9 s).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { skipAutoTitle } from '../server/title-policy.mjs';

const inkling = parallel => ({ arch: 'inkling2_loop', parallel, port: 1 });

test('one slot of an Inkling engine keeps the provisional title', () => {
  assert.equal(skipAutoTitle(inkling(1), {}), true);
  assert.equal(skipAutoTitle(inkling(undefined), {}), true);
  assert.equal(skipAutoTitle(inkling(0), {}), true);
});

test('two or more slots ask for the title (serve gives it a slot of its own)', () => {
  assert.equal(skipAutoTitle(inkling(2), {}), false);
  assert.equal(skipAutoTitle(inkling(4), {}), false);
});

test('one slot that parks conversations in host RAM asks for the title: it costs no re-read (#7620)', () => {
  assert.equal(skipAutoTitle({ ...inkling(1), slotCache: 2048 }, {}), false);
  assert.equal(skipAutoTitle({ ...inkling(undefined), slotCache: 1 }, {}), false);
  assert.equal(skipAutoTitle({ ...inkling(1), slotCache: 0 }, {}), true, 'an engine that does not park (an older one) keeps the provisional title');
  assert.equal(skipAutoTitle({ ...inkling(1), slotCache: undefined }, {}), true);
});

test('other engines and API models are not touched', () => {
  assert.equal(skipAutoTitle({ arch: 'hy4flash', parallel: 1 }, {}), false);
  assert.equal(skipAutoTitle({ arch: null, parallel: 1 }, {}), false);
  assert.equal(skipAutoTitle(null, {}), false);
  assert.equal(skipAutoTitle(undefined, {}), false);
});

test('STRATA_TITLE_ONE_SLOT=on asks for the title anyway', () => {
  assert.equal(skipAutoTitle(inkling(1), { STRATA_TITLE_ONE_SLOT: 'on' }), false);
  assert.equal(skipAutoTitle(inkling(1), { STRATA_TITLE_ONE_SLOT: 'ON' }), false);
  assert.equal(skipAutoTitle(inkling(1), { STRATA_TITLE_ONE_SLOT: 'off' }), true);
});

test('the title route answers null before it sends the request, so the page keeps the first words of the message', () => {
  const source = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8').replace(/\r\n/g, '\n');
  const route = source.slice(source.indexOf("is('POST', '/api/chat/title')"), source.indexOf("remoteModel?.connectionId", source.indexOf("is('POST', '/api/chat/title')")));
  const skip = route.indexOf('skipAutoTitle(instance)');
  const send = route.indexOf('/v1/chat/completions');
  assert.ok(skip > 0 && send > skip, 'the check comes before the request');
  assert.match(route, /skipAutoTitle\(instance\)\) return send\(\{ title: null \}\)/);
});
