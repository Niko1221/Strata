/**
 * A refused model load answers 409, never 500.
 *
 * Regression: the RAM-protection refusal of a load ("this load needs more than 26.7 GiB of available system memory,
 * including its staging allowance. Close applications or disable memory mapping, then try again.") escaped the load
 * route, and the request handler's own catch-all answered 500 Internal Server Error. 500 says the server broke; the
 * server had in fact read the machine correctly and said, in plain words, what the person can do. The E2E that
 * reproduced this compared 500 against the 200 it expected.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { loadRefusal } from '../server/load-refusal.mjs';

test('every load refusal is a 409 the person can act on, with the engine own words', () => {
  const ram = loadRefusal(new Error('RAM protection: this load needs more than 26.7 GiB of available system memory, including its staging allowance. Close applications or disable memory mapping, then try again. Context and user settings were not changed.'));
  assert.equal(ram.status, 409);
  assert.match(ram.message, /^RAM protection: this load needs more than 26\.7 GiB/);
  assert.match(ram.message, /Close applications or disable memory mapping/);

  // The other refusals of the same route, so one place covers them all.
  for (const message of ['This model does not fit the selected setup.', 'The model file is missing.', '']) {
    assert.equal(loadRefusal(new Error(message)).status, 409, message);
  }
  assert.equal(loadRefusal(new Error('')).message, '');
});

test('a refusal never claims to be a server error', () => {
  assert.notEqual(loadRefusal(new Error('RAM protection')).status, 500);
});

test('the load route wraps its load so a refusal cannot reach the 500 catch-all', () => {
  const src = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8');
  // The load of /api/models/<id>/load is guarded, and the guard answers with the shared decision.
  assert.match(src, /lib = await models\.load\(id, \{/, 'the load is made inside the guard');
  assert.match(src, /\} catch \(err\) \{ const refusal = loadRefusal\(err\); return error\(res, refusal\.status, refusal\.message\); \}/,
    'a refused load answers 409 with the engine own words');
  assert.match(src, /import \{ loadRefusal \} from '\.\/load-refusal\.mjs'/, 'the shared decision is imported');
});