// The faster start of the staged Harness (app/desktop/scripts/harness-start.mjs): one slow native call instead of one for each internal Node module.
// The fixture is the exact MIT-licensed node-addon-require-builtin 0.1.9 lib/index.js. Its own code runs here; the native part is a stand-in that counts.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { HARNESS_START_PATCHES as patches, patchedStartSource } from '../../desktop/scripts/harness-start.mjs';

const original = readFileSync(new URL('./fixtures/node-addon-require-builtin-0.1.9-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const sha256 = data => createHash('sha256').update(data).digest('hex');

/** The module with a native part that knows two internal modules; `realm`: what this Node gives as its module list (an error: it has none). */
function load(source, realm) {
  const native = [], module = { exports: {} };
  const api = { isAllowedInternalId: id => id.startsWith('internal/') && id !== 'internal/closed', getBindingInfo: () => 'info',
    requireBuiltin(id) { native.push(id); if (id === 'internal/bootstrap/realm') { if (realm instanceof Error) throw realm; return realm; } if (!api.isAllowedInternalId(id)) throw Error('not allowed: ' + id); return 'native ' + id; } };
  new Function('module', 'exports', 'require', '__dirname', source)(module, module.exports, name => name === 'node:path' ? { default: { resolve: () => '/x' }, __esModule: true } : { createEntryApi: () => api }, '/x/lib');
  return { ...module.exports, native };
}
const LIST = { require: id => 'list ' + id }, IDS = Array.from({ length: 11 }, (_, i) => 'internal/m' + i);

test('the internal Node modules cost one native call for each (shipped), or one for all (patched)', () => {
  assert.equal(sha256(original), patches[0].beforeSha256, 'the fixture is the pinned file');
  const shipped = load(original, LIST), patched = load(patchedStartSource(original, 0), LIST);
  for (const id of IDS) { assert.equal(shipped.requireBuiltin(id), 'native ' + id); assert.equal(patched.requireBuiltin(id), 'list ' + id); }
  assert.equal(shipped.native.length, 11, 'the bug'); assert.deepEqual(patched.native, ['internal/bootstrap/realm']);
});

test('patched: a name that is not allowed is still refused, and a Node without that list works as before', () => {
  const source = patchedStartSource(original, 0);
  assert.throws(() => load(source, LIST).requireBuiltin('internal/closed'), /not allowed/);
  for (const realm of [Error('No such module'), undefined, {}]) { const m = load(source, realm); for (const id of IDS) assert.equal(m.requireBuiltin(id), 'native ' + id); assert.equal(m.native.length, 12); }
});

test('the staged Harness holds the three corrections of the start', { skip: !process.env.STRATA_HARNESS_DIR && 'STRATA_HARNESS_DIR is not set to a built Harness' }, () => {
  const pin = JSON.parse(readFileSync(new URL('../../desktop/harness-pin.json', import.meta.url), 'utf8'));
  for (const { id, file } of patches) assert.equal(sha256(readFileSync(join(process.env.STRATA_HARNESS_DIR, file))), pin.patches.find(p => p.id === id).afterSha256, id);
});
