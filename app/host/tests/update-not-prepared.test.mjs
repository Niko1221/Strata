// An update that cannot be prepared: the reply that ends in its pause is finished when the pause is lifted.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { rig, skip, wait, words, until } from './helpers/goals-rig.mjs';

test('the update cannot be prepared and a reply ends meanwhile: it is finished when the pause is lifted', { skip, timeout: 55_000 }, async t => {
  const r = await rig(t, { stallMs: 8000 }), id = 'n3';
  const run = r.say(id, 'SCRIPT:slow 120'); await until(() => /w20 /.test(words(run.out)), 'words');
  const session = r.bridge.sessionOf(id), preparing = r.bridge.prepareForUpdate();
  // A folder in the place of the first record: the preparation fails before it stops anything.
  const root = join(r.dir, 'agent', 'update-checkpoints'); mkdirSync(join(root, readdirSync(root)[0], 'before.json'));
  await assert.rejects(preparing);
  await until(() => /w119 /.test(words(run.out)), 'the whole reply'); await wait(1000);
  await r.bridge.resumeAfterUpdate(); const from = Date.now(); await run.done;
  t.diagnostic(`ended ${Date.now() - from} ms after the pause`);
  assert.equal(run.out.at(-1).type, 'done'); assert.ok(Date.now() - from < 3000);
  assert.equal(r.bridge.sessionOf(id), session, 'the session is kept');
});
