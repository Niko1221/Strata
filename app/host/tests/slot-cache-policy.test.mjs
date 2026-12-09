// The app's Load asks an Inkling engine with one request slot to park conversations in host RAM (0.2.25, #7620), by the PC's RAM.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { slotCacheMib } from '../server/slot-cache-policy.mjs';

test('one slot gets a budget by RAM: none under 24 GB, 2 GiB from 24, 4 GiB from 48', () => {
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 16 }), 0);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 23.9 }), 0);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 24 }), 2048);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 32 }), 2048);
  assert.equal(slotCacheMib({ parallel: undefined, ramGb: 32 }), 2048, 'no parallel in the run config is one slot');
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 48 }), 4096);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 128 }), 4096);
});

test('two or more slots, or an unknown RAM, get none', () => {
  assert.equal(slotCacheMib({ parallel: 2, ramGb: 64 }), 0);
  assert.equal(slotCacheMib({ parallel: 4, ramGb: 64 }), 0);
  for (const ramGb of [undefined, null, 0, NaN, 'x']) assert.equal(slotCacheMib({ parallel: 1, ramGb }), 0);
  assert.equal(slotCacheMib(), 0);
});

test('a value the person set is kept exactly, 0 included', () => {
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 64, configured: 0 }), 0);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 16, configured: 1024 }), 1024);
  assert.equal(slotCacheMib({ parallel: 2, ramGb: 64, configured: 512 }), 512);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 64, configured: 'junk' }), 0);
  assert.equal(slotCacheMib({ parallel: 1, ramGb: 64, configured: -5 }), 0);
});

test('the Load writes it for an Inkling model after the slots are chosen, and the host reads back what the engine took', () => {
  const source = readFileSync(fileURLToPath(new URL('../server/native-control.mjs', import.meta.url)), 'utf8').replace(/\r\n/g, '\n');
  const apply = source.indexOf('if(parallelChoice){const applied=applyParallel(cfg,parallelChoice)');
  const park = source.indexOf('if(isInkling(cfg)){const mib=slotCacheMib(');
  assert.ok(apply > 0 && park > apply, 'after applyParallel');
  assert.match(source.slice(park, park + 260), /slotCacheMib\(\{parallel:cfg\.parallel,ramGb:snapshot\.hardware\?\.ram_gb,configured:cfg\.slot_cache_mib\}\)/);
  assert.match(source, /instance\.slotCache=Number\(engine\?\.slot_cache_mib\)\|\|0;/, 'the engine\'s own INFO line says whether it parks');
});
