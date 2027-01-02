import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { clampDictationPos, DICTATION_POS_KEY, loadDictationPos, saveDictationPos } from '../src/lib/dictation-pos.ts';

function memoryStorage() {
  const map = new Map();
  return {
    getItem: k => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: k => { map.delete(k); },
  };
}

test('G-35 (#12061): clampDictationPos keeps overlay inside viewport bounds', () => {
  const vp = { width: 1280, height: 800 };
  const box = { width: 320, height: 180 };
  assert.deepEqual(clampDictationPos({ x: 1200, y: 760 }, vp, box), { x: 948, y: 608 });
  assert.deepEqual(clampDictationPos({ x: -40, y: -20 }, vp, box), { x: 12, y: 12 });
  assert.deepEqual(clampDictationPos({ x: 400.4, y: 200.6 }, vp, box), { x: 400, y: 201 });
});

test('G-35 (#12061): dictation position persists cleanly and recovers from corrupt storage', () => {
  const storage = memoryStorage();
  assert.equal(loadDictationPos(storage), null);

  saveDictationPos({ x: 900.2, y: 120.7 }, storage);
  assert.deepEqual(loadDictationPos(storage), { x: 900, y: 121 });

  // Reset removes stored coordinates
  saveDictationPos(null, storage);
  assert.equal(loadDictationPos(storage), null);

  // Corrupt or NaN JSON never throws
  storage.setItem(DICTATION_POS_KEY, '{bad-json');
  assert.equal(loadDictationPos(storage), null);
  storage.setItem(DICTATION_POS_KEY, JSON.stringify({ x: 'nope', y: 10 }));
  assert.equal(loadDictationPos(storage), null);
});

test('G-35 (#12061): DictationControl wires pointer drag, double-click reset, Esc, and one-click Close button', () => {
  const src = readFileSync(new URL('../src/components/DictationControl.tsx', import.meta.url), 'utf8');
  assert.match(src, /onPointerDown=\{onHeadPointerDown\}/);
  assert.match(src, /onDoubleClick=\{resetPosition\}/);
  assert.match(src, /closest\('button, a, input'\)/);
  assert.match(src, /title=\{tr\("Close dictation"\)\} onClick=\{close\}/);
  assert.match(src, /event\.key === 'Escape'/);
});
