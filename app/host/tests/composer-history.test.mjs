import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';

const source = await readFile(new URL('../src/lib/composer-history.ts', import.meta.url), 'utf8');
const { code } = await transform(source, { loader: 'ts', format: 'esm' });
const { handleLinuxComposerHistory } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

function dispatch(key, { linuxDesktop = true, available = true, ...modifiers } = {}) {
  const calls = [];
  const event = {
    key, ctrlKey: true, shiftKey: false, altKey: false, metaKey: false, defaultPrevented: false,
    preventDefault() { calls.push('preventDefault'); },
    ...modifiers,
  };
  const editor = {
    execCommand(command) {
      calls.push(command);
      if (available === 'throws')
        throw new DOMException('Unavailable');
      return available;
    },
  };
  const handled = handleLinuxComposerHistory(event, linuxDesktop, editor);
  return { handled, calls };
}

test('Linux desktop composer executes undo and both redo bindings once', () => {
  for (const [key, modifiers, command] of [
    ['z', {}, 'undo'],
    ['Z', {}, 'undo'],
    ['Z', { shiftKey: true }, 'redo'],
    ['y', {}, 'redo'],
  ]) {
    assert.deepEqual(dispatch(key, modifiers), { handled: true, calls: [command, 'preventDefault'] });
  }
});

test('other platforms, unrelated chords and already handled keys keep their own behavior', () => {
  for (const [key, options] of [
    ['z', { linuxDesktop: false }], ['z', { defaultPrevented: true }],
    ['z', { ctrlKey: false }], ['z', { altKey: true }], ['z', { metaKey: true }],
    ['y', { shiftKey: true }], ['Enter', {}],
  ]) {
    assert.deepEqual(dispatch(key, options), { handled: false, calls: [] });
  }
});

test('an unavailable history command leaves the keyboard event alone', () => {
  for (const available of [false, 'throws']) {
    assert.deepEqual(dispatch('z', { available }), { handled: false, calls: ['undo'] });
  }
});
