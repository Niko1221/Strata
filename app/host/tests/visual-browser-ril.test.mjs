import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseRilActions, VISUAL_BROWSER_RIL_TOOL } from '../server/visual-browser-ril.mjs';
import { VISUAL_BROWSER_TOOLS, VISUAL_BROWSER_VERBS, visualToolLabel, executeVisualBrowserTool } from '../server/visual-browser-tools.mjs';

test('parses a FlashCUA-style chain', () => {
  const actions = parseRilActions('«click!e5» «type!e1>"hello world">key!Enter» «press!Escape»');
  assert.deepEqual(actions, [
    { name: 'browser_click', args: { ref: 'e5' } },
    { name: 'browser_type', args: { ref: 'e1', text: 'hello world' } },
    { name: 'browser_press', args: { key: 'Enter' } },
    { name: 'browser_press', args: { key: 'Escape' } },
  ]);
});

test('accepts coordinates, refs, bare snapshot, scroll forms and viewport presets', () => {
  assert.deepEqual(parseRilActions('«click!511,413»'), [{ name: 'browser_click', args: { x: 511, y: 413 } }]);
  assert.deepEqual(parseRilActions('«hover!@e3»'), [{ name: 'browser_hover', args: { ref: 'e3' } }]);
  assert.deepEqual(parseRilActions('«snapshot»'), [{ name: 'browser_snapshot', args: {} }]);
  assert.deepEqual(parseRilActions('«scroll!down»'), [{ name: 'browser_scroll', args: { direction: 'down' } }]);
  assert.deepEqual(parseRilActions('«scroll!down,300»'), [{ name: 'browser_scroll', args: { direction: 'down', amount: 300 } }]);
  assert.deepEqual(parseRilActions('«scroll!down,e4»'), [{ name: 'browser_scroll', args: { direction: 'down', ref: 'e4' } }]);
  assert.deepEqual(parseRilActions('«set_viewport!mobile»'), [{ name: 'browser_set_viewport', args: { preset: 'mobile' } }]);
  assert.deepEqual(parseRilActions('«type!e1»'), [{ name: 'browser_type', args: { ref: 'e1', text: '' } }]);
});

test('unescapes quoted text, including a > inside quotes', () => {
  assert.deepEqual(parseRilActions('«type!e1>"say \\"hi\\" and > ok"»'), [
    { name: 'browser_type', args: { ref: 'e1', text: 'say "hi" and > ok' } },
  ]);
});

test('rejects malformed strings with a numbered message', () => {
  assert.throws(() => parseRilActions('click!e5'), /browser_ril action 1: text outside an action/);
  assert.throws(() => parseRilActions('«click!e5'), /browser_ril action 1: the action is missing its closing »/);
  assert.throws(() => parseRilActions('«click!e5» extra'), /browser_ril action 2: text outside an action/);
  assert.throws(() => parseRilActions('«tap!e5»'), /unknown verb "tap"/);
  assert.throws(() => parseRilActions('«press»'), /expected "verb!target" inside « »/);
  assert.throws(() => parseRilActions('«type!511,413»'), /type needs an element ref/);
  assert.throws(() => parseRilActions('«type!e1>hi»'), /the typed text must be quoted/);
  assert.throws(() => parseRilActions('«type!e1>"hi">Tab»'), /after type only >key!Name chains/);
  assert.throws(() => parseRilActions('«click!e5» «scroll!sideways»'), /browser_ril action 2: scroll direction must be/);
  assert.throws(() => parseRilActions('«set_viewport!huge»'), /viewport preset must be one of/);
  assert.throws(() => parseRilActions('«click!»'), /click target must be a ref/);
});

test('the browser_ril tool is opt-in and absent from the default surface', () => {
  assert.ok(!VISUAL_BROWSER_TOOLS.some(tool => tool.name === 'browser_ril'));
  assert.ok(VISUAL_BROWSER_VERBS.browser_ril);
  assert.equal(VISUAL_BROWSER_RIL_TOOL.parameters.required[0], 'actions');
  assert.equal(visualToolLabel('browser_ril', { actions: '«click!e5»' }).target, '«click!e5»');
});

test('the dispatcher runs each parsed action in order and reports the last result', async () => {
  const calls = [];
  const stub = {
    click(sessionId, args) { calls.push(['click', args]); return { text: 'Clicked e5' }; },
    type(sessionId, args) { calls.push(['type', args]); return { text: 'Typed' }; },
    press(sessionId, args) { calls.push(['press', args]); return { text: 'Pressed Escape' }; },
  };
  const out = await executeVisualBrowserTool(stub, {
    sessionId: 's1',
    name: 'mcp__strata-visual-browser__browser_ril',
    args: { actions: '«click!e5» «type!e1>"hi">key!Escape»' },
    mode: 'manual',
  });
  assert.deepEqual(calls, [
    ['click', { ref: 'e5', x: undefined, y: undefined, mode: 'manual' }],
    ['type', { ref: 'e1', text: 'hi', submit: false, mode: 'manual' }],
    ['press', { key: 'Escape' }],
  ]);
  assert.match(out.text, /1\. browser_click \{"ref":"e5"\}/);
  assert.match(out.text, /3\. browser_press \{"key":"Escape"\}/);
  assert.match(out.text, /Pressed Escape/);
  assert.equal(out.frame, null);
});

test('a failing action inside a RIL chain rejects with its message', async () => {
  const stub = {
    click() { throw new Error('No element with ref e9'); },
  };
  await assert.rejects(
    executeVisualBrowserTool(stub, { sessionId: 's1', name: 'browser_ril', args: { actions: '«click!e9»' } }),
    /No element with ref e9/,
  );
});