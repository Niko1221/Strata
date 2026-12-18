// Per-chat reply width: the toolbar button cycles Comfortable -> Wide -> Full width for one chat, and the toggle turns every chat back to the global Reply width.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { transform } from 'esbuild';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const load = async name => {
  const { code } = await transform(src(name), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
};
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];

test('effectiveReplyWidth: the chat value wins while the toggle is on; otherwise the sanitized global width applies', async () => {
  const { effectiveReplyWidth } = await load('lib/reply-width.ts');
  assert.equal(effectiveReplyWidth('comfortable', 'wide', true), 'wide');
  assert.equal(effectiveReplyWidth('full', 'comfortable', true), 'comfortable');
  for (const bad of [undefined, null, '', 'huge', 3, {}, 'WIDE']) {
    assert.equal(effectiveReplyWidth('wide', bad, true), 'wide', `invalid chat value ${String(bad)} falls back`);
  }
  assert.equal(effectiveReplyWidth('full', 'wide', false), 'full', 'toggle off ignores the chat value');
  assert.equal(effectiveReplyWidth('wide', 'full', false), 'wide');
  assert.equal(effectiveReplyWidth('nope', 'wide', false), 'comfortable', 'an invalid global width is sanitized');
  assert.equal(effectiveReplyWidth('nope', null, true), 'comfortable');
  assert.equal(effectiveReplyWidth('nope', 'wide', true), 'wide', 'a valid chat value survives an invalid global');
});

test('nextReplyWidth cycles comfortable -> wide -> full -> comfortable', async () => {
  const { nextReplyWidth } = await load('lib/reply-width.ts');
  assert.equal(nextReplyWidth('comfortable'), 'wide');
  assert.equal(nextReplyWidth('wide'), 'full');
  assert.equal(nextReplyWidth('full'), 'comfortable');
});

test('replyWidthLabel maps the three widths to their English source labels', async () => {
  const { replyWidthLabel } = await load('lib/reply-width.ts');
  assert.equal(replyWidthLabel('comfortable'), 'Comfortable');
  assert.equal(replyWidthLabel('wide'), 'Wide');
  assert.equal(replyWidthLabel('full'), 'Full width');
});

test('the store keeps replyWidthToggle, saves it, and applies the active chat width to the page root', () => {
  const s = src('lib/store.ts');
  assert.match(s, /replyWidthToggle: true,\n/, 'the toggle defaults on');
  assert.match(s, /replyWidthToggle: parsed\.replyWidthToggle !== false,/, 'a missing or damaged saved value defaults on');
  assert.match(s, /replyWidthToggle: prefs\.replyWidthToggle,/, 'loaded into the state');
  assert.match(s, /replyWidthToggle: state\.replyWidthToggle,\n/, 'saved with the prefs');
  assert.match(s, /replyWidthToggle: PREFS_DEFAULTS\.replyWidthToggle,/, 'Reset appearance puts it back');
  assert.match(s, /export function setReplyWidthToggle\(replyWidthToggle: boolean\) \{\n  set\(\{ replyWidthToggle \}\);\n  savePrefs\(\);/);
  assert.match(s, /export function setChatReplyWidth\(id: string, width: ReplyWidth\) \{\n  patchSession\(id, s => \(\{ \.\.\.s, preferences: \{ \.\.\.s\.preferences, replyWidth: validReplyWidth\(width\) \} \}\), false\);/);
  assert.match(s, /function activeReplyWidth\(\) \{[\s\S]*?effectiveReplyWidth\(state\.replyWidth, chat\?\.preferences\?\.replyWidth, state\.replyWidthToggle\)/);
  assert.match(s, /function applyMeasure\(\) \{\n  if \(typeof document === 'undefined'\) return;\n  document\.documentElement\.dataset\.measure = activeReplyWidth\(\);/);
  assert.match(s, /if \('sessions' in next \|\| 'activeSession' in next \|\| 'replyWidth' in next \|\| 'replyWidthToggle' in next\) applyMeasure\(\);/);
  assert.match(s, /applyPrefs\(\) \{[\s\S]*?\n  applyMeasure\(\);/);
});

test('Settings > Reading & focus has the Show reply width in chats toggle row', () => {
  const settings = src('screens/Settings.tsx');
  assert.ok(settings.includes("{ section: 'Reading & focus', label: 'Show reply width in chats', hint: 'Shows a button in the chat toolbar that changes how wide an answer is, for that chat only. Leave it off to follow the Reply width setting.'"));
  assert.ok(settings.includes('aria-label={tr("Show reply width in chats")} onClick={() => setReplyWidthToggle(!prefs.replyWidthToggle)}'));
});

test('the chat toolbar wires the width button only when sessionId && replyWidthToggle', () => {
  const toolbar = src('components/ChatToolbar.tsx');
  assert.ok(toolbar.includes('const replyWidthToggle = useStore(s => s.replyWidthToggle);'));
  assert.ok(toolbar.includes('const globalReplyWidth = useStore(s => s.replyWidth);'));
  assert.ok(toolbar.includes('const widthNow = effectiveReplyWidth(globalReplyWidth, session?.preferences?.replyWidth, replyWidthToggle);'));
  assert.ok(toolbar.includes('const widthNext = nextReplyWidth(widthNow);'));
  assert.ok(toolbar.includes('const widthTitle = tr("Reply width: {0}. Switch to {1}.", [tr(replyWidthLabel(widthNow)), tr(replyWidthLabel(widthNext))]);'));
  assert.ok(toolbar.includes('sessionId && replyWidthToggle'));
  assert.ok(toolbar.includes('onClick={() => setChatReplyWidth(sessionId, widthNext)}'));
  assert.ok(toolbar.includes('className="st-btn st-btn--icon chat-width-toggle"'));
});

test('the three new catalog keys are in all ten base catalogs in the same order and placeholders', () => {
  const ids = ['s9230', 's9231', 's9232'];
  const catalogs = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  const slots = text => [...text.matchAll(/\{\d+\}/g)].map(match => match[0]).sort();
  // Phase 3 appended s9233/s9234 after these three, so they are no longer the last keys; verify they exist and stay consecutive instead.
  assert.equal(catalogs.en.s9230, 'Show reply width in chats');
  assert.equal(catalogs.en.s9232, 'Reply width: {0}. Switch to {1}.');
  for (const l of LANGS) {
    const keys = Object.keys(catalogs[l]);
    const pos = ids.map(id => keys.indexOf(id));
    assert.ok(pos.every(p => p >= 0), `${l}: the three reply-width keys exist`);
    assert.equal(pos[1] - pos[0], 1, `${l}: s9230 and s9231 are adjacent`);
    assert.equal(pos[2] - pos[1], 1, `${l}: s9231 and s9232 are adjacent`);
    for (const id of ids) {
      assert.ok(typeof catalogs[l][id] === 'string' && catalogs[l][id].trim(), `${l}: ${id}`);
      assert.deepEqual(slots(catalogs[l][id]), slots(catalogs.en[id]), `${l}: ${id} placeholders`);
    }
  }
});
