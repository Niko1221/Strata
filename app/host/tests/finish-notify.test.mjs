// A desktop notification when work finishes and Strata is in the background (opt-in, off by default), so the person can step away.
// The "needs me" popups already exist; this adds the finished one. finishNotice and the gating are tested directly; the store wiring and
// the page are checked by reading the source.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const loadBundled = async name => {
  const { build } = await import('esbuild');
  const out = await build({ entryPoints: [fileURLToPath(new URL(`../src/${name}`, import.meta.url))], bundle: true, format: 'esm', write: false });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
};
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];

test('finishNotice says the work is finished and where to see it', async () => {
  const { finishNotice } = await loadBundled('lib/attention.ts');
  assert.deepEqual(finishNotice(), { title: 'Strata finished its work', body: 'Open Strata to see the result.' });
});

test('workFinishedNotice stays quiet when off or when the window is in front, and shows one otherwise', async () => {
  const { workFinishedNotice } = await loadBundled('lib/attention.ts');
  assert.equal(await workFinishedNotice(false, false), false, 'off: nothing shown');
  assert.equal(await workFinishedNotice(true, true), false, 'window in front: nothing shown');
  // On and not in front: it shows a notification. The page notification is mocked so the attempt can be observed.
  const shown = [];
  globalThis.Notification = class { constructor(title, opts) { shown.push({ title, opts }); } static permission = 'granted'; };
  const fired = await workFinishedNotice(true, false);
  assert.equal(fired, true, 'it showed a notification');
  assert.equal(shown.length, 1, 'exactly one notification');
  assert.equal(shown[0].title, 'Strata finished its work');
});

test('the store carries finishNotify through every preference path and calls it at both finished moments', () => {
  const store = src('lib/store.ts');
  assert.ok(store.includes("import { approvalNeeded, questionAsked, workFinished, workFinishedNotice } from './attention';"), 'the notice is imported');
  assert.match(store, /finishNotify: boolean;/, 'the state and prefs types carry it');
  assert.match(store, /finishNotify: false,/, 'it defaults to off');
  assert.match(store, /finishNotify: parsed\.finishNotify === true,/, 'it is read from saved preferences');
  assert.match(store, /finishNotify: prefs\.finishNotify,/, 'it is written back');
  assert.match(store, /finishNotify: state\.finishNotify,/, 'it is carried in the preference snapshot');
  assert.match(store, /export function setFinishNotify\(finishNotify: boolean\)/, 'there is a setter');
  // Both finished moments raise it: the chat answer and the scheduled task.
  const calls = store.match(/workFinishedNotice\(state\.finishNotify\)/g) ?? [];
  assert.equal(calls.length, 2, 'the chat-answer done and the task done both notify');
});

test('the page: Settings has the row and the component offers the switch', () => {
  const settings = src('screens/Settings.tsx');
  assert.ok(settings.includes("{ section: 'General', label: 'Notify me when work finishes'"), 'the row is in General');
  assert.ok(settings.includes('control: <FinishNotifySetting />'));
  const comp = src('components/ShellSettings.tsx');
  assert.ok(comp.includes('export function FinishNotifySetting()'), 'the component exists');
  assert.ok(comp.includes('setFinishNotify(!on)'), 'it toggles the setting');
  assert.ok(comp.includes('askNotificationPermission()'), 'it asks for the page permission on first use');
});

test('the texts are in the catalog in all ten languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  assert.equal(cat.en.s9241, 'Notify me when work finishes');
  assert.equal(cat.en.s9243, 'Strata finished its work');
  assert.equal(cat.en.s9244, 'Open Strata to see the result.');
  for (const l of LANGS) for (const id of ['s9241', 's9242', 's9243', 's9244']) assert.ok(typeof cat[l][id] === 'string' && cat[l][id].trim(), `${l}: ${id}`);
  const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/u;
  for (const id of ['s9241', 's9242', 's9243', 's9244']) {
    assert.equal(cat.fr[id].includes("'"), false, `French ${id}: straight apostrophe`);
    assert.equal(PLAIN.test(cat.fr[id]), false, `French ${id}: spacing`);
  }
});