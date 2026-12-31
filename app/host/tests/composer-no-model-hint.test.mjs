// Visual walkthrough (GUI-VIS-1117, finding 6): with no model loaded Send was greyed and nothing said why or what to do. A plain line under the box now does.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { hasModelToChat, modelBlocksSend, remoteReadiness, showNoModelHint } from '../src/lib/composer-model.ts';
import { noModelNotice } from '../src/lib/no-model.ts';

const chat = readFileSync(new URL('../src/screens/Chat.tsx', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const HINT = 'No model is loaded. Load one in Models to send this message.';
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he', 'sv'];

const typed = { canChat: false, streaming: false, hasText: true, hasPhotos: false, bareSlash: false, isTimeSkip: false };
test('a disabled local send explains how to load a model for text or attachments, except during commands and live replies', () => {
  for (const change of [{}, { hasText: false, hasPhotos: true }]) {
    assert.equal(showNoModelHint({ ...typed, ...change }), true);
    assert.equal(modelBlocksSend({ ...typed, ...change }), true);
  }
  for (const change of [{ hasText: false }, { bareSlash: true }, { isTimeSkip: true }, { streaming: true }, { canChat: true }])
    assert.equal(showNoModelHint({ ...typed, ...change }), false);
  assert.equal(modelBlocksSend({ ...typed, isTimeSkip: true }), false);
  assert.equal(modelBlocksSend({ ...typed, canChat: true }), false);
  assert.equal(noModelNotice(null, { composer: true }).message, HINT);
  assert.match(chat, /hasPhotos: photos\.length > 0 \|\| attachedFiles\.length > 0/);
  assert.match(chat, /disabled=\{reading \|\| modelBlocksSend\(/);
  assert.match(chat, /noModelNotice\(n, \{ remote, composer: compact \}\)/);
});

test('an explicit API choice is never silently replaced by a ready local model, including before typing or running time-skip', () => {
  const pick = { connectionId: 'original', modelId: 'model' };
  const native = { instances: [{ id: 'local', status: 'ready', phase: 'idle' }] };
  const providers = { connections: [{ id: 'original', models: [{ id: 'model' }] }] };
  for (const [snapshot, loading, expected] of [[null, true, 'checking'], [null, false, 'unknown'], [{ connections: [] }, false, 'missing']]) {
    const remote = remoteReadiness(snapshot, pick, loading);
    assert.equal(remote, expected);
    assert.match(noModelNotice(native, { remote }).message, /API/);
    const canChat = hasModelToChat({ remote: null, remoteSelected: true, nativeReady: true, localLoaded: true });
    const input = { ...typed, canChat, remoteSelected: true, hasText: false };
    assert.equal(showNoModelHint(input), true);
    assert.equal(showNoModelHint({ ...input, streaming: true }), false);
    assert.equal(modelBlocksSend({ ...input, isTimeSkip: true }), true);
  }
  assert.equal(noModelNotice(native, { remote: remoteReadiness(providers, pick, false) }), null);
  assert.equal(noModelNotice(native, { remote: remoteReadiness(null, null, false) }), null);
  assert.match(noModelNotice({ instances: [{ status: 'ready', phase: 'unavailable' }] }).message, /reconnect/);
});

test('the hint exists in all supported languages with no raw slot', () => {
  const en = JSON.parse(readFileSync(new URL('../src/locales/guic-en.json', import.meta.url), 'utf8'));
  const key = Object.keys(en).find(k => en[k] === HINT);
  assert.ok(key, 'the English key');
  for (const l of LANGS) {
    const catalog = JSON.parse(readFileSync(new URL('../src/locales/guic-' + l + '.json', import.meta.url), 'utf8'));
    const text = catalog[key];
    assert.ok(text && text.length > 10, l);
    if (l !== 'en') assert.notEqual(text, HINT, l);
    for (const id of Object.keys(en).filter(id => id.startsWith('chatRecovery'))) {
      assert.ok(catalog[id]?.trim(), l + ' ' + id);
      if (l !== 'en') assert.notEqual(catalog[id], en[id], l + ' ' + id);
      assert.deepEqual(catalog[id].match(/\{\d+\}/g), en[id].match(/\{\d+\}/g), l + ' ' + id);
    }
  }
});
