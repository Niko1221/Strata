import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';

const bundle = async entry => { const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: process.cwd() }, bundle: true, write: false, format: 'esm', platform: 'node' }); return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`); };

test('#7670: Linux desktops start with the glass blur off; Windows, macOS and a person\'s own choice are not touched', async () => {
  const { isLinuxDesktop, effectiveTransparency, TRANSPARENCY_CHOSEN_KEY } = await bundle('./src/lib/linux-glass');
  assert.equal(isLinuxDesktop('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15'), true);
  assert.equal(isLinuxDesktop('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36'), false);
  assert.equal(isLinuxDesktop('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15'), false);
  assert.equal(isLinuxDesktop('Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36'), false);
  assert.equal(isLinuxDesktop(undefined), false);
  assert.equal(effectiveTransparency('translucent', true, false), 'opaque', 'Linux, nothing chosen');
  assert.equal(effectiveTransparency('translucent', true, true), 'translucent', 'Linux, the person chose Translucent');
  assert.equal(effectiveTransparency('opaque', true, true), 'opaque');
  assert.equal(effectiveTransparency('translucent', false, false), 'translucent', 'Windows and macOS keep the glass');
  assert.equal(effectiveTransparency('opaque', false, false), 'opaque');
  assert.equal(TRANSPARENCY_CHOSEN_KEY, 'strata.transparency.chosen');
});

test('#7670: the saved preference goes through it on load, a choice in Settings is remembered, and a reset forgets it', async () => {
  const store = await readFile(new URL('../src/lib/store.ts', import.meta.url), 'utf8');
  assert.match(store, /transparency: linuxTransparency\(parsed\.transparency === 'opaque' \? 'opaque' : 'translucent'\)/);
  assert.match(store, /transparency: linuxTransparency\(PREFS_DEFAULTS\.transparency\)/);
  assert.match(store, /localStorage\.setItem\(TRANSPARENCY_CHOSEN_KEY, '1'\)/);
  assert.match(store, /localStorage\.removeItem\(TRANSPARENCY_CHOSEN_KEY\)/);
});
