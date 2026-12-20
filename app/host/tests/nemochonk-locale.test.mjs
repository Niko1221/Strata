// 0.2.35 NemoChonk-Nano-95B-A7B: the two sentences the host writes for it are in all ten languages, say the same thing the code says in English, and carry no speed figure.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const root = join(import.meta.dirname, '..');
const dir = join(root, 'src', 'locales');
const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
const src = path => readFileSync(join(root, path), 'utf8');

test('nc01 (the Effort by default hint) and nc02 (the DMTP5 hint) are the sentences of the code, translated in all nine other languages', () => {
  assert.ok(src('server/native-settings.mjs').includes(`hint:'${catalogs.en.nc01}'`), 'nc01 is the hint of the nemo_effort field, word for word');
  assert.ok(src('server/native-control.mjs').includes(`{ling_mtp:'${catalogs.en.nc02}',vram_reserve_mib:'${catalogs.en.nc06}'}`), 'nc02 is the DMTP5 hint of the settings, word for word');
  for (const l of langs.slice(1)) for (const k of ['nc01', 'nc02']) {
    assert.ok(typeof catalogs[l][k] === 'string' && catalogs[l][k].length > 20, `${l} ${k}`);
    assert.notEqual(catalogs[l][k], catalogs.en[k], `${l} ${k} is translated`);
    assert.ok(catalogs[l][k].includes('NemoChonk-Nano-95B-A7B'), `${l} ${k} keeps the model name`);
  }
  for (const l of langs) assert.ok(!/tok\/s|tokens? per second/i.test(catalogs[l].nc01 + catalogs[l].nc02), `${l}: no speed figure`);
});
