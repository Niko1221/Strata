// Two branches once gave the key et50 to different sentences. The catalogs are looked up by the English text, so a language whose et50 belongs to
// the other sentence would show it in the wrong place. Each key means the same sentence in all ten languages.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const LANGUAGES = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
const read = file => JSON.parse(readFileSync(join(dir, file), 'utf8'));

test('et50 is "Family default" and et96 the sentence about an unknown engine, in every language', () => {
  const en = read('engine-en.json');
  assert.equal(en.et50, 'Family default');
  assert.match(en.et96, /^Strata didn’t recognise an engine for this computer\./);
  for (const l of LANGUAGES.slice(1)) {
    const c = read(`engine-${l}.json`);
    assert.ok(c.et50 && c.et50 !== en.et50 && c.et50.length < 40, `${l}: et50 is the short label: ${c.et50}`);
    assert.ok(c.et96 && c.et96 !== en.et96 && c.et96.length > 40, `${l}: et96 is the sentence: ${c.et96}`);
  }
});

test('no key stands for two sentences, and every language has the keys of the English catalog', () => {
  const groups = new Map();
  for (const file of readdirSync(dir)) {
    const m = /^(?:(.+)-)?([a-z]{2})\.json$/.exec(file);
    if (!m || !LANGUAGES.includes(m[2])) continue;
    const name = m[1] ?? '';
    groups.set(name, { ...groups.get(name), [m[2]]: read(file) });
  }
  const owner = new Map();
  for (const [name, by] of groups) {
    if (!by.en) continue;
    for (const [key, text] of Object.entries(by.en)) {
      const other = owner.get(key);
      assert.ok(!other || other.text === text, `${key} is "${other?.text}" in ${other?.name || 'en'} and "${text}" in ${name || 'en'}`);
      owner.set(key, { text, name });
      for (const l of LANGUAGES) if (by[l]) assert.ok(typeof by[l][key] === 'string', `${name || 'main'} ${l}: ${key} is missing`);
    }
  }
});
