import { catalogSource, families as manifest } from '../scripts/catalogs.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';

const locales = new URL('../src/locales/', import.meta.url);
const lib = new URL('../src/lib/', import.meta.url);
const files = readdirSync(locales);
const families = [...new Set(files.map(f => /^(.+)-en\.json$/.exec(f)?.[1]).filter(Boolean))];
const langs = files.filter(f => /^[a-z]{2}\.json$/.test(f)).map(f => f.slice(0, 2));

test('every dictionary family appears once in the shared manifest', () => {
  assert.ok(families.length >= 15);
  assert.deepEqual(manifest.slice(1).sort(), families.sort());
});

test('the texts have one source, the JSON files: no script carries an old list that would write over them', () => {
  const scripts = new URL('../scripts/', import.meta.url), writes = /\bwriteFile(?:Sync)?\(|\.write_text\(|\bopen\([^)]*["']w/;
  const text = f => readFileSync(new URL(f, scripts), 'utf8');
  const found = readdirSync(scripts).filter(f => /\.(?:mjs|py)$/.test(f) && /\blocales\b/.test(text(f)) && writes.test(text(f)));
  assert.deepEqual(found, ['catalogs.mjs'], 'only the import lists are generated');
});

test('each language has a complete catalog, loaded lazily in the same order', () => {
  const loader = readFileSync(new URL('i18n.ts', lib), 'utf8');
  assert.equal(langs.length, 10);
  for (const lang of langs) {
    for (const family of families) assert.ok(files.includes(family + '-' + lang + '.json'), family + '-' + lang);
    const file = 'catalog-' + lang;
    assert.ok(loader.includes("import('./" + file + "')"), file + ' is lazy');
    const actual = readFileSync(new URL(file + '.ts', lib), 'utf8').replaceAll('\r\n', '\n');
    assert.equal(actual, catalogSource(lang), 'Regenerate with node scripts/catalogs.mjs');
  }
});
