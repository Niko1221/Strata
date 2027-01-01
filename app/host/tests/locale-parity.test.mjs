import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { LANGUAGES as SHELL_LANGUAGES, cleanPrefs } from '../server/shell-prefs.mjs';

const HOST_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const LOCALES_DIR = join(HOST_ROOT, 'src', 'locales');
const LIB_DIR = join(HOST_ROOT, 'src', 'lib');

// English-only grammar fragment keys where analytical languages (e.g. zh) legitimately use "".
const OPTIONAL_EMPTY_KEYS = new Set(['s2376', 's2440']);
// Keys whose English text carries a plural-suffix placeholder ({1}) that other languages fold into the noun.
const OPTIONAL_PLACEHOLDERS = { s2463: new Set(['{1}']) };
// Technical identifiers (CSS classes, selectors, event names, worker URLs) that must never be localized.
const TECHNICAL_KEYS = ['s2198', 's2200', 's2202', 's2207', 's2239', 's2327', 's2345', 's2389', 's2395'];

function loadMergedCatalog(lang) {
  const files = readdirSync(LOCALES_DIR)
    .filter(name => name === `${lang}.json` || name.endsWith(`-${lang}.json`))
    .sort((a, b) => (a === `${lang}.json` ? -1 : b === `${lang}.json` ? 1 : a.localeCompare(b)));
  const merged = {};
  for (const file of files) {
    Object.assign(merged, JSON.parse(readFileSync(join(LOCALES_DIR, file), 'utf8')));
  }
  return { files, merged };
}

function placeholders(text) {
  return [...new Set(String(text).match(/\{\d+\}/g) ?? [])].sort();
}

test('every shipped locale in shell-prefs matches i18n.ts and has a catalog loader', () => {
  const i18nSource = readFileSync(join(LIB_DIR, 'i18n.ts'), 'utf8');
  const i18nMatch = i18nSource.match(/export const LANGUAGES\s*=\s*\[([\s\S]*?)\]\s*as const/);
  assert.ok(i18nMatch, 'expected LANGUAGES array in src/lib/i18n.ts');
  const uiLanguages = [...i18nMatch[1].matchAll(/value\s*:\s*['"]([a-z-]+)['"]/g)].map(m => m[1]);

  assert.deepEqual([...uiLanguages].sort(), [...SHELL_LANGUAGES].sort());
  for (const lang of SHELL_LANGUAGES) {
    assert.equal(cleanPrefs({ language: lang }).language, lang);
    if (lang !== 'en') assert.match(i18nSource, new RegExp(`\\b${lang}\\s*:\\s*\\(\\)\\s*=>\\s*import\\(`), `missing loader for '${lang}' in src/lib/i18n.ts`);
  }
});

test('every non-English locale covers every English key with valid placeholders', () => {
  const { merged: en } = loadMergedCatalog('en');
  const enKeys = Object.keys(en);
  assert.ok(enKeys.length > 0, 'English catalog must not be empty');

  for (const lang of SHELL_LANGUAGES.filter(l => l !== 'en')) {
    const { files, merged: catalog } = loadMergedCatalog(lang);
    assert.ok(files.length > 0, `locale "${lang}" has no JSON catalog files`);

    const missing = enKeys.filter(key => !(key in catalog));
    assert.deepEqual(missing, [], `locale "${lang}" missing keys: ${missing.slice(0, 10).join(', ')}`);

    const badEmpty = enKeys.filter(key => {
      const value = catalog[key];
      if (typeof value !== 'string') return true;
      if (value.trim().length > 0) return false;
      return !OPTIONAL_EMPTY_KEYS.has(key) && en[key].trim().length > 0;
    });
    assert.deepEqual(badEmpty, [], `locale "${lang}" has empty/non-string values: ${badEmpty.slice(0, 10).join(', ')}`);

    const badPlaceholders = [];
    for (const key of enKeys) {
      const enPh = placeholders(en[key]);
      const locPh = placeholders(catalog[key]);
      const optional = OPTIONAL_PLACEHOLDERS[key];
      const invented = locPh.filter(p => !enPh.includes(p));
      const dropped = enPh.filter(p => !locPh.includes(p) && !(optional && optional.has(p)));
      if (invented.length || dropped.length) {
        badPlaceholders.push(`${key}: expected [${enPh.join(',')}] got [${locPh.join(',')}]`);
      }
    }
    assert.deepEqual(badPlaceholders, [], `locale "${lang}" placeholder mismatches:\n${badPlaceholders.slice(0, 10).join('\n')}`);
  }
});

test('every non-English locale preserves technical selectors, CSS classes and event names verbatim', () => {
  const { merged: en } = loadMergedCatalog('en');
  const activeTechnicalKeys = TECHNICAL_KEYS.filter(key => key in en);
  assert.ok(activeTechnicalKeys.length > 0);

  for (const lang of SHELL_LANGUAGES.filter(l => l !== 'en')) {
    const { merged: catalog } = loadMergedCatalog(lang);
    for (const key of activeTechnicalKeys) {
      assert.equal(catalog[key], en[key], `locale "${lang}" must preserve technical key ${key} verbatim`);
    }
  }
});

test('group-line SMALL_AFTER_FIRST includes lowercase-continuation locales', () => {
  const source = readFileSync(join(LIB_DIR, 'group-line.ts'), 'utf8');
  const match = source.match(/SMALL_AFTER_FIRST\s*=\s*new Set\(\[([^\]]+)\]\)/);
  assert.ok(match, 'expected SMALL_AFTER_FIRST set in src/lib/group-line.ts');
  const listed = new Set([...match[1].matchAll(/['"]([a-z-]+)['"]/g)].map(m => m[1]));

  for (const lang of ['en', 'es', 'fr', 'it', 'pt', 'ru']) {
    if (SHELL_LANGUAGES.includes(lang)) {
      assert.ok(listed.has(lang), `SMALL_AFTER_FIRST in src/lib/group-line.ts must include "${lang}"`);
    }
  }
});
