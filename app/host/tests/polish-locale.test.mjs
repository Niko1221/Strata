import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { build } from 'esbuild';
import { readShellPrefs, writeShellPrefs } from '../server/shell-prefs.mjs';

const locales = new URL('../src/locales/', import.meta.url);
const read = name => JSON.parse(readFileSync(new URL(name, locales), 'utf8'));
const englishFiles = readdirSync(locales).filter(name => name === 'en.json' || name.endsWith('-en.json'));
const slots = text => [...text.matchAll(/\{[A-Za-z0-9_.]+\}|<\/?[A-Za-z][A-Za-z0-9-]*[^>]*>/g)].map(m => m[0].replace(/\s+/g, ' ')).sort();

test('Polish catalogs cover every English key and preserve placeholders and tags', () => {
  assert.ok(englishFiles.length > 10);
  for (const name of englishFiles) {
    const english = read(name);
    const polish = read(name === 'en.json' ? 'pl.json' : name.replace(/-en\.json$/, '-pl.json'));
    // This branch predates ten messages in 0.2.35. Require them here until the English catalog catches up.
    const since035 = { 'engine-en.json': ['et46','et47','et48','et49'], 'gtui-en.json': ['nc01','nc02','nc03','nc04','nc05','nc06'] };
    const pending = (since035[name] ?? []).filter(id => !Object.hasOwn(english, id));
    assert.deepEqual(Object.keys(polish).filter(id => !pending.includes(id)), Object.keys(english), name);
    for (const id of pending) {
      assert.ok(polish[id]?.trim(), name + ' ' + id);
      assert.deepEqual(slots(polish[id]), [], id);
    }
    for (const [id, source] of Object.entries(english)) {
      assert.ok(polish[id]?.trim(), name + ' ' + id);
      // ComposerControls inserts the English suffix " was" or "s were" in slot 1.
      // Polish uses a count label without this suffix.
      if (id === 's2463' && source.startsWith('{0} file{1} skipped.')) {
        assert.deepEqual(slots(polish[id]), slots(source).filter(slot => slot !== '{1}'), id);
      } else {
        assert.deepEqual(slots(polish[id]), slots(source), name + ' ' + id);
      }
    }
  }
});

test('Polish can be detected, loaded and switched without changing English', async () => {
  const built = await build({ stdin: { contents: "export * from './src/lib/i18n'; export * from './src/lib/language-detect';", resolveDir: process.cwd() }, bundle: true, write: false, format: 'esm', platform: 'node' });
  const api = await import('data:text/javascript;base64,' + Buffer.from(built.outputFiles[0].text).toString('base64'));
  assert.equal(api.detectLanguage(['pl-PL']), 'pl');
  assert.equal(api.detectLanguage(['en-US']), 'en');
  assert.ok(api.LANGUAGES.some(l => l.value === 'pl' && l.label === 'Polski'));
  await api.setTranslationLanguage('pl');
  assert.equal(api.tr('Settings'), 'Ustawienia');
  assert.equal(api.tr('Language'), 'Język');
  assert.equal(api.tr('Seed'), 'Ziarno losowości');
  assert.equal(api.tr('GPU memory breakdown'), 'Podział wykorzystania pamięci GPU');
  for (const [n, suffix] of [[1, ' was'], [2, 's were']]) {
    const message = read('en.json').s2463.replace('{0}', n).replace('{1}', suffix);
    assert.ok(api.tr(message).startsWith(`Liczba pominiętych plików wynosi ${n}.`));
  }
  await api.setTranslationLanguage('en');
  assert.equal(api.tr('Settings'), 'Settings');
});

test('shell preferences retain Polish across writes', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-polish-prefs-'));
  try {
    const file = join(dir, 'shell-prefs.json');
    assert.equal(writeShellPrefs({ language: 'pl', tray: true }, file).language, 'pl');
    writeShellPrefs({ port: 47900 }, file);
    assert.deepEqual(readShellPrefs(file), { port: 47900, tray: true, language: 'pl' });
    assert.equal(writeShellPrefs({ language: 'unknown' }, file).language, 'pl');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
