// Count-unit templates such as "{0} files" (gf06) must only match numeric counts in tr()'s regex fallback,
// never arbitrary untranslated prose like "Getting the model files" (which was mangled into "Getting the model 个文件").
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const languages = ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const compiled = await build({
  stdin: { contents: "export * from './src/lib/i18n';", resolveDir: process.cwd() },
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'node',
  loader: { '.json': 'json' },
});
const { tr, setTranslationLanguage, loadCatalog } = await import(
  `data:text/javascript;base64,${Buffer.from(compiled.outputFiles[0].text).toString('base64')}`
);
for (const l of languages) await loadCatalog(l);

test('count-unit templates still translate pre-formatted numeric strings in every language', () => {
  const cases = [
    ['{0} files', '3'],
    ['{0} files', '1,234'],
    ['{0} files', '1\u00a0234'],
    ['{0} lines', '12'],
    ['{0} files found', '4'],
    ['{0} tokens', '2,048'],
    ['{0} steps', '5'],
    ['{0} min', '15'],
    ['{0} h', '4'],
    ['{0} d', '2'],
    ['{0} cards', '2'],
  ];
  for (const lang of languages) {
    setTranslationLanguage(lang);
    for (const [template, count] of cases) {
      const explicit = tr(template, [count]);
      const preformatted = tr(template.replace('{0}', count));
      assert.equal(preformatted, explicit, `${lang}: ${template} with ${count}`);
    }
  }
  setTranslationLanguage('zh');
  assert.equal(tr('3 files'), '3 个文件');
  assert.equal(tr('1,234 files'), '1,234 个文件');
  setTranslationLanguage('ja');
  assert.equal(tr('3 files'), '3 個のファイル');
  setTranslationLanguage('ko');
  assert.equal(tr('3 files'), '파일 3개');
  setTranslationLanguage('de');
  assert.equal(tr('3 files'), '3 Dateien');
  setTranslationLanguage('ru');
  assert.equal(tr('3 files'), 'Файлов: 3');
  setTranslationLanguage('en');
});

test('untranslated English prose ending with count units is not hijacked in any language', () => {
  const sentences = [
    'Getting the model files',
    'Downloading the model files',
    'Reading all lines',
    'Custom files found',
    'Counting prompt tokens',
    'Checking the next steps',
    'Adjusting the min',
    'Press h',
    'Plan d',
    'Detecting graphics cards',
  ];
  for (const lang of languages) {
    setTranslationLanguage(lang);
    for (const sentence of sentences) {
      assert.equal(tr(sentence), sentence, `${lang}: "${sentence}" must not be partially mangled`);
    }
  }
  setTranslationLanguage('en');
});
