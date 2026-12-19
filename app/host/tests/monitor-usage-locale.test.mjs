// The Monitor phase lines (native-monitor.ts) and the usage heatmap's day tooltip reached tr() without a catalog key, so every
// language showed them in English. fl34–fl38 in the files catalogs (scripts/add-monitor-usage-strings.mjs).
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';

const built = await build({ stdin: { contents: "export * from './src/lib/i18n';", resolveDir: process.cwd() }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' } });
const { tr, setTranslationLanguage, loadCatalog } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

test('the Monitor phase lines, the heatmap day tooltip and the engine download line are translated', async () => {
  for (const language of ['he', 'de', 'zh']) {
    await loadCatalog(language);
    setTranslationLanguage(language);
    for (const line of ['Generating a reply', 'Reading your message', 'Model unavailable']) assert.notEqual(tr(line), line, `${language}: ${line}`);
    const day = tr('5 Jun: 3 messages');
    assert.ok(!day.includes('messages') && day.includes('5 Jun') && day.includes('3'), `${language}: ${day}`);
  }
  setTranslationLanguage('he');
  assert.equal(tr('5 Jun: 3 messages'), '5 Jun: 3 הודעות');
  assert.equal(tr('{0} of {1} MB', [67, 513]), '67 מתוך 513 MB');
  setTranslationLanguage('en');
  assert.equal(tr('5 Jun: 3 messages'), '5 Jun: 3 messages');
});
