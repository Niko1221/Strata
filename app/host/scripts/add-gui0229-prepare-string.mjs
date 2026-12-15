// GUI-0229 A14: the button of a model whose saved options were planned by an older Strata (Control's settings_epoch.refresh).
// Adds it to the ten gtui catalogs; a catalog that already has the key is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: ['Prepare again & load'],
  de: ['Erneut vorbereiten & laden'],
  es: ['Preparar de nuevo y cargar'],
  fr: ['Préparer à nouveau et charger'],
  pt: ['Preparar de novo e carregar'],
  ru: ['Подготовить заново и загрузить'],
  zh: ['重新准备并加载'],
  ja: ['再準備して読み込む'],
  ko: ['다시 준비하고 불러오기'],
  he: ['הכן מחדש וטען'],
};
const keys = ['q447'];
for (const [lang, texts] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  keys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
