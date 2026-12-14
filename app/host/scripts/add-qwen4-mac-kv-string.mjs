// q434: the one line the Models panel and the Terminal say on a Mac, where the Metal engine stores the context memory as int8 only (qwen4_family.py KV_BACKEND_NOTES["metal"]).
// Adds it to the ten gtui catalogs; a catalog that already has q434 is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: 'On a Mac the context memory is int8 (the only format the Mac engine has).',
  de: 'Auf einem Mac ist der Kontextspeicher int8 (das einzige Format, das die Mac-Engine hat).',
  es: 'En un Mac, la memoria de contexto es int8 (el único formato que tiene el motor de Mac).',
  fr: 'Sur un Mac, la mémoire de contexte est en int8 (le seul format du moteur Mac).',
  pt: 'No Mac, a memória de contexto é int8 (o único formato que o motor do Mac tem).',
  ru: 'На Mac память контекста хранится в int8 (это единственный формат, который есть у движка для Mac).',
  zh: '在 Mac 上，上下文内存为 int8（Mac 引擎唯一支持的格式）。',
  ja: 'Mac ではコンテキストメモリは int8 です（Mac 版エンジンが持つ唯一の形式です）。',
  ko: 'Mac에서는 컨텍스트 메모리가 int8입니다(Mac 엔진이 지원하는 유일한 형식입니다).',
  he: 'ב-Mac זיכרון ההקשר הוא int8 (הפורמט היחיד שיש למנוע של ה-Mac).',
};
for (const [lang, text] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (!('q434' in data)) data.q434 = text;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
