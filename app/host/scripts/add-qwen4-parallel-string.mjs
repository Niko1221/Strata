// q437: the one line the Settings screen says next to "Concurrent requests" of a Qwen4 .strata build while Loop (2 steps) is on (qwen4_family.py LOOP_ONE_REQUEST_NOTE).
// PARKED for 0.2.27 (parallel requests): when it is un-parked the id is renumbered (0.2.26 uses q438 and q439 for the RAM-reserve text).
// Adds it to the ten gtui catalogs; a catalog that already has q437 is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: 'Loop (2 steps) runs one request at a time.',
  de: 'Loop (2 Schritte) bearbeitet eine Anfrage nach der anderen.',
  es: 'Loop (2 pasos) atiende una solicitud a la vez.',
  fr: 'Loop (2 étapes) traite une demande à la fois.',
  pt: 'O Loop (2 passos) atende um pedido por vez.',
  ru: 'Loop (2 шага) обрабатывает один запрос за раз.',
  zh: 'Loop（2 步）一次只处理一个请求。',
  ja: 'Loop（2 ステップ）は一度に 1 件のリクエストを処理します。',
  ko: 'Loop(2단계)는 한 번에 요청 하나를 처리합니다.',
  he: 'Loop (2 שלבים) מטפל בבקשה אחת בכל פעם.',
};
for (const [lang, text] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (!('q437' in data)) data.q437 = lang === 'fr' ? text.replace(/(?<=\S) ([;:?!])/g, ' $1') : text;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
