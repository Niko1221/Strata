// q436: the one line the Models panel and the Terminal say next to the draft layer (MTP) while Loop (2 steps) is on (qwen4_family.py LOOP_MTP_NOTE).
// Adds it to the ten gtui catalogs; a catalog that already has q436 is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: 'The draft layer is off while Loop (2 steps) is on.',
  de: 'Die Entwurfsebene ist aus, solange Loop (2 Schritte) an ist.',
  es: 'La capa de borrador está desactivada mientras Loop (2 pasos) está activado.',
  fr: 'La couche de brouillon est désactivée tant que Loop (2 étapes) est activé.',
  pt: 'A camada de rascunho fica desligada enquanto o Loop (2 passos) está ligado.',
  ru: 'Черновой слой выключен, пока включён Loop (2 шага).',
  zh: '开启 Loop（2 步）时，草稿层会关闭。',
  ja: 'Loop（2 ステップ）がオンの間、ドラフトレイヤーはオフになります。',
  ko: 'Loop(2단계)가 켜져 있는 동안 초안 레이어는 꺼집니다.',
  he: 'שכבת הטיוטה כבויה כל עוד Loop (2 שלבים) פועל.',
};
for (const [lang, text] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (!('q436' in data)) data.q436 = text;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
