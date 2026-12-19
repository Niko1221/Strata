// 0.2.35 NemoChonk-Nano-95B-A7B: the hint of "GPU memory for other apps" for this model (nc06), in the gtui-<lang>.json family.
// node scripts/add-nemochonk-reserve-strings.mjs   (strings are added when missing; same text as server/native-control.mjs settingsHints)
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'locales');
const add = {
  en: 'The model gets the card’s memory less this number, for other apps. Empty (the default) gives it all of the card.',
  de: 'Das Modell bekommt den Speicher der Karte abzüglich dieser Zahl, für andere Apps. Leer (Standard) gibt ihm die ganze Karte.',
  fr: 'Le modèle reçoit la mémoire de la carte moins ce nombre, laissée aux autres applications. Vide (par défaut), il a toute la carte.',
  es: 'El modelo recibe la memoria de la tarjeta menos este número, para otras aplicaciones. Vacío (el valor predeterminado) le da toda la tarjeta.',
  ru: 'Модель получает память карты за вычетом этого числа — для других приложений. Пусто (по умолчанию) — вся карта.',
  pt: 'O modelo recebe a memória da placa menos este número, para outros aplicativos. Vazio (o padrão) dá a ele a placa toda.',
  zh: '模型获得显卡显存减去这个数值后的部分，减去的部分留给其他应用。留空（默认）则整张显卡都给它。',
  ja: 'モデルはカードのメモリからこの値を引いた分を使い、引いた分は他のアプリのために残します。空（既定）ならカードをすべて使います。',
  ko: '모델은 카드 메모리에서 이 숫자를 뺀 만큼만 사용하고, 뺀 만큼은 다른 앱에 남깁니다. 비워 두면(기본값) 카드 전체를 사용합니다.',
  he: 'המודל מקבל את זיכרון הכרטיס בהחסרת המספר הזה, לאפליקציות אחרות. ריק (ברירת המחדל) נותן לו את הכרטיס כולו.',
};
for (const [lang, text] of Object.entries(add)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (!('nc06' in data)) data.nc06 = text;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
