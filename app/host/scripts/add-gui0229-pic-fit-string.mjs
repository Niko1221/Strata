// GUI-0229 (vision on a .strata tier): the sentence the host says when the model did not start with the picture reader and started once more without it. pic17 in the ten pic catalogs.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: 'The model did not start with picture reading on this computer, so it started without it. Pictures stay off until you load it again with more memory free.',
  de: 'Das Modell ist auf diesem Computer nicht mit Bildlesen gestartet und wurde deshalb ohne gestartet. Bilder bleiben aus, bis Sie es mit mehr freiem Speicher erneut laden.',
  es: 'El modelo no arrancó con lectura de imágenes en este equipo, así que arrancó sin ella. Las imágenes siguen desactivadas hasta que lo cargues de nuevo con más memoria libre.',
  fr: 'Le modèle n’a pas démarré avec la lecture d’images sur cet ordinateur, il a donc démarré sans elle. Les images restent désactivées jusqu’à ce que vous le rechargiez avec plus de mémoire libre.',
  pt: 'O modelo não iniciou com leitura de imagens neste computador, então iniciou sem ela. As imagens ficam desativadas até você carregá-lo de novo com mais memória livre.',
  ru: 'Модель не запустилась с чтением изображений на этом компьютере, поэтому запустилась без него. Изображения остаются выключенными, пока вы не загрузите модель снова при большем объёме свободной памяти.',
  zh: '模型无法在这台电脑上以图片读取方式启动，因此已不带图片读取重新启动。在您释放更多内存后再次加载之前，图片读取将保持关闭。',
  ja: 'このコンピューターでは画像読み取りありでモデルを起動できなかったため、画像読み取りなしで起動しました。空きメモリを増やしてもう一度読み込むまで、画像読み取りはオフのままです。',
  ko: '이 컴퓨터에서 이미지 읽기를 켠 상태로 모델이 시작되지 않아 이미지 읽기 없이 시작했습니다. 여유 메모리를 더 확보해 다시 불러올 때까지 이미지 읽기는 꺼져 있습니다.',
  he: 'המודל לא עלה עם קריאת תמונות במחשב זה, ולכן עלה בלעדיה. קריאת התמונות תישאר כבויה עד שתטען אותו שוב עם יותר זיכרון פנוי.',
};
for (const [lang, text] of Object.entries(words)) {
  const file = join(dir, `pic-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (!('pic17' in data)) data.pic17 = text;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
