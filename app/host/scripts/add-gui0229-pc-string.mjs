// GUI-0229 A21: "This computer" says the engine is still to come, instead of blaming the graphics card, while no engine is installed.
// Adds it to the ten gtui catalogs; a catalog that already has the key is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: ["The graphics card shows here once this model's engine is downloaded. It comes with the model."],
  de: ['Die Grafikkarte erscheint hier, sobald die Engine dieses Modells heruntergeladen ist. Sie kommt mit dem Modell.'],
  es: ['La tarjeta gráfica aparecerá aquí cuando se descargue el motor de este modelo. Viene con el modelo.'],
  fr: ['La carte graphique s’affichera ici une fois le moteur de ce modèle téléchargé. Il arrive avec le modèle.'],
  pt: ['A placa gráfica aparece aqui assim que o motor deste modelo for baixado. Ele vem junto com o modelo.'],
  ru: ['Видеокарта появится здесь, как только будет скачан движок этой модели. Он загружается вместе с моделью.'],
  zh: ['下载此模型的引擎后，显卡信息会显示在这里。引擎会随模型一起下载。'],
  ja: ['このモデルのエンジンをダウンロードすると、ここにグラフィックスカードが表示されます。エンジンはモデルと一緒にダウンロードされます。'],
  ko: ['이 모델의 엔진을 다운로드하면 그래픽 카드가 여기에 표시됩니다. 엔진은 모델과 함께 다운로드됩니다.'],
  he: ['כרטיס המסך יופיע כאן לאחר הורדת המנוע של מודל זה. הוא מגיע יחד עם המודל.'],
};
const keys = ['q446'];
for (const [lang, texts] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  keys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
