// q441-q443 (#7918): the offer the Models page shows when a model is loaded without its draft layer: the sentence, its button and "Not now".
// Adds them to the ten gtui catalogs; a catalog that already has a key is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: ['Download the draft layer ({0} GB) for faster replies', 'Download', 'Not now', '{0} (download {1} GB)', 'Picture reading for this version comes later.'],
  de: ['Entwurfsschicht ({0} GB) für schnellere Antworten herunterladen', 'Herunterladen', 'Jetzt nicht', '{0} (Download {1} GB)', 'Das Lesen von Bildern kommt für diese Version später.'],
  es: ['Descargar la capa de borrador ({0} GB) para respuestas más rápidas', 'Descargar', 'Ahora no', '{0} (descargar {1} GB)', 'La lectura de imágenes para esta versión llegará más tarde.'],
  fr: ['Télécharger la couche de brouillon ({0} Go) pour des réponses plus rapides', 'Télécharger', 'Pas maintenant', '{0} (télécharger {1} Go)', 'La lecture d’images pour cette version arrive plus tard.'],
  pt: ['Baixar a camada de rascunho ({0} GB) para respostas mais rápidas', 'Baixar', 'Agora não', '{0} (baixar {1} GB)', 'A leitura de imagens para esta versão chega mais tarde.'],
  ru: ['Скачать черновой слой ({0} ГБ) для более быстрых ответов', 'Скачать', 'Не сейчас', '{0} (скачать {1} ГБ)', 'Чтение изображений для этой версии появится позже.'],
  zh: ['下载草稿层（{0} GB）以加快回复', '下载', '暂不', '{0}（下载 {1} GB）', '此版本的图片读取功能将在稍后推出。'],
  ja: ['ドラフトレイヤー（{0} GB）をダウンロードして応答を高速化', 'ダウンロード', '今はしない', '{0}（{1} GB をダウンロード）', 'このバージョンの画像読み取りは、後日対応します。'],
  ko: ['초안 레이어({0}GB)를 다운로드하면 응답이 더 빨라집니다', '다운로드', '나중에', '{0}(다운로드 {1}GB)', '이 버전의 이미지 읽기는 나중에 제공됩니다.'],
  he: ['הורד את שכבת הטיוטה ({0} GB) לתשובות מהירות יותר', 'הורד', 'לא עכשיו', '{0} (הורדה {1} GB)', 'קריאת תמונות לגרסה זו תגיע בהמשך.'],
};
const keys = ['q441', 'q442', 'q443', 'q444', 'q445'];
for (const [lang, texts] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  keys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
