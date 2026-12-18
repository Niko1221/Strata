// GUI-0229 A20: the "Download source" setting (Automatic / Hugging Face / ModelScope): its name, its hint and the Automatic choice.
// Adds them to the ten gtui catalogs; a catalog that already has a key is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: ['Download source', 'Where model files come from when Hugging Face and ModelScope hold the same file. Automatic measures both for a few seconds and takes the faster one. Every file is checked against the same SHA-256 whichever site it comes from. Applies to the next download.', 'Automatic (the faster source)'],
  de: ['Download-Quelle', 'Woher Modelldateien kommen, wenn Hugging Face und ModelScope dieselbe Datei haben. Automatisch misst beide einige Sekunden lang und nimmt die schnellere. Jede Datei wird gegen dieselbe SHA-256-Prüfsumme geprüft, egal von welcher Seite sie stammt. Gilt für den nächsten Download.', 'Automatisch (die schnellere Quelle)'],
  es: ['Fuente de descarga', 'De dónde vienen los archivos de modelo cuando Hugging Face y ModelScope tienen el mismo archivo. Automático mide ambos durante unos segundos y usa el más rápido. Cada archivo se comprueba con el mismo SHA-256, venga del sitio que venga. Se aplica a la próxima descarga.', 'Automática (la fuente más rápida)'],
  fr: ['Source de téléchargement', 'D’où viennent les fichiers de modèle quand Hugging Face et ModelScope ont le même fichier. Automatique mesure les deux pendant quelques secondes et prend le plus rapide. Chaque fichier est vérifié avec le même SHA-256, quel que soit le site. S’applique au prochain téléchargement.', 'Automatique (la source la plus rapide)'],
  pt: ['Fonte de download', 'De onde vêm os arquivos de modelo quando o Hugging Face e o ModelScope têm o mesmo arquivo. Automático mede os dois por alguns segundos e usa o mais rápido. Cada arquivo é verificado com o mesmo SHA-256, de qualquer site que venha. Vale para o próximo download.', 'Automática (a fonte mais rápida)'],
  ru: ['Источник загрузки', 'Откуда берутся файлы моделей, когда один и тот же файл есть и на Hugging Face, и на ModelScope. «Автоматически» несколько секунд измеряет оба и берёт более быстрый. Каждый файл проверяется по одному и тому же SHA-256, с какого бы сайта он ни пришёл. Действует со следующей загрузки.', 'Автоматически (более быстрый источник)'],
  zh: ['下载来源', '当 Hugging Face 和 ModelScope 都有同一个文件时，模型文件从哪里下载。“自动”会用几秒钟测量两者并选用更快的一个。无论来自哪个网站，每个文件都会用同一个 SHA-256 校验。对下一次下载生效。', '自动（选用更快的来源）'],
  ja: ['ダウンロード元', 'Hugging Face と ModelScope に同じファイルがある場合に、モデルファイルをどちらから取得するかを選びます。「自動」は両方を数秒間測定して速いほうを使います。どのサイトから取得しても、すべてのファイルは同じ SHA-256 で検証されます。次回のダウンロードから適用されます。', '自動（速いほうを使用）'],
  ko: ['다운로드 출처', 'Hugging Face와 ModelScope에 같은 파일이 있을 때 모델 파일을 어디서 받을지 정합니다. 자동은 두 곳을 몇 초간 측정해 더 빠른 쪽을 사용합니다. 어느 사이트에서 받든 모든 파일은 같은 SHA-256으로 검증됩니다. 다음 다운로드부터 적용됩니다.', '자동(더 빠른 출처)'],
  he: ['מקור ההורדה', 'מאיפה מגיעים קובצי המודל כאשר Hugging Face ו-ModelScope מחזיקים את אותו קובץ. אוטומטי מודד את שניהם במשך כמה שניות ובוחר את המהיר יותר. כל קובץ נבדק מול אותו SHA-256 ללא קשר לאתר שממנו הגיע. חל על ההורדה הבאה.', 'אוטומטי (המקור המהיר יותר)'],
};
const keys = ['q455', 'q456', 'q457'];
for (const [lang, texts] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  keys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
