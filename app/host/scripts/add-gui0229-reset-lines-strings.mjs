// GUI-0229 A9 (QA-0229 G4): the Reset dialog's plain sentences, built from Control's structured plan instead of its Terminal / agent text, and the plain names of the Expert keys.
// Adds them to the ten gtui catalogs; a catalog that already has a key is left alone. French: a non-breaking space (U+00A0) before ":" (the French typography test).
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const N = ' ';
const dir = join(import.meta.dirname, '..', 'src', 'locales');
const keys = ['q458', 'q459', 'q460', 'q461', 'q462', 'q463', 'q464', 'q465', 'q466', 'q467', 'q468', 'q469', 'q470', 'q471', 'q472', 'q473', 'q474', 'q475', 'q476', 'q477', 'q478', 'q479'];
const words = {
  en: ["What goes back to Strata's current defaults for this model:", 'Extra engine options you added', 'Extra environment settings you added', 'Choices the app saved for this model', 'Your choices for: {0}',
    'Settings an older version of Strata added', 'An engine path from an older install', 'Saved tunings for this model: {0}', 'The saved tuning for this PC',
    "The model's saved start settings, which are written again when it is prepared", "Kept: your model files, prepared files, draft layers, picture readers, the engine and the app's own preferences.",
    "Saved profiles that read this model's settings stay: {0}.", 'Requests at once', 'Layer skipping', 'Loop', 'Unload when idle', 'Prompt cache', 'Reasoning level', 'Sampling', 'Graphics memory kept free', 'Drafting', 'Read pictures'],
  de: ['Was für dieses Modell auf die aktuellen Standardwerte von Strata zurückgeht:', 'Zusätzliche Engine-Optionen, die Sie hinzugefügt haben', 'Zusätzliche Umgebungseinstellungen, die Sie hinzugefügt haben', 'Auswahlen, die die App für dieses Modell gespeichert hat', 'Ihre Auswahl für: {0}',
    'Einstellungen, die eine ältere Strata-Version hinzugefügt hat', 'Ein Engine-Pfad aus einer älteren Installation', 'Gespeicherte Abstimmungen für dieses Modell: {0}', 'Die gespeicherte Abstimmung für diesen PC',
    'Die gespeicherten Starteinstellungen des Modells, die beim erneuten Vorbereiten neu geschrieben werden', 'Bleibt erhalten: Ihre Modelldateien, vorbereitete Dateien, Entwurfsschichten, Bildleser, die Engine und die eigenen Einstellungen der App.',
    'Gespeicherte Profile, die die Einstellungen dieses Modells lesen, bleiben erhalten: {0}.', 'Gleichzeitige Anfragen', 'Schichten überspringen', 'Schleife', 'Bei Leerlauf entladen', 'Prompt-Cache', 'Denkstufe', 'Sampling', 'Freigehaltener Grafikspeicher', 'Entwurf', 'Bilder lesen'],
  es: ['Lo que vuelve a los valores actuales de Strata para este modelo:', 'Opciones extra del motor que añadiste', 'Ajustes de entorno extra que añadiste', 'Opciones que la app guardó para este modelo', 'Tus opciones para: {0}',
    'Ajustes que añadió una versión anterior de Strata', 'Una ruta de motor de una instalación anterior', 'Optimizaciones guardadas para este modelo: {0}', 'La optimización guardada para este PC',
    'Los ajustes de inicio guardados del modelo, que se vuelven a escribir al prepararlo', 'Se conserva: tus archivos del modelo, los archivos preparados, las capas de borrador, los lectores de imágenes, el motor y las preferencias propias de la app.',
    'Los perfiles guardados que leen los ajustes de este modelo se conservan: {0}.', 'Solicitudes a la vez', 'Omisión de capas', 'Bucle', 'Descargar en reposo', 'Caché de prompts', 'Nivel de razonamiento', 'Muestreo', 'Memoria gráfica libre', 'Borrador', 'Leer imágenes'],
  fr: ['Ce qui revient aux valeurs actuelles de Strata pour ce modèle' + N + ':', 'Des options de moteur supplémentaires que vous avez ajoutées', 'Des réglages d’environnement supplémentaires que vous avez ajoutés', 'Des choix que l’app a enregistrés pour ce modèle', 'Vos choix pour' + N + ': {0}',
    'Des réglages ajoutés par une ancienne version de Strata', 'Un chemin de moteur d’une ancienne installation', 'Réglages optimisés enregistrés pour ce modèle' + N + ': {0}', 'Le réglage optimisé enregistré pour ce PC',
    'Les réglages de démarrage enregistrés du modèle, réécrits quand il est préparé à nouveau', 'Conservé' + N + ': vos fichiers de modèle, les fichiers préparés, les couches de brouillon, les lecteurs d’images, le moteur et les préférences propres à l’app.',
    'Les profils enregistrés qui lisent les réglages de ce modèle sont conservés' + N + ': {0}.', 'Requêtes simultanées', 'Saut de couches', 'Boucle', 'Décharger au repos', 'Cache de prompt', 'Niveau de raisonnement', 'Échantillonnage', 'Mémoire graphique laissée libre', 'Brouillon', 'Lire les images'],
  pt: ['O que volta aos padrões atuais do Strata para este modelo:', 'Opções extras do motor que você adicionou', 'Configurações de ambiente extras que você adicionou', 'Escolhas que o app salvou para este modelo', 'Suas escolhas para: {0}',
    'Configurações que uma versão anterior do Strata adicionou', 'Um caminho de motor de uma instalação anterior', 'Ajustes salvos para este modelo: {0}', 'O ajuste salvo para este PC',
    'As configurações de início salvas do modelo, que são escritas de novo quando ele é preparado', 'Mantido: seus arquivos do modelo, arquivos preparados, camadas de rascunho, leitores de imagens, o motor e as preferências do próprio app.',
    'Os perfis salvos que leem as configurações deste modelo permanecem: {0}.', 'Solicitações ao mesmo tempo', 'Salto de camadas', 'Laço', 'Descarregar quando ocioso', 'Cache de prompt', 'Nível de raciocínio', 'Amostragem', 'Memória gráfica mantida livre', 'Rascunho', 'Ler imagens'],
  ru: ['Что для этой модели возвращается к текущим значениям Strata по умолчанию:', 'Дополнительные параметры движка, которые вы добавили', 'Дополнительные настройки окружения, которые вы добавили', 'Выбор, который приложение сохранило для этой модели', 'Ваш выбор для: {0}',
    'Настройки, добавленные более старой версией Strata', 'Путь к движку из более старой установки', 'Сохранённые настройки скорости для этой модели: {0}', 'Сохранённая настройка скорости для этого ПК',
    'Сохранённые параметры запуска модели, которые записываются заново при подготовке', 'Сохраняется: файлы вашей модели, подготовленные файлы, черновые слои, модули чтения изображений, движок и собственные настройки приложения.',
    'Сохранённые профили, читающие настройки этой модели, остаются: {0}.', 'Одновременные запросы', 'Пропуск слоёв', 'Цикл', 'Выгружать при простое', 'Кэш запросов', 'Уровень рассуждений', 'Сэмплирование', 'Свободная видеопамять', 'Черновик', 'Чтение изображений'],
  zh: ['此模型将恢复为 Strata 当前默认值的内容：', '您添加的额外引擎选项', '您添加的额外环境设置', '应用为此模型保存的选择', '您对以下项的选择：{0}',
    '较旧版本的 Strata 添加的设置', '来自较旧安装的引擎路径', '此模型已保存的调优：{0}', '此电脑已保存的调优',
    '模型已保存的启动设置，将在重新准备时重新写入', '保留：您的模型文件、已准备的文件、草稿层、图片读取器、引擎和应用自身的偏好设置。',
    '读取此模型设置的已保存配置将保留：{0}。', '同时处理的请求数', '跳过层', '循环', '空闲时卸载', '提示缓存', '推理级别', '采样', '保留的空闲显存', '草稿', '读取图片'],
  ja: ['このモデルについて Strata の現在の既定値に戻るもの：', '追加したエンジンオプション', '追加した環境設定', 'このモデル用にアプリが保存した選択', '次の選択：{0}',
    '古いバージョンの Strata が追加した設定', '古いインストールのエンジンのパス', 'このモデルの保存済みチューニング：{0}', 'この PC の保存済みチューニング',
    'モデルの保存済み起動設定（準備し直すときに書き直されます）', '保持されるもの：モデルファイル、準備済みファイル、ドラフトレイヤー、画像リーダー、エンジン、アプリ自体の設定。',
    'このモデルの設定を読むプロファイルは保持されます：{0}。', '同時リクエスト数', 'レイヤーのスキップ', 'ループ', 'アイドル時にアンロード', 'プロンプトキャッシュ', '推論レベル', 'サンプリング', '空けておくグラフィックスメモリ', 'ドラフト', '画像を読み取る'],
  ko: ['이 모델에서 Strata의 현재 기본값으로 돌아가는 항목:', '직접 추가한 엔진 옵션', '직접 추가한 환경 설정', '앱이 이 모델에 저장한 선택', '다음에 대한 선택: {0}',
    '이전 버전의 Strata가 추가한 설정', '이전 설치의 엔진 경로', '이 모델에 저장된 튜닝: {0}', '이 PC에 저장된 튜닝',
    '모델에 저장된 시작 설정(다시 준비할 때 새로 기록됩니다)', '유지되는 항목: 모델 파일, 준비된 파일, 초안 레이어, 이미지 판독기, 엔진, 앱 자체 환경설정.',
    '이 모델의 설정을 읽는 저장된 프로필은 유지됩니다: {0}.', '동시 요청 수', '레이어 건너뛰기', '루프', '유휴 시 언로드', '프롬프트 캐시', '추론 수준', '샘플링', '비워 두는 그래픽 메모리', '초안', '이미지 읽기'],
  he: ['מה חוזר לברירות המחדל הנוכחיות של Strata עבור מודל זה:', 'אפשרויות מנוע נוספות שהוספת', 'הגדרות סביבה נוספות שהוספת', 'בחירות שהאפליקציה שמרה עבור מודל זה', 'הבחירות שלך עבור: {0}',
    'הגדרות שגרסה ישנה יותר של Strata הוסיפה', 'נתיב מנוע מהתקנה ישנה יותר', 'כוונונים שמורים עבור מודל זה: {0}', 'הכוונון השמור עבור מחשב זה',
    'הגדרות ההפעלה השמורות של המודל, שייכתבו מחדש כשהוא יוכן', 'נשמר: קובצי המודל שלך, קבצים מוכנים, שכבות טיוטה, קוראי תמונות, המנוע וההעדפות של האפליקציה עצמה.',
    'פרופילים שמורים שקוראים את הגדרות המודל נשארים: {0}.', 'בקשות במקביל', 'דילוג על שכבות', 'לולאה', 'פריקה במצב סרק', 'מטמון הנחיות', 'רמת חשיבה', 'דגימה', 'זיכרון גרפי שנשמר פנוי', 'טיוטה', 'קריאת תמונות'],
};
// "Loop", "Sampling", "Drafting" and "Read pictures" are in the main catalog already: not added again (the dialog uses them through tr()).
const already = new Set([14, 18, 20, 21]);
const useKeys = keys.slice(0, 18);
for (const [lang, all] of Object.entries(words)) {
  if (all.length !== keys.length) throw new Error(`${lang}: ${all.length} texts for ${keys.length} keys`);
  const texts = all.filter((_, i) => !already.has(i));
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  useKeys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
