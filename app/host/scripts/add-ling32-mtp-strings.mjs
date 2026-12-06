// 0.2.25 Ling-3.2-Air: the Draft layer (MTP) choice Auto / On / Off and the line that says what the engine really does (lg16 replaced, lg17-lg21 added) in the gtui-<lang>.json family.
// node scripts/add-ling32-mtp-strings.mjs   (lg16 is overwritten on purpose: its old text was the on/off switch's hint; the others are added when missing)
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'locales');
const NBSP = ' ';
const add = {
  en: {
    lg16: 'Auto: the engine loads the MTP draft layer only where it speeds answers up on this card (it measures the link when it starts). On forces it, Off never loads it. The file is 1 GB.',
    lg17: 'Auto: the draft layer is used only where it speeds answers up on this card; the engine measures this when it starts. The file is 1 GB.',
    lg18: 'Draft layer: on.',
    lg19: 'Draft layer: off. This card’s link moves {0} GB/s, which is too little for a gain.',
    lg20: 'Draft layer: off.',
    lg21: 'Auto (on when it pays)',
  },
  de: {
    lg16: 'Auto: Die Engine lädt die MTP-Entwurfsebene nur dort, wo sie auf dieser Karte Antworten beschleunigt (sie misst die Anbindung beim Start). Ein erzwingt sie, Aus lädt sie nie. Die Datei ist 1 GB groß.',
    lg17: 'Auto: Die Entwurfsebene wird nur verwendet, wo sie auf dieser Karte Antworten beschleunigt; die Engine misst das beim Start. Die Datei ist 1 GB groß.',
    lg18: 'Entwurfsebene: ein.',
    lg19: 'Entwurfsebene: aus. Die Anbindung dieser Karte schafft {0} GB/s, das ist zu wenig für einen Gewinn.',
    lg20: 'Entwurfsebene: aus.',
    lg21: 'Auto (ein, wenn es sich lohnt)',
  },
  fr: {
    lg16: `Auto${NBSP}: le moteur ne charge la couche d’ébauche MTP que là où elle accélère les réponses sur cette carte (il mesure la liaison au démarrage). Activé la force, Désactivé ne la charge jamais. Le fichier fait 1 Go.`,
    lg17: `Auto${NBSP}: la couche d’ébauche n’est utilisée que là où elle accélère les réponses sur cette carte${NBSP}; le moteur le mesure au démarrage. Le fichier fait 1 Go.`,
    lg18: `Couche d’ébauche${NBSP}: activée.`,
    lg19: `Couche d’ébauche${NBSP}: désactivée. La liaison de cette carte débite {0} Go/s, ce qui est trop peu pour un gain.`,
    lg20: `Couche d’ébauche${NBSP}: désactivée.`,
    lg21: 'Auto (activée quand elle sert)',
  },
  es: {
    lg16: 'Auto: el motor carga la capa de borrador MTP solo donde acelera las respuestas en esta tarjeta (mide el enlace al arrancar). Activada la fuerza, Desactivada no la carga nunca. El archivo es de 1 GB.',
    lg17: 'Auto: la capa de borrador solo se usa donde acelera las respuestas en esta tarjeta; el motor lo mide al arrancar. El archivo es de 1 GB.',
    lg18: 'Capa de borrador: activada.',
    lg19: 'Capa de borrador: desactivada. El enlace de esta tarjeta mueve {0} GB/s, que es muy poco para ganar algo.',
    lg20: 'Capa de borrador: desactivada.',
    lg21: 'Auto (activada cuando compensa)',
  },
  ru: {
    lg16: 'Авто: движок загружает черновой слой MTP только там, где он ускоряет ответы на этой карте (он измеряет канал при запуске). «Вкл.» включает его принудительно, «Выкл.» не загружает никогда. Файл весит 1 ГБ.',
    lg17: 'Авто: черновой слой используется только там, где он ускоряет ответы на этой карте; движок измеряет это при запуске. Файл весит 1 ГБ.',
    lg18: 'Черновой слой: включён.',
    lg19: 'Черновой слой: выключен. Канал этой карты передаёт {0} ГБ/с, для выигрыша этого мало.',
    lg20: 'Черновой слой: выключен.',
    lg21: 'Авто (включается, когда есть выигрыш)',
  },
  pt: {
    lg16: 'Auto: o motor carrega a camada de rascunho MTP só onde ela acelera as respostas nesta placa (ele mede o enlace ao iniciar). Ligado força, Desligado nunca carrega. O arquivo tem 1 GB.',
    lg17: 'Auto: a camada de rascunho só é usada onde acelera as respostas nesta placa; o motor mede isso ao iniciar. O arquivo tem 1 GB.',
    lg18: 'Camada de rascunho: ligada.',
    lg19: 'Camada de rascunho: desligada. O enlace desta placa move {0} GB/s, o que é pouco para ter ganho.',
    lg20: 'Camada de rascunho: desligada.',
    lg21: 'Auto (ligada quando compensa)',
  },
  zh: {
    lg16: '自动：引擎只在 MTP 草稿层能让这块显卡的回答更快时才加载它（启动时会测量连接速度）。“开”强制加载，“关”从不加载。文件大小为 1 GB。',
    lg17: '自动：只有在草稿层能让这块显卡的回答更快时才使用它；引擎会在启动时测量。文件大小为 1 GB。',
    lg18: '草稿层：已开启。',
    lg19: '草稿层：已关闭。这块显卡的连接速度为 {0} GB/s，不足以带来提速。',
    lg20: '草稿层：已关闭。',
    lg21: '自动（有收益时开启）',
  },
  ja: {
    lg16: '自動：このカードで応答が速くなる場合にだけ、エンジンが MTP ドラフト層を読み込みます（起動時にリンク速度を測ります）。「オン」は強制、「オフ」は読み込みません。ファイルは 1 GB です。',
    lg17: '自動：このカードで応答が速くなる場合にだけドラフト層を使います。エンジンが起動時に測ります。ファイルは 1 GB です。',
    lg18: 'ドラフト層：オン。',
    lg19: 'ドラフト層：オフ。このカードのリンクは {0} GB/s で、効果が出るには足りません。',
    lg20: 'ドラフト層：オフ。',
    lg21: '自動（効果があるときだけオン）',
  },
  ko: {
    lg16: '자동: 이 카드에서 응답이 빨라질 때만 엔진이 MTP 초안 레이어를 불러옵니다(시작할 때 링크 속도를 측정합니다). 켬은 강제로 불러오고, 끔은 불러오지 않습니다. 파일은 1GB입니다.',
    lg17: '자동: 이 카드에서 응답이 빨라질 때만 초안 레이어를 사용합니다. 엔진이 시작할 때 이를 측정합니다. 파일은 1GB입니다.',
    lg18: '초안 레이어: 켜짐.',
    lg19: '초안 레이어: 꺼짐. 이 카드의 링크는 {0}GB/s로, 이득을 보기에는 부족합니다.',
    lg20: '초안 레이어: 꺼짐.',
    lg21: '자동(효과가 있을 때 켜짐)',
  },
  he: {
    lg16: 'אוטומטי: המנוע טוען את שכבת הטיוטה MTP רק במקום שבו היא מאיצה תשובות בכרטיס הזה (הוא מודד את החיבור בעת ההפעלה). "פועל" כופה אותה, "כבוי" אף פעם לא טוען אותה. הקובץ הוא 1 GB.',
    lg17: 'אוטומטי: שכבת הטיוטה משמשת רק במקום שבו היא מאיצה תשובות בכרטיס הזה; המנוע מודד זאת בעת ההפעלה. הקובץ הוא 1 GB.',
    lg18: 'שכבת טיוטה: פועלת.',
    lg19: 'שכבת טיוטה: כבויה. החיבור של הכרטיס הזה מעביר {0} GB/s, וזה קטן מדי כדי להרוויח.',
    lg20: 'שכבת טיוטה: כבויה.',
    lg21: 'אוטומטי (פועל כשזה משתלם)',
  },
};
for (const [lang, strings] of Object.entries(add)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  for (const [k, v] of Object.entries(strings)) if (k === 'lg16' || !(k in data)) data[k] = v;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
