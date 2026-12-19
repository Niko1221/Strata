// 0.2.35 NemoChonk-Nano-95B-A7B: the two sentences the host writes for it (the Effort by default hint of its settings and the DMTP5 drafter hint), nc01 and nc02, in the gtui-<lang>.json family.
// node scripts/add-nemochonk-strings.mjs   (strings are added when missing; the names of the model and of its files stay as they are)
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'locales');
const add = {
  en: {
    nc01: 'How hard NemoChonk-Nano-95B-A7B thinks when a request says nothing (the Reasoning menu of a chat does). High is the model’s own default. Off leaves the reasoning setting out and answers straight away; Low is quick; Max is the most thorough and needs room for long answers.',
    nc02: 'DMTP5 is NemoChonk-Nano-95B-A7B’s drafter: a 1.00 GB file (NemoChonk-Nano-95B-A7B-DMTP5.strata) that setup downloads beside the model and the engine loads at the start. Auto and On draft with it, Off never loads it.',
  },
  de: {
    nc01: 'Wie gründlich NemoChonk-Nano-95B-A7B nachdenkt, wenn eine Anfrage nichts dazu sagt (das Denken-Menü eines Chats tut es). Hoch ist der eigene Standard des Modells. Aus lässt die Denk-Einstellung weg und antwortet sofort; Niedrig ist schnell; Max ist am gründlichsten und braucht Platz für lange Antworten.',
    nc02: 'DMTP5 ist der Entwurfsmodus von NemoChonk-Nano-95B-A7B: eine 1,00-GB-Datei (NemoChonk-Nano-95B-A7B-DMTP5.strata), die die Einrichtung neben dem Modell herunterlädt und die die Engine beim Start lädt. Auto und Ein entwerfen damit, Aus lädt sie nie.',
  },
  fr: {
    nc01: 'Le niveau de réflexion de NemoChonk-Nano-95B-A7B quand une requête n’en dit rien (le menu Raisonnement d’une conversation, lui, le dit). Élevé est le réglage propre au modèle. Désactivé omet le réglage de raisonnement et répond tout de suite ; Faible est rapide ; Max est le plus approfondi et demande de la place pour de longues réponses.',
    nc02: 'DMTP5 est le brouillon de NemoChonk-Nano-95B-A7B : un fichier de 1,00 Go (NemoChonk-Nano-95B-A7B-DMTP5.strata) que l’installation télécharge à côté du modèle et que le moteur charge au démarrage. Auto et Activé s’en servent pour rédiger à l’avance, Désactivé ne le charge jamais.',
  },
  es: {
    nc01: 'Cuánto piensa NemoChonk-Nano-95B-A7B cuando una petición no dice nada (el menú Razonamiento de un chat sí lo dice). Alto es el valor propio del modelo. Desactivado omite el ajuste de razonamiento y responde de inmediato; Bajo es rápido; Máx es lo más minucioso y necesita espacio para respuestas largas.',
    nc02: 'DMTP5 es el borrador de NemoChonk-Nano-95B-A7B: un archivo de 1,00 GB (NemoChonk-Nano-95B-A7B-DMTP5.strata) que la instalación descarga junto al modelo y que el motor carga al arrancar. Auto y Activado redactan con él por adelantado, Desactivado nunca lo carga.',
  },
  ru: {
    nc01: 'Насколько глубоко NemoChonk-Nano-95B-A7B размышляет, если запрос об этом ничего не говорит (меню «Рассуждение» в чате говорит). «Высокий» — собственное значение модели. «Выкл.» не передаёт настройку рассуждения и отвечает сразу; «Низкий» — быстро; «Макс.» — самый тщательный, нужно место для длинных ответов.',
    nc02: 'DMTP5 — черновик NemoChonk-Nano-95B-A7B: файл 1,00 ГБ (NemoChonk-Nano-95B-A7B-DMTP5.strata), который установка скачивает рядом с моделью, а движок загружает при запуске. «Авто» и «Вкл.» используют его, «Выкл.» никогда не загружает.',
  },
  pt: {
    nc01: 'O quanto o NemoChonk-Nano-95B-A7B pensa quando um pedido não diz nada (o menu Raciocínio de uma conversa diz). Alto é o padrão do próprio modelo. Desativado omite o ajuste de raciocínio e responde logo; Baixo é rápido; Máx. é o mais minucioso e precisa de espaço para respostas longas.',
    nc02: 'O DMTP5 é o rascunho do NemoChonk-Nano-95B-A7B: um arquivo de 1,00 GB (NemoChonk-Nano-95B-A7B-DMTP5.strata) que a instalação baixa junto do modelo e que o motor carrega ao iniciar. Auto e Ativado redigem com ele de antemão, Desativado nunca o carrega.',
  },
  zh: {
    nc01: '当请求没有指定时，NemoChonk-Nano-95B-A7B 思考的深度（聊天中的“推理”菜单会指定）。“高”是模型自带的默认值。“关”不发送推理设置，直接作答；“低”很快；“最高”最为周全，需要为长答案留出空间。',
    nc02: 'DMTP5 是 NemoChonk-Nano-95B-A7B 的草稿模型：一个 1.00 GB 的文件（NemoChonk-Nano-95B-A7B-DMTP5.strata），安装程序会把它下载到模型旁边，引擎在启动时加载。“自动”和“开”会使用它起草，“关”则从不加载。',
  },
  ja: {
    nc01: 'リクエストが何も指定しないときに NemoChonk-Nano-95B-A7B がどれだけ深く考えるか（チャットの「推論」メニューは指定します）。「高」はモデル自身の既定です。「オフ」は推論の設定を送らずにすぐ答えます。「低」は速く、「最大」は最も丁寧で、長い回答の余地が必要です。',
    nc02: 'DMTP5 は NemoChonk-Nano-95B-A7B の下書きモデルです。1.00 GB のファイル（NemoChonk-Nano-95B-A7B-DMTP5.strata）で、セットアップがモデルの隣にダウンロードし、エンジンが起動時に読み込みます。「自動」と「オン」はこれで下書きし、「オフ」は読み込みません。',
  },
  ko: {
    nc01: '요청에 아무 지정이 없을 때 NemoChonk-Nano-95B-A7B가 얼마나 깊이 생각하는지입니다(채팅의 추론 메뉴는 지정합니다). 높음은 모델 자체의 기본값입니다. 끔은 추론 설정을 보내지 않고 바로 답하며, 낮음은 빠르고, 최대는 가장 꼼꼼하지만 긴 답을 위한 여유가 필요합니다.',
    nc02: 'DMTP5는 NemoChonk-Nano-95B-A7B의 초안 모델입니다. 1.00 GB 파일(NemoChonk-Nano-95B-A7B-DMTP5.strata)이며 설정 과정에서 모델 옆에 내려받고 엔진이 시작할 때 불러옵니다. 자동과 켬은 이것으로 초안을 만들고, 끔은 불러오지 않습니다.',
  },
  he: {
    nc01: 'כמה עמוק NemoChonk-Nano-95B-A7B חושב כשבקשה לא אומרת דבר (תפריט ההנמקה של שיחה כן אומר). גבוה הוא ברירת המחדל של המודל עצמו. כבוי משמיט את הגדרת ההנמקה ועונה מיד; נמוך הוא מהיר; מרבי הוא המעמיק ביותר וזקוק למקום לתשובות ארוכות.',
    nc02: 'DMTP5 הוא מנסח הטיוטות של NemoChonk-Nano-95B-A7B: קובץ של 1.00 GB (NemoChonk-Nano-95B-A7B-DMTP5.strata) שההתקנה מורידה לצד המודל והמנוע טוען בהפעלה. אוטומטי ופועל מנסחים איתו מראש, כבוי לעולם לא טוען אותו.',
  },
};
for (const [lang, strings] of Object.entries(add)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  for (const [k, v] of Object.entries(strings)) if (!(k in data)) data[k] = v;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
