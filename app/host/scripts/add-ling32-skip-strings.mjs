// 0.2.26 Ling-3.2-Air: the Expert skip choice (Off / Medium) of the Ling panel and the settings: lg22 label, lg23 hint, lg24 the choice a hand-written value shows, in the gtui-<lang>.json family.
// node scripts/add-ling32-skip-strings.mjs   (strings are added when missing; "Off" and "Medium" are the app's existing words)
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'locales');
const NBSP = ' ';
const add = {
  en: {
    lg22: 'Expert skip',
    lg23: 'Faster answers with a small cost in accuracy. Off (the default) gives the exact answers. Medium lets the engine skip the experts that matter least for each word it writes: about 1 word in 60 differs. Applies the next time the model loads.',
    lg24: 'Custom (set in the run config)',
  },
  de: {
    lg22: 'Experten überspringen',
    lg23: 'Schnellere Antworten bei leicht geringerer Genauigkeit. Aus (Standard) liefert die exakten Antworten. Mittel lässt die Engine für jedes geschriebene Wort die unwichtigsten Experten weg: etwa 1 Wort von 60 weicht ab. Gilt beim nächsten Laden des Modells.',
    lg24: 'Benutzerdefiniert (in der Startkonfiguration gesetzt)',
  },
  fr: {
    lg22: 'Saut d’experts',
    lg23: `Des réponses plus rapides, au prix d’une légère perte de précision. Désactivé (par défaut) donne les réponses exactes. Moyen laisse le moteur ignorer, pour chaque mot qu’il écrit, les experts qui comptent le moins${NBSP}: environ 1 mot sur 60 diffère. S’applique au prochain chargement du modèle.`,
    lg24: 'Personnalisé (défini dans la configuration de lancement)',
  },
  es: {
    lg22: 'Omitir expertos',
    lg23: 'Respuestas más rápidas con una pequeña pérdida de precisión. Desactivado (el valor predeterminado) da las respuestas exactas. Medio deja que el motor omita los expertos que menos importan para cada palabra que escribe: cambia aproximadamente 1 palabra de cada 60. Se aplica la próxima vez que se cargue el modelo.',
    lg24: 'Personalizado (definido en la configuración de ejecución)',
  },
  ru: {
    lg22: 'Пропуск экспертов',
    lg23: 'Ответы быстрее, точность немного ниже. «Выкл.» (по умолчанию) даёт точные ответы. «Средний» позволяет движку пропускать наименее важных экспертов для каждого записываемого слова: отличается примерно 1 слово из 60. Применяется при следующей загрузке модели.',
    lg24: 'Особый (задан в конфигурации запуска)',
  },
  pt: {
    lg22: 'Saltar especialistas',
    lg23: 'Respostas mais rápidas, com uma pequena perda de precisão. Desativado (o padrão) dá as respostas exatas. Médio deixa o motor saltar os especialistas que menos contam para cada palavra que escreve: cerca de 1 palavra em 60 muda. Aplica-se na próxima vez que o modelo for carregado.',
    lg24: 'Personalizado (definido na configuração de execução)',
  },
  zh: {
    lg22: '跳过专家',
    lg23: '回答更快，准确度略有下降。关闭（默认）给出完全一致的回答。“中”会让引擎在生成每个词时跳过最不重要的专家：大约每 60 个词有 1 个不同。下次加载模型时生效。',
    lg24: '自定义（在运行配置中设置）',
  },
  ja: {
    lg22: 'エキスパートのスキップ',
    lg23: '回答が速くなる代わりに、精度がわずかに下がります。オフ（既定）では正確な回答になります。「中」は、エンジンが書き出す単語ごとに重要度の低いエキスパートを飛ばします。約 60 語に 1 語が変わります。次にモデルを読み込むときに反映されます。',
    lg24: 'カスタム（実行設定で指定）',
  },
  ko: {
    lg22: '전문가 건너뛰기',
    lg23: '정확도는 조금 낮아지지만 답이 더 빨라집니다. 끔(기본값)은 정확한 답을 냅니다. 보통은 엔진이 단어를 쓸 때마다 가장 덜 중요한 전문가를 건너뜁니다. 약 60단어 중 1단어가 달라집니다. 다음에 모델을 불러올 때 적용됩니다.',
    lg24: '사용자 지정(실행 설정에서 지정됨)',
  },
  he: {
    lg22: 'דילוג על מומחים',
    lg23: 'תשובות מהירות יותר במחיר פגיעה קטנה בדיוק. כבוי (ברירת המחדל) נותן את התשובות המדויקות. בינוני מאפשר למנוע לדלג על המומחים הפחות חשובים לכל מילה שהוא כותב: בערך מילה אחת מתוך 60 שונה. חל בפעם הבאה שהמודל נטען.',
    lg24: 'מותאם אישית (נקבע בתצורת ההרצה)',
  },
};
for (const [lang, strings] of Object.entries(add)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  for (const [k, v] of Object.entries(strings)) if (!(k in data)) data[k] = v;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
