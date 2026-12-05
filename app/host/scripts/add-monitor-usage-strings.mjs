// fl34–fl38: the Monitor phase lines of the native engine (native-monitor.ts), the day tooltip of the usage heatmap (UsageDashboard.tsx) and the engine download line (EngineFirstRun.tsx).
// They reached tr() but had no key, so every language showed them in English. Adds them to the ten files catalogs; an id already there is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  fl34: { en: 'Generating a reply', de: 'Antwort wird erzeugt', es: 'Generando una respuesta', fr: 'Génération d’une réponse', pt: 'Gerando uma resposta', ru: 'Создаётся ответ', zh: '正在生成回复', ja: '返信を生成中', ko: '답변 생성 중', he: 'יוצר תשובה' },
  fl35: { en: 'Reading your message', de: 'Ihre Nachricht wird gelesen', es: 'Leyendo tu mensaje', fr: 'Lecture de votre message', pt: 'Lendo sua mensagem', ru: 'Чтение вашего сообщения', zh: '正在读取你的消息', ja: 'メッセージを読み込み中', ko: '메시지를 읽는 중', he: 'קורא את ההודעה שלך' },
  fl36: { en: 'Model unavailable', de: 'Modell nicht verfügbar', es: 'Modelo no disponible', fr: 'Modèle indisponible', pt: 'Modelo indisponível', ru: 'Модель недоступна', zh: '模型不可用', ja: 'モデルを使用できません', ko: '모델을 사용할 수 없음', he: 'המודל אינו זמין' },
  fl37: { en: '{0}: {1} messages', de: '{0}: {1} Nachrichten', es: '{0}: {1} mensajes', fr: '{0} : {1} messages', pt: '{0}: {1} mensagens', ru: '{0}: сообщений: {1}', zh: '{0}：{1} 条消息', ja: '{0}：{1} 件のメッセージ', ko: '{0}: 메시지 {1}개', he: '{0}: {1} הודעות' },
  fl38: { en: '{0} of {1} MB', de: '{0} von {1} MB', es: '{0} de {1} MB', fr: '{0} sur {1} Mo', pt: '{0} de {1} MB', ru: '{0} из {1} МБ', zh: '{0} / {1} MB', ja: '{0} / {1} MB', ko: '{0} / {1} MB', he: '{0} מתוך {1} MB' },
};
for (const lang of ['en', 'de', 'es', 'fr', 'pt', 'ru', 'zh', 'ja', 'ko', 'he']) {
  const file = join(dir, `files-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  for (const [id, text] of Object.entries(words)) if (!(id in data)) data[id] = text[lang];
  writeFileSync(file, JSON.stringify(data, null, 1).replace(/\n/g, '\r\n') + '\r\n');
}
console.log('ok');
