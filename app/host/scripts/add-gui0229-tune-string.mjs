// GUI-0229 A19: the tuning panel's line for a tuning that was measured on an older engine (Control: state hard, reason "settings were tuned on an older engine").
// Adds it to the ten gtui catalogs; a catalog that already has the key is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: ['These settings were tuned on an older engine, so they are not used yet. A short check (about 2 minutes) lets them be used again.'],
  de: ['Diese Einstellungen wurden auf einer älteren Engine abgestimmt und werden deshalb noch nicht verwendet. Eine kurze Prüfung (etwa 2 Minuten) macht sie wieder nutzbar.'],
  es: ['Estos ajustes se optimizaron con un motor anterior, por lo que aún no se usan. Una comprobación breve (unos 2 minutos) permite volver a usarlos.'],
  fr: ['Ces réglages ont été optimisés sur un moteur plus ancien : ils ne sont pas encore utilisés. Une courte vérification (environ 2 minutes) permet de les réutiliser.'],
  pt: ['Estas configurações foram ajustadas em um motor mais antigo, por isso ainda não são usadas. Uma verificação rápida (cerca de 2 minutos) permite usá-las novamente.'],
  ru: ['Эти настройки были подобраны на более старом движке, поэтому пока не используются. Короткая проверка (около 2 минут) позволит снова их применять.'],
  zh: ['这些设置是在较旧的引擎上调优的，因此暂不使用。进行一次简短检查（约 2 分钟）后即可再次使用。'],
  ja: ['この設定は古いエンジンで調整されたため、まだ使われていません。短いチェック（約2分）を行うと、再び使えるようになります。'],
  ko: ['이 설정은 이전 엔진에서 조정되어 아직 사용되지 않습니다. 짧은 확인(약 2분)을 하면 다시 사용할 수 있습니다.'],
  he: ['ההגדרות האלה כוונו על מנוע ישן יותר, ולכן עדיין לא נעשה בהן שימוש. בדיקה קצרה (כ-2 דקות) תאפשר להשתמש בהן שוב.'],
};
const keys = ['q448'];
for (const [lang, texts] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  keys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
