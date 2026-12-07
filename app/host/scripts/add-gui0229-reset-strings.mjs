// GUI-0229 A9: "Reset this model's settings": the button and its confirm dialog (the plan text itself is Control's).
// Adds them to the ten gtui catalogs; a catalog that already has a key is left alone.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: ['Reset settings', "Reset this model's settings?", 'Keep my settings', 'Reset and prepare again', 'Checking what a reset changes…', 'Your model files stay on this computer.'],
  de: ['Einstellungen zurücksetzen', 'Einstellungen dieses Modells zurücksetzen?', 'Meine Einstellungen behalten', 'Zurücksetzen und neu vorbereiten', 'Es wird geprüft, was ein Zurücksetzen ändert…', 'Ihre Modelldateien bleiben auf diesem Computer.'],
  es: ['Restablecer ajustes', '¿Restablecer los ajustes de este modelo?', 'Conservar mis ajustes', 'Restablecer y preparar de nuevo', 'Comprobando qué cambia un restablecimiento…', 'Los archivos de tu modelo se quedan en este equipo.'],
  fr: ['Réinitialiser les réglages', 'Réinitialiser les réglages de ce modèle ?', 'Garder mes réglages', 'Réinitialiser et préparer à nouveau', 'Vérification de ce que change une réinitialisation…', 'Les fichiers de votre modèle restent sur cet ordinateur.'],
  pt: ['Redefinir configurações', 'Redefinir as configurações deste modelo?', 'Manter minhas configurações', 'Redefinir e preparar de novo', 'Verificando o que uma redefinição altera…', 'Os arquivos do seu modelo permanecem neste computador.'],
  ru: ['Сбросить настройки', 'Сбросить настройки этой модели?', 'Оставить мои настройки', 'Сбросить и подготовить заново', 'Проверяем, что изменит сброс…', 'Файлы вашей модели остаются на этом компьютере.'],
  zh: ['重置设置', '重置此模型的设置？', '保留我的设置', '重置并重新准备', '正在检查重置会更改什么…', '您的模型文件会保留在这台电脑上。'],
  ja: ['設定をリセット', 'このモデルの設定をリセットしますか？', '設定を保持する', 'リセットして再準備', 'リセットで変わる内容を確認しています…', 'モデルファイルはこのコンピューターに残ります。'],
  ko: ['설정 초기화', '이 모델의 설정을 초기화할까요?', '내 설정 유지', '초기화하고 다시 준비', '초기화로 바뀌는 내용을 확인하는 중…', '모델 파일은 이 컴퓨터에 그대로 남습니다.'],
  he: ['אפס הגדרות', 'לאפס את ההגדרות של מודל זה?', 'השאר את ההגדרות שלי', 'אפס והכן מחדש', 'בודק מה האיפוס משנה…', 'קובצי המודל שלך נשארים במחשב זה.'],
};
const keys = ['q449', 'q450', 'q451', 'q452', 'q453', 'q454'];
for (const [lang, texts] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  keys.forEach((key, i) => { if (!(key in data)) data[key] = texts[i]; });
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
