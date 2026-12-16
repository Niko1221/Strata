// 0.2.25 Hy4-Flash GGUF in the app: add the strings of the "GGUF · NVIDIA" versions to the gtui-<lang>.json family
// (idempotent: a key already there is kept). node scripts/add-hy4-gguf-strings.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'locales');
const NBSP = ' ';
const add = {
  en: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'Full model',
    hg03: 'Less RAM',
    hg04: 'FP16 is exact and uses more memory for the conversation cache than INT8.',
    hg05: 'This build wants about {0} GB of RAM and this PC has {1} GB: the experts that do not fit are read from the SSD, which is much slower.',
    hg06: 'The less-RAM build needs about {0} GB.',
  },
  de: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'Vollständiges Modell',
    hg03: 'Weniger RAM',
    hg04: 'FP16 ist exakt und braucht für den Gesprächsspeicher mehr Speicher als INT8.',
    hg05: 'Diese Variante braucht etwa {0} GB RAM, und dieser PC hat {1} GB: Die Experten, die nicht hineinpassen, werden von der SSD gelesen, was deutlich langsamer ist.',
    hg06: 'Die Variante mit weniger RAM braucht etwa {0} GB.',
  },
  fr: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'Modèle complet',
    hg03: 'Moins de RAM',
    hg04: `Le FP16 est exact et utilise plus de mémoire que l’INT8 pour la mémoire de conversation.`,
    hg05: `Cette version demande environ {0} Go de RAM et ce PC en a {1} Go${NBSP}: les experts qui ne tiennent pas sont lus depuis le SSD, ce qui est bien plus lent.`,
    hg06: 'La version qui demande moins de RAM en veut environ {0} Go.',
  },
  es: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'Modelo completo',
    hg03: 'Menos RAM',
    hg04: 'FP16 es exacto y usa más memoria que INT8 para la memoria de la conversación.',
    hg05: 'Esta versión necesita unos {0} GB de RAM y este PC tiene {1} GB: los expertos que no caben se leen del SSD, que es mucho más lento.',
    hg06: 'La versión de menos RAM necesita unos {0} GB.',
  },
  ru: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'Полная модель',
    hg03: 'Меньше ОЗУ',
    hg04: 'FP16 точен и занимает под память диалога больше места, чем INT8.',
    hg05: 'Этой версии нужно около {0} ГБ ОЗУ, а на этом компьютере {1} ГБ: эксперты, которые не помещаются, читаются с SSD, и это намного медленнее.',
    hg06: 'Версии с меньшим расходом ОЗУ нужно около {0} ГБ.',
  },
  pt: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'Modelo completo',
    hg03: 'Menos RAM',
    hg04: 'O FP16 é exato e usa mais memória do que o INT8 para a memória da conversa.',
    hg05: 'Esta versão precisa de cerca de {0} GB de RAM e este PC tem {1} GB: os especialistas que não cabem são lidos do SSD, o que é muito mais lento.',
    hg06: 'A versão com menos RAM precisa de cerca de {0} GB.',
  },
  zh: {
    hg01: 'GGUF · NVIDIA',
    hg02: '完整模型',
    hg03: '更省内存',
    hg04: 'FP16 精度无损，对话缓存比 INT8 占用更多内存。',
    hg05: '此版本大约需要 {0} GB 内存，而这台电脑有 {1} GB：放不下的专家层会从固态硬盘读取，速度会慢很多。',
    hg06: '省内存版本大约需要 {0} GB。',
  },
  ja: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'フルモデル',
    hg03: '省メモリ',
    hg04: 'FP16 は正確ですが、会話キャッシュに INT8 より多くのメモリを使います。',
    hg05: 'このバージョンには約 {0} GB の RAM が必要ですが、このパソコンには {1} GB しかありません。収まらないエキスパートは SSD から読み込まれるため、かなり遅くなります。',
    hg06: '省メモリ版には約 {0} GB が必要です。',
  },
  ko: {
    hg01: 'GGUF · NVIDIA',
    hg02: '전체 모델',
    hg03: '더 적은 RAM',
    hg04: 'FP16은 정확하지만 대화 캐시에 INT8보다 더 많은 메모리를 사용합니다.',
    hg05: '이 버전에는 약 {0}GB의 RAM이 필요하지만 이 PC에는 {1}GB가 있습니다. 들어가지 않는 전문가 레이어는 SSD에서 읽으므로 훨씬 느립니다.',
    hg06: 'RAM을 덜 쓰는 버전에는 약 {0}GB가 필요합니다.',
  },
  he: {
    hg01: 'GGUF · NVIDIA',
    hg02: 'המודל המלא',
    hg03: 'פחות זיכרון RAM',
    hg04: 'FP16 מדויק וצורך בזיכרון המטמון של השיחה יותר זיכרון מ-INT8.',
    hg05: 'הגרסה הזאת צריכה בערך {0} GB של RAM, ובמחשב הזה יש {1} GB: המומחים שלא נכנסים נקראים מכונן ה-SSD, וזה איטי הרבה יותר.',
    hg06: 'הגרסה שדורשת פחות RAM צריכה בערך {0} GB.',
  },
};
for (const [lang, strings] of Object.entries(add)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  for (const [k, v] of Object.entries(strings)) if (!(k in data)) data[k] = v;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
