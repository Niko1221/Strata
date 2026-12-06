// q430 (the fp8 line of the K/V format hints) said "like int8, new, NVIDIA first"; Q4-KV's final data: "like int8, slightly less exact; NVIDIA first".
// Rewrites q430 in the nine other languages (English is edited by hand with the screen text); add-qwen4-strings.mjs carries the same words for a fresh run.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  de: 'fp8: wie int8, etwas weniger genau; zuerst für NVIDIA.',
  es: 'fp8: como int8, algo menos exacto; primero para NVIDIA.',
  fr: 'fp8 : comme int8, un peu moins précis ; d’abord pour NVIDIA.',
  pt: 'fp8: como o int8, um pouco menos exato; primeiro para NVIDIA.',
  ru: 'fp8: как int8, чуть менее точный; сначала для NVIDIA.',
  zh: 'fp8：类似 int8，精度略低；优先支持 NVIDIA。',
  ja: 'fp8：int8 に近い形式で、精度はやや下がります。まず NVIDIA 向けです。',
  ko: 'fp8: int8과 비슷하지만 정확도가 약간 낮습니다. NVIDIA를 우선 지원합니다.',
  he: 'fp8: כמו int8, מעט פחות מדויק; קודם כל ל-NVIDIA.',
};
for (const [lang, text] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  data.q430 = lang === 'fr' ? text.replace(/(?<=\S) ([;:?!])/g, ' $1') : text;      // French: a no-break space before ; : ? ! (tests/french-typography-all.test.mjs)
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
