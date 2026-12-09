// q440: the popover after "Loop (2 steps)" on the Models page (Qwen4-35B-A3B only; NativeModels.tsx LOOP_INFO).
// Adds it to the ten gtui catalogs; a catalog that already has q440 is left alone.  node scripts/add-qwen4-loop-info-string.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(import.meta.dirname, '..', 'src', 'locales');
const words = {
  en: 'Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking.',
  de: 'Ein Looped Transformer durchläuft jedes Wort zweimal. Die Leistung ist langsamer, aber die Qualität der Antwort ist höher, bei deutlich weniger Denken.',
  es: 'Un transformador en bucle recorre cada palabra dos veces. El rendimiento será más lento, pero la calidad de la respuesta será mayor con mucho menos razonamiento.',
  fr: 'Un transformeur bouclé passe deux fois sur chaque mot. Les performances sont plus lentes, mais la qualité de la réponse est meilleure avec beaucoup moins de réflexion.',
  pt: 'Um transformer em loop percorre cada palavra duas vezes. O desempenho será mais lento, mas a qualidade da resposta será maior, com muito menos raciocínio.',
  ru: 'Зацикленный трансформер проходит по каждому слову дважды. Скорость будет ниже, но качество ответа выше, а рассуждений требуется гораздо меньше.',
  zh: '循环式 Transformer 会对每个词处理两遍。速度会更慢，但回答质量更高，所需的思考也少得多。',
  ja: 'ループ型トランスフォーマーは各単語を 2 回処理します。速度は遅くなりますが、思考量がはるかに少なくても回答の品質が高くなります。',
  ko: '루프형 트랜스포머는 각 단어를 두 번 처리합니다. 속도는 느려지지만 훨씬 적은 사고로도 응답 품질이 더 높아집니다.',
  he: 'טרנספורמר מלולב עובר על כל מילה פעמיים. הביצועים איטיים יותר, אך איכות התשובה גבוהה יותר עם הרבה פחות חשיבה.',
};
for (const [lang, text] of Object.entries(words)) {
  const file = join(dir, `gtui-${lang}.json`);
  const data = JSON.parse(readFileSync(file, 'utf8'));
  if (!('q440' in data)) data.q440 = text;
  writeFileSync(file, JSON.stringify(data, null, 1) + '\n');
}
console.log('ok');
