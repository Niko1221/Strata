/** The level of the menu "Reasoning effort" as the word for `reasoning_effort` that this model knows. */
import { dsv41EffortWord, isDsv41Instance } from './dsv41.mjs';
import { glimmerEffortWord, isGlimmerInstance } from './glimmer.mjs';
import { hy41EffortWord } from './hy4.mjs';
import { isLing32Instance, ling32EffortWord } from './ling32.mjs';
import { isNemochonkInstance, nemochonkEffortWord } from './nemochonk.mjs';
import { isQwen4Instance, qwen4EffortWord } from './qwen4.mjs';

export function effortWord(instance, thinking) {
  const level = String(thinking).toLowerCase(), named = pattern => pattern.test(String(instance.model ?? instance.apiModelId ?? ''));
  if (isQwen4Instance(instance)) return qwen4EffortWord(level);
  if (isDsv41Instance(instance)) return dsv41EffortWord(level);
  if (isGlimmerInstance(instance)) return glimmerEffortWord(level);
  if (isNemochonkInstance(instance)) return nemochonkEffortWord(level);
  if (isLing32Instance(instance)) return ling32EffortWord(level);
  if (instance.arch === 'hy4-flash' || named(/^hy4\.1-flash/i)) return hy41EffortWord(level, instance);
  if (instance.arch === 'hy4flash' || named(/^hy4-flash/i)) return { off: 'none', max: 'max', xhigh: 'max' }[level] ?? 'high';
  if (instance.arch === 'inkling2_loop' || named(/^inkling-2-mini/i)) return { off: 'none', xhigh: 'max' }[level] ?? level;
  return { off: 'none', max: 'high', xhigh: 'high' }[level] ?? level;
}
