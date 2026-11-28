import { LANGUAGES, type Language } from './i18n';

/** Chinese written in Traditional characters: Taiwan, Hong Kong and Macau, or an explicit Hant script tag. */
const TRADITIONAL_CHINESE = /^zh[-_](tw|hk|mo|hant)(?:[-_]|$)/;

/**
 * The first start (nothing saved yet) opens in the language of the computer (#3723): the first of the browser's preferred languages that
 * Strata has. "pt-BR" is Portuguese, "zh-TW" / "zh-HK" / "zh-Hant" are Traditional Chinese, other "zh" tags are Simplified Chinese.
 * Null when none of them is offered.
 */
export function detectLanguage(tags: readonly string[] | null | undefined): Language | null {
  for (const raw of tags ?? []) {
    const tag = String(raw).toLowerCase();
    if (TRADITIONAL_CHINESE.test(tag)) return 'zh-TW';
    const base = tag.split(/[-_]/)[0];
    const found = LANGUAGES.find(l => l.value === base);
    if (found) return found.value;
  }
  return null;
}
