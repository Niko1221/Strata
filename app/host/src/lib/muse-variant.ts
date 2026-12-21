export const DSV41 = 'dsv41-1214';
export const DSV41_LABEL = 'DeepSeek V4.1 Flash · 1214';
export const Q8_PRESET = 'moe4-q8_0';
export const Q8_ROUTE = Q8_PRESET + '-julietta';
export const Q8_DRAFT = Q8_PRESET + '-draft';
export const Q8_BOTH = Q8_ROUTE + '-draft';
export const Q8_LABEL = 'MoE-4 · Q8_0 · isichan-ai';

export function museVariant(options: string[], chosen: string, propose: boolean) {
  const variants = options.filter(value => !value.endsWith('-draft'));
  const variant = variants.includes(chosen) ? chosen : variants[0] ?? '';
  const q8 = variant === Q8_PRESET || variant === Q8_ROUTE;
  const routed = variant === 'julietta' || variant === Q8_ROUTE;
  // Only Q8 keeps all four experts. The Q4 Top-3 route still excludes draft.
  const available = variant !== DSV41 && variant !== 'julietta' && options.includes(variant + '-draft');
  const draft = variant !== DSV41 && variant !== 'julietta' && (!q8 || (available && chosen === variant)) && propose;
  return { variants, variant, q8, routed, available, draft, key: draft ? variant + '-draft' : variant };
}
