/**
 * Meta Muse-Glimmer 1.5 30B (`strata-glimmer`) catalog, ordering, effort, and Vision helpers for WebUI.
 *
 * Ordering policy: ISTA-DASLab (GSQ-RCO IQ2_XS..IQ3_S) -> Unsloth (NVFP4, UD-Q4_K_XL, UD-IQ4_XS, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16) -> Meta official (INT4-Q4_K).
 * `GLIMMER_ROW_KEYS` is pinned against `terminal/strata_control/glimmer_fit.py` by `app/host/tests/glimmer-catalog.test.mjs`.
 */
export const GLIMMER_FAMILY_ID = 'glimmer';

export const GLIMMER_ROW_KEYS = [
  'build', 'recommended', 'recommended_build', 'mode', 'words', 'placement', 'unified',
  'context', 'contexts', 'parallel', 'parallel_choices', 'parallel_max',
  'kv', 'kv_choices', 'dflash', 'suffix', 'host_selector',
  'vision', 'vision_device', 'vision_ram_gib',
  'effort_levels', 'default_effort', 'feasible',
  'backend', 'shipped', 'backend_words', 'cards',
] as const;

export const GLIMMER_ORDER = [
  'GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S',
  'NVFP4', 'UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16',
  'INT4-Q4_K',
  'GSQ-RCO-CHIPS-IQ2_XS', 'GSQ-RCO-CHIPS-IQ2_S', 'GSQ-RCO-CHIPS-IQ3_XXS', 'GSQ-RCO-CHIPS-IQ3_S',
  'CHIPS-NVFP4', 'CHIPS-UD-Q4_K_XL', 'CHIPS-UD-IQ4_XS', 'CHIPS-UD-Q5_K_XL', 'CHIPS-UD-Q6_K_XL', 'CHIPS-Q8_0', 'CHIPS-BF16',
  'GSQ-RCO-JA-EN-IQ2_XS', 'GSQ-RCO-JA-EN-IQ2_S', 'GSQ-RCO-JA-EN-IQ3_XXS', 'GSQ-RCO-JA-EN-IQ3_S',
  'JA-EN-IQ2_M', 'JA-EN-DYN-Q3_K_XL', 'JA-EN-QAT-Q4_K', 'JA-EN-DYN-Q5_K_XL', 'JA-EN-Q8_0',
] as const;

export const GLIMMER_EFFORT_MENU = ['Low', 'Medium', 'High', 'X-High'];
export const GLIMMER_DEFAULT_EFFORT_MENU = 'X-High';
export const GLIMMER_EFFORT_CHOICES: { value: string; label: string }[] = [
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'xhigh', label: 'X-High (default)' },
];

export const GLIMMER_PARALLEL_CHOICES: readonly number[] = Object.freeze([1, 2, 4, 8, 16, 32, 64]);
export const GLIMMER_KV_CHOICES = ['auto', 'fp16', 'q8_0', 'q5_0', 'q4_1', 'nvfp4', 'q4_0'] as const;
export const GLIMMER_VISION_GIB = 1.91;
export const GLIMMER_VISION_GPU_MIN_GB = 23.5;

export interface GlimmerPicturesCard {
  vram_gb?: number | null;
  uma?: boolean;
  unified_gb?: number | null;
  vendor?: string | null;
}

export function glimmerPicturesDevice(
  card: GlimmerPicturesCard | null | undefined,
  choice?: string | null,
  unified?: boolean | null,
): 'cpu' | 'gpu' {
  if (choice === 'cpu' || choice === 'gpu') return choice;
  if (unified === true || card?.uma === true || Number(card?.unified_gb) > 0 || String(card?.vendor ?? '').toLowerCase() === 'apple') {
    return 'gpu';
  }
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram >= GLIMMER_VISION_GPU_MIN_GB ? 'gpu' : 'cpu';
}

export function glimmerRank(model: string, offered?: boolean): number {
  if (offered === false) return 44;
  const i = GLIMMER_ORDER.indexOf(String(model).toUpperCase() as typeof GLIMMER_ORDER[number]);
  if (i >= 0) return i;
  if (/^GSQ-RCO-CHIPS-/i.test(model)) return 16;
  if (/^CHIPS-/i.test(model)) return 24;
  if (/^GSQ-RCO-JA-EN-/i.test(model)) return 28;
  if (/^JA-EN-/i.test(model)) return 34;
  if (/^GSQ-RCO-/i.test(model)) return 4;
  if (/^(?:UD-|NVFP4|Q8_0|BF16)/i.test(model)) return 11;
  return 38;
}

export function orderGlimmerSizes<T extends { model: string; offered?: boolean; installed?: boolean; custom?: boolean }>(sizes: T[]): T[] {
  const rank = (s: T) => (s.custom ? 45 : glimmerRank(s.model, s.offered));
  return sizes.map((s, i) => ({ s, i })).sort((a, b) => rank(a.s) - rank(b.s) || a.i - b.i).map(x => x.s);
}

export function glimmerVersionLabel(model: string): string {
  if (/^GSQ-RCO-CHiPS-/i.test(model)) return `Kujirachan CHiPS · GSQ-RCO ${model.replace(/^GSQ-RCO-CHiPS-/i, '')}`;
  if (/^CHiPS-/i.test(model)) return `Kujirachan CHiPS · ${model.replace(/^CHiPS-/i, '')}`;
  if (/^GSQ-RCO-JA-EN-/i.test(model)) return `uep1up JA-EN · GSQ-RCO ${model.replace(/^GSQ-RCO-JA-EN-/i, '')}`;
  if (/^JA-EN-/i.test(model)) return `uep1up JA-EN · ${model.replace(/^JA-EN-/i, '')}`;
  if (/^GSQ-RCO-/i.test(model)) return `GSQ-RCO · ${model.replace(/^GSQ-RCO-/i, '')}`;
  if (/^INT4-Q4_K$/i.test(model)) return 'Meta · INT4-Q4_K';
  if (/^(?:NVFP4|UD-|Q8_0|BF16)/i.test(model)) return `Unsloth · ${model}`;
  return model;
}

export interface GlimmerSizeLike {
  offered?: boolean;
  offered_note?: string | null;
  installed?: boolean;
  glimmer?: { shipped?: boolean; backend_words?: string | null } | null;
}

export const glimmerNotOffered = (size: GlimmerSizeLike | null | undefined): boolean =>
  !!size && (size.offered === false || size.glimmer?.shipped === false);

export const glimmerNotOfferedNote = (size: GlimmerSizeLike | null | undefined): string | null =>
  glimmerNotOffered(size)
    ? (size?.offered_note || size?.glimmer?.backend_words || 'Meta Muse-Glimmer 1.5 30B has no engine for this computer in this release yet.')
    : null;

export function withoutUnofferedGlimmer<G extends { family: string; sizes: GlimmerSizeLike[] }>(groups: G[]): G[] {
  return groups.flatMap(g => {
    if (g.family !== GLIMMER_FAMILY_ID) return [g];
    const sizes = g.sizes.filter(s => !glimmerNotOffered(s) || s.installed === true);
    return sizes.length ? [{ ...g, sizes }] : [];
  });
}
