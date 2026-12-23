/**
 * DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) catalog, ordering, effort, and Vision helpers for WebUI.
 *
 * `DSV41_ROW_KEYS` is pinned against `terminal/strata_control/dsv41_fit.py` by `app/host/tests/dsv41-catalog.test.mjs`.
 */
export const DSV41_FAMILY_ID = 'deepseek41';

export const DSV41_ROW_KEYS = [
  'build', 'label', 'size_gib', 'recommended', 'recommended_build', 'mode', 'words', 'placement', 'unified',
  'context', 'contexts', 'parallel', 'parallel_choices', 'parallel_max',
  'dspark', 'dspark_mode', 'suffix', 'engram_format',
  'vision', 'vision_device', 'vision_ram_gib',
  'effort_levels', 'default_effort', 'feasible', 'min_vram_gb',
  'backend', 'shipped', 'backend_words', 'cards',
] as const;

export const DSV41_ORDER = [
  'GSQ-RCO-IQ1_S',
  'GSQ-RCO-IQ1_M',
  'GSQ-RCO-IQ2_XXS',
] as const;

export const DSV41_EFFORT_MENU = ['Off', 'Low', 'Medium', 'High', 'Max'];
export const DSV41_DEFAULT_EFFORT_MENU = 'High';
export const DSV41_EFFORT_CHOICES: { value: string; label: string }[] = [
  { value: 'none', label: 'Off (chat mode)' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High (default)' },
  { value: 'max', label: 'Max' },
];

export const DSV41_PARALLEL_CHOICES: readonly number[] = Object.freeze([1, 2, 4, 8]);
export const DSV41_VISION_GIB = 0.48;
export const DSV41_VISION_GPU_MIN_GB = 23.5;

export interface Dsv41PicturesCard {
  vram_gb?: number | null;
  uma?: boolean;
  unified_gb?: number | null;
  vendor?: string | null;
}

export function dsv41PicturesDevice(
  card: Dsv41PicturesCard | null | undefined,
  choice?: string | null,
  unified?: boolean | null,
): 'cpu' | 'gpu' {
  if (choice === 'cpu' || choice === 'gpu') return choice;
  if (unified === true || card?.uma === true || Number(card?.unified_gb) > 0 || String(card?.vendor ?? '').toLowerCase() === 'apple') {
    return 'gpu';
  }
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram >= DSV41_VISION_GPU_MIN_GB ? 'gpu' : 'cpu';
}

export function dsv41Rank(model: string, offered?: boolean): number {
  if (offered === false) return 30;
  const i = DSV41_ORDER.indexOf(String(model).toUpperCase() as typeof DSV41_ORDER[number]);
  return i >= 0 ? i : 20;
}

export function orderDsv41Sizes<T extends { model: string; offered?: boolean; installed?: boolean; custom?: boolean }>(sizes: T[]): T[] {
  const rank = (s: T) => (s.custom ? 40 : dsv41Rank(s.model, s.offered));
  return sizes.map((s, i) => ({ s, i })).sort((a, b) => rank(a.s) - rank(b.s) || a.i - b.i).map(x => x.s);
}

const DSV41_LABELS: Record<string, string> = {
  'GSQ-RCO-IQ1_S': 'GSQ-RCO IQ1_S (1.50 bpw)',
  'GSQ-RCO-IQ1_M': 'GSQ-RCO IQ1_M (1.75 bpw)',
  'GSQ-RCO-IQ2_XXS': 'GSQ-RCO IQ2_XXS (2.00 bpw)',
};

export function dsv41VersionLabel(model: string): string {
  const key = String(model).toUpperCase();
  if (DSV41_LABELS[key]) return DSV41_LABELS[key];
  const m = /^GSQ-RCO-(1\.25|1\.5|1\.75|2\.0|2\.25)$/i.exec(String(model));
  if (m) return `GSQ-RCO ${m[1]} bpw`;
  return model;
}

export interface Dsv41SizeLike {
  offered?: boolean;
  offered_note?: string | null;
  installed?: boolean;
  dsv41?: { shipped?: boolean; backend_words?: string | null } | null;
}

export const dsv41NotOffered = (size: Dsv41SizeLike | null | undefined): boolean =>
  !!size && (size.offered === false || size.dsv41?.shipped === false);

export const dsv41NotOfferedNote = (size: Dsv41SizeLike | null | undefined): string | null =>
  dsv41NotOffered(size)
    ? (size?.offered_note || size?.dsv41?.backend_words || 'DeepSeek-V4.1-Flash-1214 has no engine for this computer in this release yet.')
    : null;

export function withoutUnofferedDsv41<G extends { family: string; sizes: Dsv41SizeLike[] }>(groups: G[]): G[] {
  return groups.flatMap(g => {
    if (g.family !== DSV41_FAMILY_ID) return [g];
    const sizes = g.sizes.filter(s => !dsv41NotOffered(s) || s.installed === true);
    return sizes.length ? [{ ...g, sizes }] : [];
  });
}
