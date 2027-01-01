/**
 * NemoChonk-Nano-95B-A7B in the catalog Control hands the app (terminal/tools/strata_mcp.py): every size carries a `nemochonk` row (nemochonk_fit_row: where the experts go on this PC) and, on a
 * computer whose backend this release ships no engine for, `offered: false` with `offered_note` (nemochonk_family.SHIPPED_BACKENDS is the one switch). Such a size is not offered: the Models page
 * shows it greyed with the note and no Load / Download, the setup screen leaves it out, and the host refuses an install or a load of it (server/engine-version.mjs engineRefusal).
 * NEMOCHONK_ROW_KEYS is the row's key list as strata_mcp.py writes it; tests/nemochonk-catalog.test.mjs compares the two so they cannot drift.
 */
export const NEMOCHONK_FAMILY_ID = 'nemochonk';

/** Kujirachan CHiPS-Abliterated .strata packs (exact same sizes as official Ultra/Compact; share DMTP5, Vision, and tokenizer). */
export const NEMOCHONK_CHIPS_MODELS = ['CHiPS-Ultra', 'CHiPS-Compact'] as const;
export const NEMOCHONK_CHIPS_META = {
  'CHiPS-Ultra': { file: 'NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata', bytes: 50_699_124_736, gib: 47.22 },
  'CHiPS-Compact': { file: 'NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Compact.strata', bytes: 38_153_666_560, gib: 35.53 },
} as const;
export const isNemochonkChipsModel = (model: string | null | undefined): boolean =>
  !!model && (NEMOCHONK_CHIPS_MODELS as readonly string[]).includes(model);
export function nemochonkVersionLabel(model: string): string {
  const m = String(model);
  if (/^CHiPS-/i.test(m)) return `Kujirachan CHiPS · ${m.replace(/^CHiPS-/i, '')}`;
  const gsq = (NEMOCHONK_GSQRCO_META as Record<string, { label: string }>)[m];
  if (gsq) return gsq.label;
  if (/^GSQ-RCO-/i.test(m)) return `GSQ-RCO · ${m.replace(/^GSQ-RCO-/i, '')}`;
  return m;
}

/** Official ISTA-DASLab GSQ-RCO GGUF builds (unified ncx runtime; single metadata mirror of terminal/strata_control/nemochonk_family.py). */
export const NEMOCHONK_GSQRCO_MODELS = [
  'GSQ-RCO-IQ3_S',
  'GSQ-RCO-IQ3_XXS',
  'GSQ-RCO-IQ2_S',
  'GSQ-RCO-IQ2_XS',
  'GSQ-RCO-IQ2_XXS',
] as const;
export const NEMOCHONK_GSQRCO_RELEASED = true;
export const NEMOCHONK_GSQRCO_META = {
  'GSQ-RCO-IQ3_S': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf', bytes: 39_965_122_144, gib: 37.22, trunkGib: 2.56, embdRamGib: 1.50, expertsGib: 33.16, bpw: '3.25', label: 'GSQ-RCO · IQ3_S', badge: 'Smartest GGUF', hint: 'Recommended · 99.9% base quality' },
  'GSQ-RCO-IQ3_XXS': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf', bytes: 37_009_231_456, gib: 34.47, trunkGib: 2.48, embdRamGib: 1.50, expertsGib: 30.49, bpw: '3.00', label: 'GSQ-RCO · IQ3_XXS', badge: 'Recommended', hint: 'Near-lossless · 99.8% base quality' },
  'GSQ-RCO-IQ2_S': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf', bytes: 34_051_706_464, gib: 31.71, trunkGib: 2.36, embdRamGib: 1.50, expertsGib: 27.86, bpw: '2.75', label: 'GSQ-RCO · IQ2_S', badge: 'Balanced', hint: 'Balanced · 98.7% quality (~95% in 32 GB VRAM)' },
  'GSQ-RCO-IQ2_XS': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf', bytes: 31_086_095_968, gib: 28.95, trunkGib: 2.20, embdRamGib: 1.50, expertsGib: 25.25, bpw: '2.50', label: 'GSQ-RCO · IQ2_XS', badge: 'Recommended', hint: 'Compact · fits 32 GB VRAM' },
  'GSQ-RCO-IQ2_XXS': { file: 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf', bytes: 28_141_301_344, gib: 26.21, trunkGib: 2.18, embdRamGib: 1.50, expertsGib: 22.54, bpw: '2.25', label: 'GSQ-RCO · IQ2_XXS', badge: 'Smallest GGUF', hint: 'Recommended · 26.2 GiB, fits 32 GB VRAM easily' },
} as const;
export const NEMOCHONK_ORDER = [
  ...NEMOCHONK_GSQRCO_MODELS,
  'Ultra',
  'Compact',
  'CHiPS-Ultra',
  'CHiPS-Compact',
] as const;
export const isNemochonkGsqrcoModel = (model: string | null | undefined): boolean =>
  !!model && (NEMOCHONK_GSQRCO_MODELS as readonly string[]).includes(model);
export const nemochonkVersionBadge = (model: string | null | undefined): string | null =>
  (model && (NEMOCHONK_GSQRCO_META as Record<string, { badge: string }>)[model]?.badge) || null;
export const nemochonkVersionHint = (model: string | null | undefined): string | null => {
  if (!model) return null;
  const gsq = (NEMOCHONK_GSQRCO_META as Record<string, { hint: string }>)[model];
  if (gsq) return gsq.hint;
  if (/^CHiPS-Ultra$/i.test(model)) return 'Kujirachan CHiPS · Abliterated full-quality pack';
  if (/^CHiPS-Compact$/i.test(model)) return 'Kujirachan CHiPS · Abliterated compact pack';
  if (/^Ultra$/i.test(model)) return 'Highest quality Strata pack (MXFP4)';
  if (/^Compact$/i.test(model)) return 'Smaller Strata pack';
  return null;
};
export function nemochonkRank(model: string, offered?: boolean): number {
  if (offered === false) return 30;
  const i = (NEMOCHONK_ORDER as readonly string[]).indexOf(model);
  return i >= 0 ? i : 20;
}
export function orderNemochonkSizes<T extends { model: string; offered?: boolean; custom?: boolean }>(sizes: T[]): T[] {
  const rank = (s: T) => (s.custom ? 40 : nemochonkRank(s.model, s.offered));
  return sizes.map((s, i) => ({ s, i })).sort((a, b) => rank(a.s) - rank(b.s) || a.i - b.i).map(x => x.s);
}

export const NEMOCHONK_ROW_KEYS = [
  'tier', 'tier_word', 'placement', 'mode', 'words', 'recommended', 'unified', 'context', 'warnings', 'feasible', 'need_more_gb', 'vision', 'dmtp5', 'kv', 'elastic', 'resident_pct',
  'backend', 'mac', 'no_card', 'cards', 'shipped', 'backend_words', 'vision_words', 'vision_device', 'vision_ram_gib', 'drafting_words',
] as const;

/** Drafting is ON by default (0.2.36: Fast Partial-MTP on verified cards): mirrors server/nemochonk.mjs NEMOCHONK_DEFAULT_DMTP5 and nemochonk_fit.DMTP5_VRAM_GIB. */
export const NEMOCHONK_DEFAULT_DMTP5 = true;
/** Fast Partial-MTP VRAM footprint in GiB (mirrors server/nemochonk.mjs NEMOCHONK_DMTP5_GIB and nemochonk_fit.DMTP5_VRAM_GIB): the fit counts it (in video memory, else in RAM) when drafting is on. */
export const NEMOCHONK_DMTP5_GIB = 0.35;
/** The Draft layer menu's word (auto | on | off) -> is drafting on: Auto follows Control's per-hardware default (`defaultOn`, false when unknown). */
export const nemochonkDraftingWanted = (choice: string | null | undefined, defaultOn: boolean | null | undefined = false): boolean => choice === 'on' ? true : choice === 'off' ? false : Boolean(defaultOn);
/** The PC's memory left once the draft shard is in (only when drafting is on): the card holds it, a PC without a card holds it in RAM. */
export function nemochonkDraftFitHardware<H extends { ram_gb?: number | null; vram_gb?: number | null }>(hw: H, on: boolean): H {
  if (!on) return hw;
  const vram = Number(hw.vram_gb) || 0, ram = Number(hw.ram_gb);
  return vram > 0 ? { ...hw, vram_gb: Math.max(0, vram - NEMOCHONK_DMTP5_GIB) } : Number.isFinite(ram) ? { ...hw, ram_gb: Math.max(0, ram - NEMOCHONK_DMTP5_GIB) } : hw;
}

/** The RAM the system keeps while NemoChonk runs (mirrors server/nemochonk.mjs nemochonkRamKeepGib: 2 GiB Full performance, 20 % (5 to 8 GiB) Leave room for my work, the person's own number first). */
export function nemochonkRamKeepGib(profile: string | null | undefined, ramGib: number | null | undefined, userGib: number | null = null): number {
  const user = Number(userGib);
  if (userGib != null && Number.isSafeInteger(user) && user > 0) return user;
  if (String(profile ?? 'performance').toLowerCase() !== 'work') return 2;
  const ram = Number(ramGib);
  return Math.min(8, Math.max(5, Math.ceil((Number.isFinite(ram) ? ram : 0) * 0.2)));
}
/** The PC's memory left once the RAM reserve is out: only the RAM is held back, the card stays whole. */
export function nemochonkKeepFitHardware<H extends { ram_gb?: number | null }>(hw: H, keepGib: number): H {
  return hw.ram_gb == null ? hw : { ...hw, ram_gb: Math.max(0, Number(hw.ram_gb) - keepGib) };
}

export interface NemochonkSizeLike { offered?: boolean; offered_note?: string | null; installed?: boolean; nemochonk?: { shipped?: boolean; backend_words?: string | null } | null }

/** The size has no engine on this computer in this release: not offered. Control says it with `offered: false` and, from the row itself, `shipped: false`; either one counts. */
export const nemochonkNotOffered = (size: NemochonkSizeLike | null | undefined): boolean => !!size && (size.offered === false || size.nemochonk?.shipped === false);

/** The sentence that says why (Control's `offered_note`, else the row's `backend_words`), or null when the size is offered. */
export const nemochonkNotOfferedNote = (size: NemochonkSizeLike | null | undefined): string | null =>
  nemochonkNotOffered(size) ? (size?.offered_note || size?.nemochonk?.backend_words || 'NemoChonk-Nano-95B-A7B has no engine for this computer in this release yet.') : null;

/** #10744: when multiple GPUs are enabled for NemoChonk but the planner fell back to single-GPU RAM offload, surface its warning. */
export function nemochonkPeerFallbackNotice(
  nemochonk: { warnings?: unknown[]; cards?: number } | null | undefined,
  activeCardCount: number,
): string | null {
  if (!nemochonk || activeCardCount < 2) return null;
  const warnings = Array.isArray(nemochonk.warnings) ? nemochonk.warnings : [];
  const hit = warnings.find(w => typeof w === 'string' && /multi-gpu peer mode/i.test(w));
  if (typeof hit === 'string' && hit.trim()) return hit.trim();
  if (nemochonk.cards === 1) {
    return 'Multi-GPU peer mode requires both cards to hold all experts in video memory; using the lead card with RAM offload instead.';
  }
  return null;
}

/** The model groups for the setup screen: a NemoChonk size that is not offered is left out (a size already on the disk stays), and a group with no size left goes. */
export function withoutUnofferedNemochonk<G extends { family: string; sizes: NemochonkSizeLike[] }>(groups: G[]): G[] {
  return groups.flatMap(g => {
    if (g.family !== NEMOCHONK_FAMILY_ID) return [g];
    const sizes = g.sizes.filter(s => !nemochonkNotOffered(s) || s.installed === true);
    return sizes.length ? [{ ...g, sizes }] : [];
  });
}
