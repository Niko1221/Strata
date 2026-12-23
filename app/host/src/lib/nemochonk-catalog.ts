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
  if (/^CHiPS-/i.test(model)) return `Kujirachan CHiPS · ${model.replace(/^CHiPS-/i, '')}`;
  return model;
}

/** GSQ-RCO GGUF builds (unified ncx runtime; single metadata mirror of terminal/strata_control/nemochonk_family.py). */
export const NEMOCHONK_GSQRCO_MODELS = ['GSQ-2.75', 'GSQ-3.0', 'GSQ-3.25'] as const;
export const NEMOCHONK_GSQRCO_RELEASED = false;
export const NEMOCHONK_GSQRCO_META = {
  'GSQ-2.75': { file: 'NemoChonk-Nano-95B-A7B-GSQ-RCO-2.75.gguf', bytes: 34_051_706_368, gib: 31.71, trunkGib: 2.36, embdRamGib: 1.50, expertsGib: 27.86 },
  'GSQ-3.0': { file: 'NemoChonk-Nano-95B-A7B-GSQ-RCO-3.0.gguf', bytes: 37_009_231_360, gib: 34.47, trunkGib: 2.48, embdRamGib: 1.50, expertsGib: 30.49 },
  'GSQ-3.25': { file: 'NemoChonk-Nano-95B-A7B-GSQ-RCO-3.25.gguf', bytes: 39_965_122_048, gib: 37.22, trunkGib: 2.56, embdRamGib: 1.50, expertsGib: 33.16 },
} as const;
export const isNemochonkGsqrcoModel = (model: string | null | undefined): boolean =>
  !!model && (NEMOCHONK_GSQRCO_MODELS as readonly string[]).includes(model);

export const NEMOCHONK_ROW_KEYS = [
  'tier', 'tier_word', 'placement', 'mode', 'words', 'recommended', 'unified', 'context', 'warnings', 'feasible', 'need_more_gb', 'vision', 'dmtp5', 'kv', 'elastic', 'resident_pct',
  'backend', 'mac', 'no_card', 'cards', 'shipped', 'backend_words', 'vision_words', 'vision_device', 'vision_ram_gib', 'drafting_words',
] as const;

/** Drafting is OFF by default (0.2.35): mirrors server/nemochonk.mjs NEMOCHONK_DEFAULT_DMTP5 and nemochonk_family.DEFAULT_DMTP5. */
export const NEMOCHONK_DEFAULT_DMTP5 = false;
/** The DMTP5 shard in GiB: the fit counts it (in video memory, else in RAM) only when drafting is on. */
export const NEMOCHONK_DMTP5_GIB = 1.0;
/** The Draft layer menu's word (auto | on | off) -> is drafting on: Auto is the family default. */
export const nemochonkDraftingWanted = (choice: string | null | undefined): boolean => choice === 'on' ? true : choice === 'off' ? false : NEMOCHONK_DEFAULT_DMTP5;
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
