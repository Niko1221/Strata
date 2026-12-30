import { engineCards, vendorName, sharesMemory } from '../../server/model-devices.mjs';
export { engineCards, vendorName, sharesMemory };

/**
 * What a model version asks of this computer, from the catalog's own figures and the hardware report.
 *
 * The numbers are RAM + VRAM together WITHOUT the n-gram table (it stays on the SSD and is read when needed). The experts are held
 * where there is room: first in the graphics memory beyond about 5 GB (the dense weights, buffers and a 32K cache), then in RAM beyond
 * about 10 GB left for the system; whatever is left is read from the SSD. The same rules setup uses to choose its low-RAM mode
 * (setup.py: low_ram_gpu_gb, LOW_RAM_HEADROOM_GB), so the page and the engine agree.
 */
export interface FitInput {
  sourceFamily?: string;
  model?: string;
  ram_needed_gb?: number;
  experts_gb?: number | null;
  memory_gb?: number;
  mem_total?: boolean;
  fit_gb?: number | null;
  download_gb?: number | null;
  context_fit?: ContextFit | null;
  qwen4?: {
    mode: string;
    build?: string;
    unified?: boolean;
    feasible?: boolean;
    vram_need_gib?: number;
    ram_need_gib?: number;
    placement?: { vram_gb: number; ram_gb: number };
  } | null;
  glimmer?: import('./native').NativeSize['glimmer'];
  dsv41?: import('./native').NativeSize['dsv41'];
  hy4?: { mode: string; gguf?: boolean; gsq_rco?: boolean; engram_gb?: number; engram_type?: string; dfly_file?: string; ram_need_gb?: number; kv_gb?: number; kv_fp16_gb?: number; vision_mode?: string; fit?: { level: string; suggest: string | null } } | null;
  inkling?: { mode: string } | null;
  ling32?: { mode: string; feasible?: boolean } | null;
  nemochonk?: { mode: string; feasible?: boolean } | null;
}
export interface FitHardware {
  ram_gb?: number | null;
  vram_gb?: number | null;
  shared?: boolean;
  /** A shared GPU can address less than system RAM. Its cap is never extra memory. */
  gpuLimit?: number;
}
export interface Fit {
  /** RAM + VRAM the version needs (the n-gram table not counted). */
  memoryGb: number;
  /** About what it takes of the graphics memory / of RAM on this PC. */
  vramUseGb: number;
  ramUseGb: number;
  /** About how much is read from the SSD while answering; 0 when it all fits in memory. */
  spillGb: number;
  known: boolean;
}

const DENSE_GB = 5, SYSTEM_ROOM_GB = 10, DENSE_EXTRA_GB = 1;
export { DENSE_GB };
/** The draft layer (MTP) takes about 1.08 GB of graphics memory (1082 MiB: the layer 840 + draft head 213 + the rest); it comes out of the expert cache while MTP is on. DFlash2 alone takes 0.89 GB (890 MiB, the MTP layer not loaded beside it): the fit uses the drafter that is chosen
 *  (phaseA-tests/blackwell/RESULTS-DF2MEM.md section 1; strata_control/drafting.py DRAFTER_GB). */
export const MTP_VRAM_GB = 1.08;
export const DFLASH2_VRAM_GB = 0.89;
/** DFlash2 alone with the converted pack (the selector's codebooks as Q4_0 rows: 715 MiB; strata_control/drafting.py DRAFTER_MIB "dflash2_selq4"). The page passes `dflash2_selq4` when `capabilities.dflash2Selq4` is true. */
export const DFLASH2_SELQ4_VRAM_GB = 0.72;
export const DRAFTER_VRAM_GB: Record<string, number> = { mtp: MTP_VRAM_GB, dflash2: DFLASH2_VRAM_GB, dflash2_selq4: DFLASH2_SELQ4_VRAM_GB, off: 0 };
const round1 = (n: number) => Math.round(n * 10) / 10;

export function memoryNeeded(v: FitInput): number {
  if (typeof v.memory_gb === 'number' && Number.isFinite(v.memory_gb)) return v.memory_gb;
  if (v.mem_total && typeof v.ram_needed_gb === 'number') return v.ram_needed_gb;
  return round1((v.experts_gb ?? v.ram_needed_gb ?? 0) + DENSE_EXTRA_GB);
}

/** The conversation cache of Flash-Next: 13 attention layers, bytes per token per layer by cache format, 5.4% over the bare cache
 *  (strata_control/vram_fit.py KV_BYTES, KV_MEASURED_FACTOR; setup.py UD_FIT_KV_BYTES). */
const KV_BYTES: Record<string, number> = { fp16: 2112, int8: 1056, q4_0: 576, k8v4: 816 };
const KV_LAYERS = 13, KV_FACTOR = 1.054;
export const BASE_CONTEXT = 32768;
export function cacheGb(context: number, kv = 'int8'): number {
  return (121 + context * KV_LAYERS * (KV_BYTES[String(kv).toLowerCase()] ?? KV_BYTES.int8) * KV_FACTOR / 2 ** 20) / 1024;   // 121 MiB fixed per session
}
/** Hy4.1-Flash 30x512 SWA ring KV footprint (GiB): 12 full-history sparse MLA layers + 30 fixed 512-slot SWA rings.
 *  At 128K (131,072): 1.704 GiB FP16 / 0.994 GiB (< 1.0 GiB) Q8_0 (down from 5.91 GiB without SWA rings). */
export function hy4SwaKvGib(context: number, kv = 'fp16'): number {
  const rowB = /^(int8|q8|q8_0)$/i.test(String(kv)) ? 672 : 1152;
  return Math.round(((12 * context + 30 * 512) * rowB / 2 ** 30) * 1000) / 1000;
}
/** Qwen3.6-35B-A3B (its own engine path, #5715): the catalog's figures from strata_control/own_path_fit.py, the rule setup's context menu uses. Its cache
 *  is fp32 for 11 layers, about 2.6x the Flash-Next int8 figure above, and fits a card when the fixed part plus the cache is at most the card's memory.
 *  Pinned to the Python by tests/own-path-fit.test.mjs. */
export interface ContextFit { bytes_per_token: number; fixed_gb: number }
export function ownPathCacheGb(fit: ContextFit, context: number): number { return context * fit.bytes_per_token / 2 ** 30; }
export function ownPathFits(fit: ContextFit, vramGb: number, context: number): boolean { return fit.fixed_gb + ownPathCacheGb(fit, context) <= vramGb; }
/** The conversation cache of this model at this context: its own rule where the catalog gives one, else the Flash-Next figure. */
export function contextCacheGb(context: number, kv = 'int8', fit?: ContextFit | null): number { return fit ? ownPathCacheGb(fit, context) : cacheGb(context, kv); }
export interface CacheChoice {
  context: number;
  kv?: string;
  /** A manually selected word table belongs to exactly one version. */
  ple?: string;
  pleModel?: string;
  /** The drafter this run loads. Without a choice, use the mtp argument. */
  drafter?: string;
}

export function fitOn(v: FitInput, hw: FitHardware | null | undefined, mtp = true, cache?: CacheChoice | null): Fit {
  const memoryGb = memoryNeeded(v);
  // DENSE_GB already holds a 32K cache in the default format; the person's context and format replace it (#3832).
  const denseGb = cache && cache.context > 0 ? Math.max(DENSE_GB - cacheGb(BASE_CONTEXT), 0) + contextCacheGb(cache.context, cache.kv, v.context_fit) : DENSE_GB;
  const ram = Number(hw?.ram_gb), vram = Number(hw?.vram_gb ?? 0);
  if (!Number.isFinite(ram) || ram <= 0 || !Number.isFinite(vram) || vram < 0 || !Number.isFinite(memoryGb) || memoryGb < 0)
    return { memoryGb, vramUseGb: 0, ramUseGb: 0, spillGb: 0, known: false };
  const experts = Math.max(0, memoryGb - DENSE_EXTRA_GB);
  const drafterGb = cache?.drafter !== undefined ? (DRAFTER_VRAM_GB[cache.drafter] ?? 0) : mtp ? MTP_VRAM_GB : 0;
  const onGpu = Math.max(0, Math.min(experts, vram - denseGb - (vram > 0 ? drafterGb : 0)));
  const ramRoom = Math.max(0, ram - SYSTEM_ROOM_GB);
  const spillGb = Math.max(0, experts - onGpu - ramRoom);
  const inRam = Math.max(0, experts - onGpu - spillGb);
  const vramUseGb = vram > 0 ? Math.min(vram, denseGb + drafterGb + onGpu) : 0;
  return { memoryGb, vramUseGb: round1(vramUseGb), ramUseGb: round1(inRam + DENSE_EXTRA_GB * (vram > 0 ? 0 : 1)), spillGb: round1(spillGb), known: true };
}

/** The family groups of the version list, in the order shown. `family` is the engine's family id. */
export const VERSION_GROUPS: { id: string; title: string; families: string[] }[] = [
  { id: 'swift', title: 'Swift models', families: ['swift'] },
  { id: 'gsq', title: 'GSQ-RCO models', families: ['qwen', 'coder'] },
  { id: 'nvfp4', title: 'NVFP4 models', families: ['nvfp4'] },
  { id: 'gyro', title: 'Gyro models', families: ['gyro'] },
  { id: 'unsloth', title: 'Unsloth models', families: ['unsloth'] },
];

/** The fixed "Recommended" picks, in order: engine family + model name + the short note shown beside the name. */
export const RECOMMENDED: { family: string; model: string; note: string }[] = [
  { family: 'gyro', model: 'Gyro-S', note: 'the smallest' },
  { family: 'swift', model: 'IQ2_XS', note: 'good balance' },
  { family: 'qwen', model: 'IQ3_S', note: 'best quality for its size' },
  { family: 'unsloth', model: 'UD-Q4_K_XL', note: 'more quality' },
];

/** Is a group of the version list open? What the person chose wins; until they touch it, only the group holding the selected version is open
 *  (the running version's group used to stay open whatever was clicked). */
export const groupOpen = (opened: Record<string, boolean>, id: string, containsSelected: boolean): boolean => opened[id] ?? containsSelected;

/** What the engine's own pick for this PC is (catalog.recommendation: the memory tiers of setup.py and tools/strata_mcp.py, the same answer `strata launch` shows). */
export interface PcPick { family?: string | null; model?: string | null; why?: string }
export const PICK_NOTE = 'the pick for this PC';
export const OTHER_NOTE = 'the other choice';

/**
 * The recommended set, found in a version list (a version the catalog does not offer is skipped). The four fixed cards are only a display list;
 * the pick comes from the engine's own recommendation for this PC (RAM + VRAM tiers: 40 GB Swift 1.5 IQ2_XS, 48 GB IQ3_XXS, 64 GB and up IQ3_S), so
 * the page and `strata launch` agree. The pick comes first and is marked; when the engine names Gyro-M as the other choice (40 GB tier, NVIDIA and AMD only,
 * which the engine decides) that card follows it. Without a pick the list is the fixed four.
 */
export function recommendedVersions<V extends { sourceFamily: string; model: string; custom?: boolean; offered?: boolean }>(versions: V[], pick?: PcPick | null): { r: typeof RECOMMENDED[number]; v: V }[] {
  type Row = { r: typeof RECOMMENDED[number]; v: V };
  const find = (family: string, model: string) => versions.find(v => v.sourceFamily === family && v.model === model && !v.custom && v.offered !== false);   // a custom build never takes an official build's place
  const rows: Row[] = RECOMMENDED.map(r => ({ r, v: find(r.family, r.model) })).filter((x): x is Row => !!x.v);
  if (!pick?.family || !pick.model) return rows;
  const chosen = find(pick.family, pick.model);
  if (!chosen) return rows;
  const rest = rows.filter(x => x.v !== chosen);
  const first: Row = { r: { family: pick.family, model: pick.model, note: PICK_NOTE }, v: chosen };
  const out: Row[] = [first];
  const gyroM = /Gyro-M/.test(pick.why ?? '') ? find('gyro', 'Gyro-M') : undefined;
  if (gyroM) out.push({ r: { family: 'gyro', model: 'Gyro-M', note: OTHER_NOTE }, v: gyroM });
  return [...out, ...rest.filter(x => x.v !== gyroM)];
}

/**
 * The version list as the menu shows it, for one base model: first the versions to look at (the recommended ones, in the order given, then the ones already
 * on this computer, each by download size), then every other version by download size. A version is in exactly one of the two, so none is shown twice
 * and none is lost; the ones in `hidden` (shown elsewhere, as on the first-run page) are left out. `recommended` is one id or several.
 */
export function versionGroups<V extends { id: string; download_gb: number }>(versions: V[], hidden: ReadonlySet<string>, downloaded: ReadonlySet<string> | undefined, recommended?: string | readonly string[]): { top: V[]; more: V[] } {
  const seen = new Set<string>();
  const list = versions.filter(v => !hidden.has(v.id) && !seen.has(v.id) && !!seen.add(v.id));
  const bySize = (a: V, b: V) => a.download_gb - b.download_gb;
  const ids = typeof recommended === 'string' ? [recommended] : [...(recommended ?? [])];
  const picked = ids.map(id => list.find(v => v.id === id)).filter((v): v is V => !!v);
  const have = list.filter(v => !ids.includes(v.id) && downloaded?.has(v.id)).sort(bySize);
  const top = [...picked, ...have];
  const inTop = new Set(top.map(v => v.id));
  return { top, more: list.filter(v => !inTop.has(v.id)).sort(bySize) };
}

/**
 * What a version is on this computer (owner's one rule, 2026-11-08): its files, WITHOUT the n-gram / PLE / Engram lookup table's file (the download size minus
 * that file: `fit_gb`, else `memory_gb`), against the graphics memory plus the RAM, nothing taken off either side. They fit: 'fits', and the list says nothing.
 * They do not: 'ssd', and the list says "may run slower" (part is read from the SSD while it answers). Nothing here refuses anything: no card, or a Mac with
 * little memory, gets the same two words. (Not enough free disk is a different question; the download says it.)
 *
 * `fitOn` (above) still places the experts for the This computer card; `on_this_pc` no longer decides anything here.
 */
export type VersionFit = 'fits' | 'ssd' | 'unknown';
export function versionFit(v: FitInput & { on_this_pc?: string | null }, hw: FitHardware | null | undefined, cache?: CacheChoice | null): VersionFit {
  const fit = fitOn(v, hw, true, cache);
  if (!fit.known) return 'unknown';
  // Tencent Hy4-Flash, Inkling-2-Mini & Ling-3.2-Air: catalog verdict from hy4_fit.py / inkling_fit.py / ling32_fit.py
  if (v.hy4?.gguf) return v.hy4.fit?.level === 'tight' ? 'ssd' : v.hy4.fit?.level === 'ok' ? 'fits' : 'unknown';
  const companion = v.glimmer ?? v.dsv41;
  if (companion) {
    if (companion.build !== v.model || companion.shipped === false || companion.feasible !== true ||
        (hw?.shared != null && hw.shared !== companion.unified)) return 'unknown';
    const {ram_gb, vram_gb, ssd_gb} = companion.placement ?? {};
    if (![ram_gb, vram_gb, ssd_gb].every(n => Number.isFinite(n) && n >= 0) || ram_gb + vram_gb <= 0) return 'unknown';
    if (ssd_gb > 0) return 'ssd';
    if (companion.unified) return ram_gb + vram_gb <= (hw?.ram_gb ?? 0) + (hw?.vram_gb ?? 0) ? 'fits' : 'unknown';
    return ram_gb <= (hw?.ram_gb ?? 0) && vram_gb <= (hw?.vram_gb ?? 0) ? 'fits' : 'unknown';
  }
  const shape = v.hy4 ?? v.inkling ?? v.ling32 ?? v.nemochonk;
  if (shape) {
    if (shape.mode === 'cross_tier_ssd' || v.nemochonk?.feasible === false) return 'ssd';
    if (shape.mode === 'ram_vram_zero_ssd' || (v.inkling && shape.mode === 'full_vram') ||
        ((v.hy4 || v.inkling) && shape.mode === 'near_resident_ssd')) return 'fits';
    return 'unknown';
  }
  if (v.qwen4) {
    const q = v.qwen4;
    if (q.mode === 'short') return 'ssd';
    if (!['resident', 'hybrid', 'unified', 'drive'].includes(q.mode)) return 'unknown';
    if (hw && (q.placement || q.ram_need_gib != null || q.vram_need_gib != null)) return qwen4Fit(q, hw);
    // Older catalogs expose only a display label. Advice requires the figures below.
    return q.mode === 'drive' ? 'ssd' : 'fits';
  }
  const size = typeof v.fit_gb === 'number' && Number.isFinite(v.fit_gb) ? v.fit_gb : fit.memoryGb;
  return size <= Number(hw?.ram_gb) + (Number(hw?.vram_gb) || 0) ? 'fits' : 'ssd';
}

/** The catalog's estimate excludes the lookup table. Never derive a split from free hardware memory. */
export function versionMemoryGb(v: FitInput): number | null {
  const size = typeof v.fit_gb === 'number' && Number.isFinite(v.fit_gb) ? v.fit_gb
    : (v.memory_gb || v.experts_gb || v.ram_needed_gb) ? memoryNeeded(v) : 0;
  return Number.isFinite(size) && size > 0 ? size : null;
}

/** Single-line total VRAM + System RAM needed for a version, strictly excluding PLE / Engram lookup tables. */
export function discoverMemoryGb(v: FitInput): number | null {
  const direct = versionMemoryGb(v);
  if (direct != null && direct > 0) return direct;
  if (v.qwen4) {
    const q = v.qwen4;
    const vram = q.vram_need_gib ?? q.placement?.vram_gb;
    const ram = q.ram_need_gib ?? q.placement?.ram_gb;
    if (q.unified && typeof ram === 'number' && Number.isFinite(ram) && ram > 0) return round1(ram);
    if (typeof vram === 'number' && Number.isFinite(vram) && vram > 0) return round1(vram);
    if (typeof ram === 'number' && Number.isFinite(ram) && ram > 0) return round1(ram);
  }
  if (typeof v.hy4?.ram_need_gb === 'number' && Number.isFinite(v.hy4.ram_need_gb) && v.hy4.ram_need_gb > 0) {
    return round1(v.hy4.ram_need_gb);
  }
  const placement = ((v.hy4 as { placement?: { vram_gb: number; ram_gb: number } } | null | undefined)
    ?? (v.inkling as { placement?: { vram_gb: number; ram_gb: number } } | null | undefined)
    ?? (v.ling32 as { placement?: { vram_gb: number; ram_gb: number } } | null | undefined)
    ?? (v.nemochonk as { placement?: { vram_gb: number; ram_gb: number } } | null | undefined)
    ?? v.glimmer
    ?? v.dsv41)?.placement;
  if (placement && Number.isFinite(placement.vram_gb) && Number.isFinite(placement.ram_gb) && placement.vram_gb + placement.ram_gb > 0) {
    return round1(placement.vram_gb + placement.ram_gb);
  }
  if (typeof v.download_gb === 'number' && Number.isFinite(v.download_gb) && v.download_gb > 0) {
    if (typeof v.hy4?.engram_gb === 'number' && Number.isFinite(v.hy4.engram_gb) && v.download_gb > v.hy4.engram_gb) {
      return round1(v.download_gb - v.hy4.engram_gb);
    }
    return round1(v.download_gb);
  }
  return null;
}

/** Fit tier from total memory needed (excluding PLE) vs total (VRAM + System RAM, or unified RAM):
 *  > 7 GB headroom => 'fits' ("Fits"), 0..7 GB headroom => 'likely' ("Likely to fit"), < 0 => 'slower' ("May run slower"). */
export function discoverFitStatus(memoryGb: number | null, hardware: FitHardware | null | undefined): 'fits' | 'likely' | 'slower' | 'unknown' {
  if (memoryGb == null || !Number.isFinite(memoryGb) || memoryGb <= 0 || !hardware) return 'unknown';
  const ram = Number(hardware.ram_gb ?? 0);
  const vram = hardware.shared ? 0 : Number(hardware.vram_gb ?? 0);
  const total = (Number.isFinite(ram) && ram > 0 ? ram : 0) + (Number.isFinite(vram) && vram > 0 ? vram : 0);
  if (total <= 0) return 'unknown';
  const margin = total - memoryGb;
  if (margin > 7) return 'fits';
  if (margin >= 0) return 'likely';
  return 'slower';
}

const positive = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n > 0;

/** Control reports the VRAM for full residency. The hybrid RAM estimate already
 * includes spilled weights. A unified estimate describes the entire pool. */
function qwen4Fit(q: NonNullable<FitInput['qwen4']>, hw: FitHardware): VersionFit {
  const ram = q.ram_need_gib ?? q.placement?.ram_gb;
  const gpu = q.vram_need_gib ?? q.placement?.vram_gb;
  if (q.feasible === false || !positive(ram) || !positive(gpu) || !positive(hw.ram_gb) ||
      (q.placement && (q.placement.ram_gb !== ram || q.placement.vram_gb !== gpu))) return 'unknown';
  if (q.mode === 'drive') return q.unified != null && hw.shared != null && q.unified !== hw.shared ? 'unknown' : 'ssd';
  const unified = q.mode === 'unified';
  if ((hw.shared != null && unified !== hw.shared) || (q.unified != null && unified !== q.unified)) return 'unknown';
  const vram = hw.vram_gb ?? 0;
  if (unified) {
    const pool = hw.ram_gb + vram;
    return ram <= pool && gpu <= Math.min(pool, hw.gpuLimit ?? pool) ? 'fits' : 'unknown';
  }
  if (!positive(vram)) return 'unknown';
  if (ram > hw.ram_gb) return 'ssd';
  if (q.mode === 'resident') return gpu <= vram ? 'fits' : 'unknown';
  return gpu <= vram + ram ? 'fits' : 'unknown';
}

/** A missing weight estimate must never default to a 1 GB recommendation. */
export function estimatedFit(v: FitInput, hardware: FitHardware): VersionFit {
  if ((v.sourceFamily === 'glimmer' && !v.glimmer) || (v.sourceFamily === 'deepseek41' && !v.dsv41)) return 'unknown';
  if (v.sourceFamily === 'qwen4-35b-a3b' && !v.qwen4) return 'unknown';
  if (v.qwen4 && ((!v.qwen4.placement && v.qwen4.ram_need_gib == null) ||
      (v.model && v.qwen4.build !== v.model) || v.hy4 || v.inkling || v.ling32 || v.nemochonk)) return 'unknown';
  if (!versionMemoryGb(v) && !v.hy4 && !v.inkling && !v.ling32 && !v.qwen4 && !v.nemochonk && !v.glimmer && !v.dsv41) return 'unknown';
  const fit = versionFit(v, hardware);
  return fit === 'fits' && v.ling32?.feasible === false ? 'unknown' : fit;
}

/** One adapter in Control's hardware report. Vendors have independent index spaces. */
export interface RunCard {
  index: number;
  name: string;
  vram_gb: number;
  usable?: boolean;
  vendor?: string;
  arch?: string;
  uma?: boolean;
  integrated?: boolean;
  unified_gb?: number;
  dedicated_gb?: number;
}

const capacity = (n?: number) => n && Number.isFinite(n) && n > 0 ? n : 0;

/** Control reports the BIOS carve-out separately from RAM. An iGPU's shared
 * address space and a Mac's unified pool are already included in system RAM. */
export function cardMemoryGb(card: Partial<RunCard>): number {
  if (card.usable === false) return 0;
  return capacity(sharesMemory(card) ? card.dedicated_gb : card.vram_gb);
}

export function cardRoomGb(cards: readonly Partial<RunCard>[] | null | undefined): number {
  let best = 0;
  for (const c of cards ?? []) best = Math.max(best, cardMemoryGb(c));
  return best;
}

/** Some high-memory APUs can be preferable to the discrete GPU for a large model. */
export function isBigUma(card: RunCard): boolean {
  if (!sharesMemory(card)) return false;
  const total = Math.max(capacity(card.vram_gb), capacity(card.unified_gb), capacity(card.dedicated_gb));
  return total >= 48 || (total >= 32 && /gfx1151|strix\s*halo|\b80[456]0s\b/i.test([card.name, card.arch].join(' ')));
}

/** Automatic placement prefers a discrete card over small built-in graphics.
 * A usable iGPU alone remains a GPU even if dedicated memory is zero. */
export function runCards<T extends RunCard>(gpus: readonly T[] | null | undefined, engineVendor?: string | null): T[] {
  const mine = engineCards(gpus, engineVendor).filter(c => c.usable !== false);
  const hasDiscrete = mine.some(c => !sharesMemory(c) && cardMemoryGb(c) >= 3.5);
  return hasDiscrete ? mine.filter(c => !sharesMemory(c) || isBigUma(c)) : mine;
}
