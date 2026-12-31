/**
 * Qwen Qwen4-35B-A3B in the screens: the words and numbers of its fit rule and its thinking levels, in ONE place (the server's side is server/qwen4.mjs; the rule itself is
 * terminal/strata_control/qwen4_fit.py, and tests/qwen4-family.test.mjs reads that file and pins the numbers below to it).
 */
export const QWEN4_FAMILY = 'qwen4-35b-a3b';
/** THE Loop table (qwen4_family.py LOOP_READY; server/qwen4.mjs mirrors it too; tests/qwen4-family.test.mjs parses the Python dict and pins the three together): is Loop supported for a source of the model ("strata" = the .strata
 *  builds, "gguf" = UD-Q4_K_XL) on a backend of the engine? Keyed 'source/backend'. False = "Loop (2 steps) - coming soon", disabled. */
export const QWEN4_LOOP_READY: Readonly<Record<string, boolean>> = Object.freeze({ 'strata/cuda': true, 'strata/hip': true, 'strata/metal': true, 'gguf/cuda': true, 'gguf/hip': true, 'gguf/metal': true });
/** Does the engine support Loop for this build on this backend (no backend means cuda; an unknown build or backend is false)? */
export const qwen4LoopReady = (build?: string | null, backend?: string | null, table: Readonly<Record<string, boolean>> = QWEN4_LOOP_READY): boolean => {
  const b = String(build ?? '').toLowerCase(), be = String(backend || 'cuda').toLowerCase();
  if (['compact', 'balanced', 'ultra'].includes(b) && be === 'sycl') return QWEN4_STRATA_SYCL_READY.loop === true;
  return (['compact', 'balanced', 'ultra'].includes(b) || isQwen4CatalogGgufBuild(b)) && table[`${isQwen4CatalogGgufBuild(b) ? 'gguf' : 'strata'}/${be}`] === true;
};
/** What the standalone strata-q4-lite engine (the .strata builds) takes today (qwen4_family.py STRATA_BUILD_FLAG_READY; server/qwen4.mjs mirrors it too; the host test pins the three together): false = "coming with the engine". The GGUF build has them all. */
export const QWEN4_STRATA_READY: Readonly<Record<string, boolean>> = Object.freeze({ mtp: true, vision: false, loop: true, parallel: false });
/** What a .strata tier takes on a Mac (Metal): converted at install and run on `strata`, so the draft layer and pictures work; Loop is coming (qwen4_family.py STRATA_METAL_READY; server/qwen4.mjs mirrors it too; the host test pins the three). */
export const QWEN4_STRATA_METAL_READY: Readonly<Record<string, boolean>> = Object.freeze({ mtp: true, vision: true, loop: true });
/** A .strata tier on Intel Arc runs on the main `strata` (one engine, owner 2026-12-14): the draft layer and pictures ON, Loop OFF as on the main route there (qwen4_family.py STRATA_SYCL_READY; server/qwen4.mjs mirrors it too; the host test pins the three). */
export const QWEN4_STRATA_SYCL_READY: Readonly<Record<string, boolean>> = Object.freeze({ mtp: true, vision: true, loop: false });
const qwen4StrataTable = (backend: string | null | undefined, table: Readonly<Record<string, boolean>>, metalTable: Readonly<Record<string, boolean>>) => String(backend ?? '').toLowerCase() === 'metal' ? metalTable : String(backend ?? '').toLowerCase() === 'sycl' ? QWEN4_STRATA_SYCL_READY : table;
export const qwen4MtpReady = (build?: string | null, table: Readonly<Record<string, boolean>> = QWEN4_STRATA_READY, backend?: string | null, metalTable: Readonly<Record<string, boolean>> = QWEN4_STRATA_METAL_READY): boolean => { const b = String(build ?? '').toLowerCase(); return isQwen4CatalogGgufBuild(b) ? true : ['compact', 'balanced', 'ultra'].includes(b) && qwen4StrataTable(backend, table, metalTable).mtp === true; };
export const qwen4VisionReady = (build?: string | null, table: Readonly<Record<string, boolean>> = QWEN4_STRATA_READY, backend?: string | null, metalTable: Readonly<Record<string, boolean>> = QWEN4_STRATA_METAL_READY): boolean => { const b = String(build ?? '').toLowerCase(); return isQwen4CatalogGgufBuild(b) ? true : ['compact', 'balanced', 'ultra'].includes(b) && qwen4StrataTable(backend, table, metalTable).vision === true; };
/** The K/V cache format (qwen4_family.py KV_CHOICES / KV_DEFAULT / KV_READY / KV_BACKENDS; server/qwen4.mjs mirrors it too; the host test parses the Python and pins the three together): the GGUF build (UD-Q4_K_XL) takes
 *  int8 (the default), fp16, k8v4, q4_0 and fp8 once it is ready (CUDA first); the .strata builds take the same five (KV_READY); a Mac has int8 only.
 *  The catalog row (qwen4.kv_choices) says the same per card; this is the fallback and the pin. */
export const QWEN4_KV_CHOICES: Readonly<Record<string, readonly string[]>> = Object.freeze({ gguf: ['int8', 'fp16', 'k8v4', 'fp8', 'q4_0'], strata: ['int8', 'fp16', 'k8v4', 'fp8', 'q4_0'] });
export const QWEN4_KV_DEFAULT: Readonly<Record<string, string>> = Object.freeze({ gguf: 'int8', strata: 'int8' });
export const QWEN4_KV_READY: Readonly<Record<string, boolean>> = Object.freeze({ 'gguf/fp16': true, 'gguf/int8': true, 'gguf/k8v4': true, 'gguf/q4_0': true, 'gguf/fp8': true, 'strata/fp16': true, 'strata/int8': true, 'strata/k8v4': true, 'strata/q4_0': true, 'strata/fp8': true });
export const QWEN4_KV_BACKENDS: Readonly<Record<string, readonly string[]>> = Object.freeze({ fp8: ['cuda'] });
/** A backend whose engine has only some formats, for both sources: the Metal window stores K/V as int8 and nothing else, and --kv is ignored there (qwen4_family.py KV_BACKEND_CHOICES). */
export const QWEN4_KV_BACKEND_CHOICES: Readonly<Record<string, readonly string[]>> = Object.freeze({ metal: ['int8'] });
export const QWEN4_KV_MAC_NOTE = 'On a Mac the context memory is int8 (the only format the Mac engine has).';
const kvSource = (build?: string | null) => isQwen4CatalogGgufBuild(build) ? 'gguf' : 'strata';
const kvReady = (src: string, k: string) => QWEN4_KV_READY[`${src}/${k}`] === true;
export const qwen4KvChoices = (build?: string | null, backend?: string | null): string[] => { const src = kvSource(build), be = String(backend || 'cuda').toLowerCase(); if (QWEN4_KV_BACKEND_CHOICES[be]) return [...QWEN4_KV_BACKEND_CHOICES[be]]; return QWEN4_KV_CHOICES[src].filter(k => kvReady(src, k) && (QWEN4_KV_BACKENDS[k] ?? [be]).includes(be)); };
/** int8 where the engine takes it, else fp16 (qwen4_family.kv_default). */
export const qwen4KvDefault = (build?: string | null): string => { const src = kvSource(build), word = QWEN4_KV_DEFAULT[src]; return kvReady(src, word) ? word : 'fp16'; };
/** The format a start uses: the person's word when this build takes it, else the catalog row's own pick (`auto`: the default, stepped down int8 -> k8v4 -> q4_0 when the context does not fit), else the build's default. */
export const qwen4KvPick = (build?: string | null, backend?: string | null, kv?: string | null, offered?: readonly string[] | null, auto?: string | null): string => { const list = offered?.length ? offered : qwen4KvChoices(build, backend); if (QWEN4_KV_BACKEND_CHOICES[String(backend || '').toLowerCase()]) return list[0]; return kv && list.includes(kv) ? kv : auto && list.includes(auto) ? auto : qwen4KvDefault(build); };
export const QWEN4_KV_LABELS: Readonly<Record<string, string>> = Object.freeze({ int8: 'INT8', fp16: 'FP16', k8v4: 'K8 / V4', q4_0: 'Q4', fp8: 'FP8' });
/** The model's own context menu (qwen4_fit.py CONTEXTS: 8K to 1M, the model is natively 1,048,576 tokens; the host test pins this to the Python list): the app's table offers it for every Qwen4 build, the global list stops at 512K. */
export const QWEN4_CONTEXTS: readonly number[] = Object.freeze([8192, 32768, 65536, 131072, 262144, 524288, 1048576]);
/** One maximum per source (qwen4_fit.py CONTEXTS_STRATA, contexts_for): both sources go up to 1M since 0.2.27 (in 0.2.26 the .strata builds stopped at 512K). The host test pins both lists to Python. */
export const QWEN4_CONTEXTS_STRATA: readonly number[] = Object.freeze(QWEN4_CONTEXTS.slice(0, -1));   // the released .strata engines take up to 512K; the Control's list (q4.contexts) follows the installed engine
export const qwen4Contexts = (build?: string | null): number[] => [...(isQwen4CatalogGgufBuild(build) ? QWEN4_CONTEXTS : QWEN4_CONTEXTS_STRATA)];
export const QWEN4_BUILDS = ['Compact', 'Balanced', 'Ultra'] as const;
export type Qwen4Build = typeof QWEN4_BUILDS[number];
/** Unsloth's GGUF builds (qwen4_family.GGUF_BUILDS, the first is the default pick GGUF_BUILD): listed after the three, never recommended, no PLE choice of their own; the same flow for every quant. */
export const QWEN4_GGUF_BUILDS = ['UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'UD-Q4_K_M', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS-abliterated', 'GSQ-RCO-IQ2_S-abliterated', 'UkisAI-GSQ-RCO-IQ2_S', 'UkisAI-GSQ-RCO-Q2_K_XL', 'UkisAI-GSQ-RCO-IQ3_XXS', 'UkisAI-GSQ-RCO-IQ3_S', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K', 'GSQ-RCO-Q3_K_XL', 'GSQ-RCO-Q4_K_S', 'AD-Uncensored-IQ2_XXS', 'AD-Uncensored-IQ2_XS', 'AD-Uncensored-IQ3_S', 'AD-Uncensored-IQ4_XS', 'AD-Uncensored-Q4_K_M', 'AD-Uncensored-Q5_K_M', 'AD-Uncensored-Q6_K', 'AD-Uncensored-Q8_0', 'GSQ-RCO-Q4_K_S-abliterated'] as const;
export const QWEN4_GGUF_BUILD = QWEN4_GGUF_BUILDS[0];
export const QWEN4_GGUF_TITLES: Readonly<Record<string, string>> = Object.freeze({ 'UD-Q4_K_XL': 'UD-Q4_K_XL (Unsloth GGUF)', 'UD-IQ4_XS': 'UD-IQ4_XS (Unsloth GGUF)', 'UD-IQ3_XXS': 'UD-IQ3_XXS (Unsloth GGUF)', 'UD-Q5_K_XL': 'UD-Q5_K_XL (Unsloth GGUF)', 'UD-Q6_K_XL': 'UD-Q6_K_XL (Unsloth GGUF)', 'UD-Q8_K_XL': 'UD-Q8_K_XL (Unsloth GGUF)', 'UD-Q4_K_M': 'UD-Q4_K_M (Unsloth GGUF)', 'GSQ-RCO-IQ2_S': 'GSQ-RCO-IQ2_S (ISTA-DASLab GGUF)', 'GSQ-RCO-Q2_K_XL': 'GSQ-RCO-Q2_K_XL (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_XXS': 'GSQ-RCO-IQ3_XXS (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_S': 'GSQ-RCO-IQ3_S (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_XXS-abliterated': 'GSQ-RCO-IQ3_XXS uncensored (SC117 GGUF)', 'GSQ-RCO-IQ2_S-abliterated': 'GSQ-RCO-IQ2_S uncensored (SC117 GGUF)', 'UkisAI-GSQ-RCO-IQ2_S': 'UkisAI-GSQ-RCO-IQ2_S (Swift, UkisAI GGUF)', 'UkisAI-GSQ-RCO-Q2_K_XL': 'UkisAI-GSQ-RCO-Q2_K_XL (Swift, UkisAI GGUF)', 'UkisAI-GSQ-RCO-IQ3_XXS': 'UkisAI-GSQ-RCO-IQ3_XXS (Swift, UkisAI GGUF)', 'UkisAI-GSQ-RCO-IQ3_S': 'UkisAI-GSQ-RCO-IQ3_S (Swift, UkisAI GGUF)', 'GSQ-RCO-Q3_K_XXS': 'GSQ-RCO-Q3_K_XXS (ISTA-DASLab GGUF)', 'GSQ-RCO-Q3_K': 'GSQ-RCO-Q3_K (ISTA-DASLab GGUF)', 'GSQ-RCO-Q3_K_XL': 'GSQ-RCO-Q3_K_XL (ISTA-DASLab GGUF)', 'GSQ-RCO-Q4_K_S': 'GSQ-RCO-Q4_K_S (ISTA-DASLab GGUF)', 'AD-Uncensored-IQ2_XXS': 'AD-Uncensored-IQ2_XXS (AtomicChat GGUF)', 'AD-Uncensored-IQ2_XS': 'AD-Uncensored-IQ2_XS (AtomicChat GGUF)', 'AD-Uncensored-IQ3_S': 'AD-Uncensored-IQ3_S (AtomicChat GGUF)', 'AD-Uncensored-IQ4_XS': 'AD-Uncensored-IQ4_XS (AtomicChat GGUF)', 'AD-Uncensored-Q4_K_M': 'AD-Uncensored-Q4_K_M (AtomicChat GGUF)', 'AD-Uncensored-Q5_K_M': 'AD-Uncensored-Q5_K_M (AtomicChat GGUF)', 'AD-Uncensored-Q6_K': 'AD-Uncensored-Q6_K (AtomicChat GGUF)', 'AD-Uncensored-Q8_0': 'AD-Uncensored-Q8_0 (AtomicChat GGUF)', 'GSQ-RCO-Q4_K_S-abliterated': 'GSQ-RCO-Q4_K_S uncensored (Abiray GGUF)' });
export const QWEN4_GGUF_TITLE = QWEN4_GGUF_TITLES[QWEN4_GGUF_BUILD];
/** 15 additional official Unsloth Dynamic v3.5 GGUF builds (qwen4_family.py GGUF_QUANTS, total 45 catalog GGUF builds). */
export const QWEN4_GGUF_EXTRA_BUILDS = ['UD-IQ1_S', 'UD-IQ1_M', 'UD-IQ2_XXS', 'UD-IQ2_XS', 'UD-IQ2_S', 'UD-IQ2_M', 'UD-Q2_K_XL', 'UD-IQ3_S', 'UD-Q3_K_XL', 'UD-IQ4_NL', 'UD-Q4_K_S', 'UD-Q5_K_S', 'UD-Q5_K_M', 'UD-Q6_K', 'Q8_0'] as const;
export const QWEN4_GGUF_EXTRA_TITLES: Readonly<Record<string, string>> = Object.freeze({
  'UD-IQ1_S': 'UD-IQ1_S (Unsloth GGUF)', 'UD-IQ1_M': 'UD-IQ1_M (Unsloth GGUF)', 'UD-IQ2_XXS': 'UD-IQ2_XXS (Unsloth GGUF)',
  'UD-IQ2_XS': 'UD-IQ2_XS (Unsloth GGUF)', 'UD-IQ2_S': 'UD-IQ2_S (Unsloth GGUF)', 'UD-IQ2_M': 'UD-IQ2_M (Unsloth GGUF)',
  'UD-Q2_K_XL': 'UD-Q2_K_XL (Unsloth GGUF)', 'UD-IQ3_S': 'UD-IQ3_S (Unsloth GGUF)', 'UD-Q3_K_XL': 'UD-Q3_K_XL (Unsloth GGUF)',
  'UD-IQ4_NL': 'UD-IQ4_NL (Unsloth GGUF)', 'UD-Q4_K_S': 'UD-Q4_K_S (Unsloth GGUF)', 'UD-Q5_K_S': 'UD-Q5_K_S (Unsloth GGUF)',
  'UD-Q5_K_M': 'UD-Q5_K_M (Unsloth GGUF)', 'UD-Q6_K': 'UD-Q6_K (Unsloth GGUF)', 'Q8_0': 'Q8_0 (Unsloth GGUF)',
});
export const QWEN4_GGUF_CATALOG_BUILDS = [...QWEN4_GGUF_BUILDS, ...QWEN4_GGUF_EXTRA_BUILDS] as const;
export const QWEN4_GGUF_CATALOG_TITLES: Readonly<Record<string, string>> = Object.freeze({ ...QWEN4_GGUF_TITLES, ...QWEN4_GGUF_EXTRA_TITLES });
/** The canonical GGUF build a model name means ("qwen4-35b-a3b-ud-iq4_xs" or "UD-IQ4_XS" -> "UD-IQ4_XS"), else null. */
export const qwen4GgufBuildOf = (model?: string | null): string | null => { const w = String(model ?? '').toLowerCase().replace(/^qwen4-35b-a3b-/, ''); return QWEN4_GGUF_BUILDS.find(b => b.toLowerCase() === w) ?? null; };
export const qwen4GgufExtraBuildOf = (model?: string | null): string | null => { const w = String(model ?? '').toLowerCase().replace(/^qwen4-35b-a3b-/, ''); return QWEN4_GGUF_EXTRA_BUILDS.find(b => b.toLowerCase() === w) ?? null; };
export const qwen4AnyGgufBuildOf = (model?: string | null): string | null => qwen4GgufBuildOf(model) ?? qwen4GgufExtraBuildOf(model);
export const isQwen4GgufBuild = (model?: string | null) => qwen4GgufBuildOf(model) !== null;
export const isQwen4CatalogGgufBuild = (model?: string | null) => qwen4AnyGgufBuildOf(model) !== null;
/** The fit rule (qwen4_fit.py VRAM_BUILDS): the video memory, in GiB as the driver reports it, from which a card gets each build; the PLE table is Q4 unless the RAM also holds Q8_0 (qwen4_fit.ple_for). */
export const QWEN4_FIT = {
  vramBuilds: { Compact: 0, Balanced: 22, Ultra: 30 } as Record<Qwen4Build, number>,
  ple: ['Q4', 'Q8'] as const,
  defaultPle: 'Q4' as const,
};
/** The build a card of `vramGib` gets (the largest whose floor it reaches); nothing known is Compact. */
export function qwen4BuildForVram(vramGib: number | null | undefined): Qwen4Build {
  const v = Number(vramGib);
  let best: Qwen4Build = 'Compact';
  if (Number.isFinite(v) && v > 0) for (const b of QWEN4_BUILDS) if (v >= QWEN4_FIT.vramBuilds[b]) best = b;
  return best;
}
/** The builds in the order the screens list them (Compact, Balanced, Ultra, then UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS); anything else (a custom build) after them, in the order given. */
export function orderQwen4Sizes<T extends { model: string; custom?: boolean }>(sizes: T[]): T[] {
  const rank = (s: T) => {
    if (s.custom) return 10;
    const strataIdx = (QWEN4_BUILDS as readonly string[]).indexOf(s.model);
    if (strataIdx >= 0) return strataIdx;
    const ggufHit = qwen4AnyGgufBuildOf(s.model);
    if (ggufHit) return 3 + (QWEN4_GGUF_CATALOG_BUILDS as readonly string[]).indexOf(ggufHit) / 100;
    return 5;
  };
  return sizes.map((s, i) => ({ s, i })).sort((a, b) => rank(a.s) - rank(b.s) || a.i - b.i).map(x => x.s);
}
/** The chat's Effort menu for this model (the session preference "thinking"): four levels, never collapsed (qwen4_family.EFFORTS / EFFORT_WORDS). High is the default. */
export const QWEN4_EFFORT_MENU = ['Off', 'Low', 'High', 'X-High'];
export const QWEN4_DEFAULT_EFFORT_MENU = 'High';   // the model's own default (qwen4_family.DEFAULT_EFFORT)
/** The saved-setting words of the same four levels, as the settings screen shows them (run config key "effort"). */
export const QWEN4_EFFORT_CHOICES: { value: string; label: string }[] = [{ value: 'off', label: 'Off' }, { value: 'low', label: 'Low' }, { value: 'high', label: 'High' }, { value: 'xhigh', label: 'X-High' }];
/** Which native-engine setting rows a model shows: the thinking default, the draft layer and the expert skip of Ling (`isLing`), the effort and the draft layer of Qwen4 (`isQwen4`), and Loop (2 steps) only
 *  for Qwen4 with Strata's own quantization (`ownQuant4`); every other row is shown to everyone. Every other family sees none of these. */
export function nativeFieldShown(id: string, who: { isLing: boolean; isQwen4: boolean; ownQuant4: boolean; isNemo?: boolean; isGlimmer?: boolean; isDsv41?: boolean }): boolean {
  if (id === 'dsv41_effort') return who.isDsv41 === true;
  if (id === 'glimmer_effort') return who.isGlimmer === true;
  if (id === 'nemo_effort') return who.isNemo === true;        // NemoChonk-Nano-95B-A7B's Effort by default (low / high / max, Off); its draft layer reuses ling_mtp
  if (id === 'ling_mtp') return who.isLing || who.isNemo === true || who.isGlimmer === true || who.isDsv41 === true;
  if (id === 'thinking' || id === 'ling_mtp' || id === 'ling_skip') return who.isLing;
  if (id === 'effort' || id === 'q4_mtp') return who.isQwen4;
  if (id === 'q4_loop') return who.isQwen4 && who.ownQuant4;
  return true;
}
/** Is this model (arch or id) Qwen4-35B-A3B. */
export const isQwen4Model = (arch?: string | null, model?: string | null) => arch === 'qwen4exp_q4_lite' || /^qwen4-35b-a3b/i.test(String(model ?? ''));
/** Parallel requests on the .strata builds (strata-q4-lite --parallel N; mirrors qwen4_family.PARALLEL_* and server/qwen4.mjs; the engine takes it since 0.2.27; the default is the catalog row's parallel_default, Q4-CORE's measured rule). Loop on = one request at a time. */
export const QWEN4_PARALLEL_CHOICES: readonly number[] = Object.freeze([1, 2, 4, 8, 16, 32, 64]);
export const QWEN4_PARALLEL_MAX = 64;
export const qwen4ParallelOffered = (build?: string | null, backend?: string | null, table: Readonly<Record<string, boolean>> = QWEN4_STRATA_READY): boolean => ['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) && String(backend ?? 'cuda').toLowerCase() !== 'metal' && table.parallel === true;

/** The RAM the system keeps while a Qwen4 model runs (owner rule, 0.2.26): the words under the two Computer use buttons (server/qwen4.mjs and qwen4_family.py have the numbers; the host test pins the three). */
export const QWEN4_RAM_RESERVE_WORK_HINT = 'Keeps 20% of memory free for other programs.';
export const QWEN4_RAM_RESERVE_PERFORMANCE_HINT = 'Keeps 2 GB of memory free for the system.';
export const qwen4RamReserveHint = (profile?: string | null): string => String(profile ?? '').toLowerCase() === 'performance' ? QWEN4_RAM_RESERVE_PERFORMANCE_HINT : QWEN4_RAM_RESERVE_WORK_HINT;

/** STRATA_QWEN4_ON_MAIN is retired (0.2.34): every Qwen4 .strata tier runs on the main `strata` engine on every backend (AMD too: no package holds strata-q4-lite), so the app has no switch for it. */

/** What choosing a word table really adds to the download, for its option's words: Control's download_extra_gb (the chosen table INSTEAD of the build's own, each counted only when it is not on
 *  the disk), never below 0.  withWordTable moves the total by the same figure, so the option and the total always agree. */
export const wordTableExtraGb = (o: { gb?: number; download_extra_gb?: number }): number => Math.max(0, Number(o.download_extra_gb ?? o.gb) || 0);

/** The extra the option SHOWS: the difference of the two totals as the card shows them (lib/format.ts sizeGb: whole GB from 1 GB up), so the figures a person sees add up (the coordinator,
 *  12-15: 39 -> 59 GB beside "+19" read wrong; 58.5 rounds up, 19.2 down).  Without a total: the extra itself, rounded the same way.  Never below 0. */
export function wordTableShownExtra(baseGb: number | null | undefined, o: { id?: string; gb?: number; download_extra_gb?: number }): number {
  const shown = (n: number) => (n < 1 ? Math.round(n * 10) / 10 : Math.round(n));
  if (typeof baseGb !== 'number' || !Number.isFinite(baseGb)) return shown(wordTableExtraGb(o));
  const after = withWordTable({ downloadGb: baseGb }, [{ id: 'bf16', download_extra_gb: Number(o.download_extra_gb ?? o.gb) || 0 }], 'bf16').downloadGb as number;
  return Math.max(0, Math.round((shown(after) - shown(baseGb)) * 10) / 10);
}

/** The Models card with the chosen word table (PLE) of a kquants build or GSQ-RCO-IQ3_S: the download total changes by what setup really fetches (the chosen table INSTEAD of the build's own:
 *  Control's ple_options[].download_extra_gb, which can be negative), and the memory line adds the RAM it takes where this PC holds it in RAM (ram_extra_gb: the same plan as setup and the TUI).
 *  The build's own table, or no choice: the figures as they are. */
export function withWordTable<F extends { ramUseGb: number; memoryGb: number }>(figures: { downloadGb?: number | null; remainingGb?: number | null; fit?: F | null },
  options: readonly { id: string; ram_extra_gb?: number; download_extra_gb?: number }[] | null | undefined, chosen: string | null | undefined): { downloadGb?: number | null; remainingGb?: number | null; fit?: F | null } {
  const o = (options ?? []).find(x => x.id === chosen && x.id !== 'default');
  if (!o) return figures;
  const dl = Number(o.download_extra_gb) || 0, ram = Number(o.ram_extra_gb) || 0;
  const r1 = (n: number) => Math.round(n * 10) / 10;
  return {
    downloadGb: typeof figures.downloadGb === 'number' ? r1(Math.max(0, figures.downloadGb + dl)) : figures.downloadGb,
    remainingGb: typeof figures.remainingGb === 'number' ? r1(Math.max(0, figures.remainingGb + dl)) : figures.remainingGb,
    fit: figures.fit ? { ...figures.fit, ramUseGb: r1(figures.fit.ramUseGb + ram), memoryGb: r1(figures.fit.memoryGb + ram) } : figures.fit,
  };
}
