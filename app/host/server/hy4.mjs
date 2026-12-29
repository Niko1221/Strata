/**
 * Tencent Hy4.1-Flash (ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF, AngelSlim/Hy4.1-flash-GGUF, Xylolabs/Hy4.1-flash-GGUF)
 * and legacy local Hy4.0 `.strata` fallback:
 *  - Official Hy4.1-Flash GGUF builds (arch `hy4-flash`) across CUDA, HIP, Metal, and SYCL;
 *  - Read-only legacy Hy4.0 `.strata` packs (`SQ-64`, `SQ-96`, `SQ-128`, arch `hy4flash`) on `strata-hy4`.
 * Neither takes Flash-Next-only options (`--vram-reserve-mib`, `--pool-workers`, `--resident-budget-gib`, `--batch`, `--spec`).
 */
export const HY4_ARCH = 'hy4flash';
export const HY4_GGUF_ARCH = 'hy4-flash';
export const HY4_FAMILY = 'hy4-flash';
/** Official public ISTA-DASLab GSQ-RCO Hy4.1-Flash GGUF metadata (Q8 DFly & Q8 Vision ONLY — never BF16 DFly). */
export const HY4_GSQ_RCO_REPO = 'ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF';
export const HY4_GSQ_RCO_REVISION = 'd889a8ef40bc02a08db0719920607c095de81541';
export const HY4_GSQ_RCO_ENGRAM_FILE = 'Hy4.1-flash-Engram-BF16.gguf';
export const HY4_GSQ_RCO_ENGRAM_BYTES = 126_721_232_160;
export const HY4_GSQ_RCO_DFLY_FILE = 'dfly-Hy4.1-flash-Q8_0.gguf';
export const HY4_GSQ_RCO_DFLY_BYTES = 910_535_456;
export const HY4_DFLY_FILE = 'Hy4.1-flash-DFly2.1-Q8_0.gguf';
export const HY4_DFLY_BYTES = 907_787_200;
export const HY4_VISION_FILE = 'mmproj-Hy4.1-flash-Q8_0.gguf';
export const HY4_VISION_BYTES = 784_523_840;
export const HY4_VISION_LEGACY_FILE = 'mmproj-Hy4.1-flash-bf16.gguf';
export const HY4_GSQ_RCO_MODELS = ['GSQ-RCO-IQ2_XXS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-Q3_K_S'];
export const HY4_GSQ_RCO_ALIASES = ['GSQ-RCO-2.25', 'GSQ-RCO-2.75', 'GSQ-RCO-3.0', 'GSQ-RCO-3.5', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K'];
/** Published ISTA-DASLab GSQ-RCO, AngelSlim, and Xylolabs Hy4.1-Flash GGUF builds (terminal/strata_control/hy4_gguf.py). */
export const HY4_GGUF_MODELS = [
  ...HY4_GSQ_RCO_MODELS,
  'IQ2_CH', 'IQ2_AH', 'Q4_K_M',
  'IQ2_M', 'IQ3_XXS', 'IQ3_S', 'IQ4_XS',
];
/** Legacy Hy4.0 GGUF builds kept for read-only recognition of older local run configs. */
export const HY4_GGUF_LEGACY_MODELS = ['Q4_K_M_MTP_Q8_0', 'Q4_K_M_MTP_Q8_0_Prune25'];
/** 30x512 SWA ring KV cache footprint at 128K context (GiB): 1.70 GiB FP16 / 0.99 GiB Q8_0 (down from 5.91 GiB). */
export const HY4_SWA_KV_FP16_128K_GIB = 1.704;
export const HY4_SWA_KV_Q8_128K_GIB = 0.994;
/** Full context scale up to 1M (1,048,576) with 30x512 SWA ring KV across all 4 GPU vendors (no artificial 33K Metal cap). */
export const HY4_CONTEXTS = [4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576];
export const HY4_MAX_CONTEXT = 1048576;
/** Baseline C1 (parallel=1) default on all hardware for peak C1 speed/VRAM experts/DFly2.1; higher concurrency opt-in. */
export const HY4_DEFAULT_PARALLEL = 1;
export const HY4_PARALLEL_CHOICES = [1, 2, 4, 8];
export const HY4_DRAFTERS = ['dfly2.1', 'mtp', 'off'];
/** Official `tencent/Hy4.1-flash` / `ISTA-DASLab` GSQ-RCO / `Xylolabs` template accepts exactly 2 levels (`no_think`, `high`). */
export const HY41_OFFICIAL_EFFORTS = ['no_think', 'high'];
/** `AngelSlim/Hy4.1-flash-GGUF` template accepts 4 levels (`no_think`, `low`, `high`, `max`). */
export const HY41_EFFORTS = ['no_think', 'low', 'high', 'max'];
export const HY4_EFFORTS = ['no_think', 'high', 'max'];
/** True for Hy4.1-Flash builds carrying the official 2-level `tencent/Hy4.1-flash` template (ISTA-DASLab GSQ-RCO and Xylolabs). */
export function isHy41TwoLevelModel(id) {
  const s = String(id ?? '').trim();
  if (!s) return false;
  return /gsq[-_]?rco/i.test(s) || /(?:^|[-_])(?:iq2_m|iq3_xxs|iq3_s|iq4_xs)$/i.test(s);
}
/** True when a running Hy4.1-Flash instance exposes only the official 2-level template (`['no_think', 'high']`).
 *  Prefers the live server's advertised `reasoning_efforts` (parsed from the actual GGUF template) and falls back to model ID. */
export function isHy41TwoLevelInstance(inst) {
  const live = Array.isArray(inst?.reasoningEfforts)
    ? inst.reasoningEfforts
    : Array.isArray(inst?.metrics?.engine?.reasoning_efforts)
      ? inst.metrics.engine.reasoning_efforts
      : null;
  if (live && live.length > 0) {
    return !live.includes('low') && !live.includes('max');
  }
  return isHy41TwoLevelModel(inst?.model ?? inst?.apiModelId ?? inst?.modelId);
}
/** Map a composer/API thinking level into the wire `reasoning_effort` for a Hy4.1-Flash local instance. */
export function hy41EffortWord(thinking, inst = null) {
  const k = String(thinking ?? 'high').trim().toLowerCase();
  if (k === 'off' || k === 'none' || k === 'no_think' || k === 'disabled' || k === 'false') return 'none';
  if (isHy41TwoLevelInstance(inst)) return 'high';
  if (k === 'low') return 'low';
  if (k === 'max' || k === 'xhigh' || k === 'maximum') return 'max';
  return 'high';
}
/** Normalize any UI/client reasoning_effort into valid Hy4.1-Flash / Hy4-Flash template values ('no_think' | 'low' | 'high' | 'max'). */
export function hy4NormalizeEffort(value, opts = true) {
  const allowMax = typeof opts === 'boolean' ? opts : opts?.allowMax !== false;
  const allowLow = typeof opts === 'boolean' ? true : opts?.allowLow !== false;
  if (value === false) return 'no_think';
  const k = String(value ?? 'high').trim().toLowerCase();
  if (k === 'none' || k === 'off' || k === 'no_think' || k === 'disabled' || k === 'false') return 'no_think';
  if (k === 'low' && allowLow) return 'low';
  if ((k === 'max' || k === 'xhigh' || k === 'maximum') && allowMax) return 'max';
  return 'high';
}
export const HY4_VISION_MODES = ['auto', 'cpu', 'gpu'];
/** Current Hy4.1-Flash auto-tuning schema version for stale auto-default migration (pilot). */
export const HY4_TUNING_VERSION = 'hy41-v1';
const HY4_AUTO_FLAGS = new Set(['--context', '--expert-vram', '--vision-mode', '--draft', '--draft-model', '--draft-max', '--mtp', '--draft-tokens', '--resident-experts', '--prefill-chunk']);
export const isHy4ModelId = id => /^hy4(?:\.1)?-flash/i.test(String(id ?? ''));
export const isHy41ModelId = id => /^hy4\.1-flash/i.test(String(id ?? ''));
export const isHy4Gguf = config => config?.arch === HY4_GGUF_ARCH;
export const isHy4 = config => config?.arch === HY4_ARCH || isHy4Gguf(config) || /(^|[\\/:])strata-hy4(\.exe)?$/i.test(String(config?.exe ?? ''));
export const isHy4Family = family => family === HY4_FAMILY;
export const isHy4GgufModel = model => {
  const norm = String(model ?? '').replace(/^hy4(?:\.1)?-flash[-_]/i, '').toLowerCase();
  return [...HY4_GGUF_MODELS, ...HY4_GSQ_RCO_ALIASES, ...HY4_GGUF_LEGACY_MODELS].some(m => m.toLowerCase() === norm);
};
/** Return the picture reader file from a Hy4-Flash run config's args: `--vision <shard.strata>` (legacy `.strata`) or `--vision-shard <mmproj.gguf>` (Hy4.1 GGUF), or null if absent. */
export function hy4VisionShard(config) {
  if (!isHy4(config) || !Array.isArray(config?.args)) return null;
  const at = config.args.indexOf(isHy4Gguf(config) ? '--vision-shard' : '--vision');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}
/** Return the explicit `--vision-mode cpu|gpu` flag from a Hy4-Flash run config's args (or null when automatic). */
export function hy4VisionMode(config) {
  if (!isHy4(config) || !Array.isArray(config?.args)) return null;
  const at = config.args.indexOf('--vision-mode');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = String(config.args[at + 1] ?? '').toLowerCase();
  return val === 'cpu' || val === 'gpu' ? val : null;
}
/** Strip the picture reader flag (`--vision` / `--vision-shard`) and `--vision-mode` from a Hy4-Flash args list. */
export function withoutHy4Vision(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--vision' || list[i] === '--vision-shard' || list[i] === '--vision-mode') {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}
/** A Hy4.1-Flash GGUF start without its speculative drafter: DFly2.1 (`--draft dfly2.1`, `--draft-model F`, `--draft-max N`) or built-in MTP (`--mtp`, `--draft-tokens N`). */
export function withoutHy4GgufDrafting(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  const takes = new Set(['--draft-tokens', '--draft', '--draft-model', '--draft-max', '--draft-window']);
  for (let i = 0; i < list.length; i++) {
    const a = list[i];
    if (a === '--mtp') continue;
    if (takes.has(a)) { if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++; continue; }
    out.push(a);
  }
  return out;
}
/** Stamp Hy4.1-Flash auto-defaults separately from explicit user overrides so future updates can refresh stale defaults. */
export function hy4StampAutoDefaults(config, userArgs = []) {
  if (!isHy4Gguf(config)) return config;
  const userList = (Array.isArray(userArgs) ? userArgs : []).map(String);
  const userFlags = new Set(userList.filter(a => a.startsWith('--')));
  const args = (Array.isArray(config.args) ? config.args : []).map(String);
  const autoArgs = [];
  for (let i = 0; i < args.length; i++) {
    const tok = args[i], hasVal = tok.startsWith('--') && i + 1 < args.length && !args[i + 1].startsWith('--');
    if (HY4_AUTO_FLAGS.has(tok) && !userFlags.has(tok)) {
      autoArgs.push(tok);
      if (hasVal) autoArgs.push(args[i + 1]);
    }
    if (hasVal) i++;
  }
  return { ...config, tuning_version: HY4_TUNING_VERSION, auto_args: autoArgs, user_args: userList };
}
/** Refresh stale Hy4.1-Flash auto-defaults when `config.tuning_version !== targetVersion`, preserving explicit `user_args`. */
export function hy4AutoMigrate(config, freshAutoArgs = [], targetVersion = HY4_TUNING_VERSION) {
  if (!isHy4Gguf(config) || config?.tuning_version === targetVersion) return { config, migrated: false };
  const userArgs = (Array.isArray(config.user_args) ? config.user_args : []).map(String);
  const userFlags = new Set(userArgs.filter(a => a.startsWith('--')));
  const refresh = new Set([...HY4_AUTO_FLAGS].filter(f => !userFlags.has(f)));
  const oldArgs = (Array.isArray(config.args) ? config.args : []).map(String);
  const preserved = [];
  for (let i = 0; i < oldArgs.length; i++) {
    const tok = oldArgs[i], hasVal = tok.startsWith('--') && i + 1 < oldArgs.length && !oldArgs[i + 1].startsWith('--');
    if (refresh.has(tok)) { if (hasVal) i++; continue; }
    preserved.push(tok);
    if (hasVal) { preserved.push(oldArgs[i + 1]); i++; }
  }
  const fresh = (Array.isArray(freshAutoArgs) ? freshAutoArgs : []).map(String), added = [];
  for (let i = 0; i < fresh.length; i++) {
    const tok = fresh[i], hasVal = tok.startsWith('--') && i + 1 < fresh.length && !fresh[i + 1].startsWith('--');
    if (refresh.has(tok)) { added.push(tok); if (hasVal) added.push(fresh[i + 1]); }
    if (hasVal) i++;
  }
  return {
    config: { ...config, tuning_version: targetVersion, auto_args: added, user_args: userArgs, args: [...preserved, ...added] },
    migrated: true,
  };
}
/** Plain-English Speed Health & Bottleneck Diagnostics for Hy4.1-Flash (pilot). */
export function hy4SpeedHealth(config, telemetry = {}) {
  const tel = telemetry && typeof telemetry === 'object' ? telemetry : {};
  const args = (Array.isArray(config?.args) ? config.args : []).map(String);
  const flagVal = f => { const i = args.indexOf(f); return i >= 0 && i + 1 < args.length && !args[i + 1].startsWith('--') ? args[i + 1] : null; };
  const ctx = Number(flagVal('--context') ?? tel.context ?? 131072) || 131072;
  const kvRaw = String(tel.kv_mode ?? config?.kv ?? 'int8').toLowerCase();
  const isQ8 = kvRaw === 'int8' || kvRaw === 'q8' || kvRaw === 'q8_0';
  const kvGib = Number((((12 * ctx + 30 * 512) * (isQ8 ? 672 : 1152)) / (1024 ** 3)).toFixed(2));
  const parts = [], warnings = [];
  let hitPct = tel.expert_vram_hit_pct ?? null;
  if (hitPct == null && tel.expert_hit_rate != null) {
    const r = Number(tel.expert_hit_rate);
    hitPct = Number((r <= 1 ? r * 100 : r).toFixed(1));
  }
  if (hitPct != null) parts.push(`VRAM experts: ${Math.round(Number(hitPct))}% hit`);
  else if (flagVal('--expert-vram')) parts.push(`VRAM experts: ${flagVal('--expert-vram')} GiB pool`);
  const engramTier = String(tel.engram_tier || 'async NVMe');
  parts.push(`Engram: ${engramTier}`);
  parts.push(`KV: SWA ring ${kvGib.toFixed(2)} GiB ${isQ8 ? 'Q8_0' : 'FP16'}`);
  let dflyState = String(tel.dfly_state || '').toLowerCase();
  if (!dflyState) {
    const d = String(config?.drafting || '').toLowerCase();
    dflyState = d.includes('dfly') || args.includes('--draft-model') ? 'on' : (d === 'mtp' || args.includes('--mtp') ? 'mtp' : 'off');
  }
  if (dflyState === 'on') parts.push(`DFly2.1: ON${tel.dfly_speedup ? ` (${Number(tel.dfly_speedup).toFixed(1)}x)` : ''}`);
  else if (dflyState === 'backoff') parts.push('DFly2.1: backoff (tight VRAM)');
  else if (dflyState === 'mtp') parts.push('Drafter: MTP');
  else parts.push('DFly2.1: OFF');
  const hasVision = args.includes('--vision-shard') || args.includes('--vision');
  const visionMode = hasVision ? String(tel.vision_mode || hy4VisionMode(config) || config?.vision_mode || 'cpu').toLowerCase() : 'off';
  if (hasVision) parts.push(visionMode === 'cpu' ? 'Vision: CPU (0 VRAM)' : 'Vision: GPU');
  const otherGib = tel.other_apps_vram_gib != null ? Number(tel.other_apps_vram_gib) : 0;
  if (otherGib >= 1.5) warnings.push(`⚠ ${otherGib.toFixed(1)} GiB VRAM used by other apps — hot experts spilling to RAM`);
  const summary = warnings.length ? `${parts.join(' · ')} · ${warnings.join(' ')}` : parts.join(' · ');
  return {
    ok: warnings.length === 0,
    summary,
    warnings,
    metrics: { expert_vram_hit_pct: hitPct, engram_tier: engramTier, kv_mode: isQ8 ? 'swa_ring_int8' : 'swa_ring_fp16', kv_gib: kvGib, context: ctx, dfly_state: dflyState, dfly_speedup: tel.dfly_speedup ?? null, vision_mode: visionMode, other_apps_vram_gib: otherGib },
  };
}
