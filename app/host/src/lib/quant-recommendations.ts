import { QWEN4_FAMILY, qwen4Contexts, qwen4KvChoices } from './qwen4';
import { profileMemory, profileStreams, profileTransferGb, ramBuild, starterPle, starterStorageGb } from './starter';
import type { NativeState } from './native';
import { rolesForConfig, rows, vramOn } from './gpu-roles';
import type { CatalogVersion } from './native-catalog';
import { DEFAULT_CONTEXT, versionContext } from './default-context';
import {
  BASE_CONTEXT, cacheGb, DENSE_GB, DRAFTER_VRAM_GB, estimatedFit, fitOn, ownPathFits, sharesMemory, versionMemoryGb, vendorName,
  type CacheChoice, type FitHardware, type VersionFit,
} from './native-fit';
import { canSuggest, exactPick, loadUnavailable, modelHardware, modelUnavailable, qwen4DeviceMatches } from './model-pick';

export type QuantGoal = 'system' | 'speed' | 'quality';
type Probe = NativeState | null | undefined;

type LocalModel = NonNullable<NativeState['installed']>['models'][number];

function ready(saved: LocalModel, native: NativeState) {
  if (saved.retired || (saved.readiness ? saved.readiness.action !== 'load'
      : !saved.ready || saved.missing_files?.length || saved.settings_epoch?.refresh || saved.move?.ok)) return false;
  if (saved.gpu == null && saved.gpuRoles == null && !saved.gpuNone) return true;
  const hw = native.hardware;
  return !!hw?.gpus && !rolesForConfig(saved, rows(hw.gpus, hw.engine_vendor)).invalid;
}

/** A run config requiring repair, new device roles, a refresh or conversion needs
 * a different action. Never label it as a directly loadable version. */
export function quantReadyIds(native?: Probe): Set<string> {
  const ids = new Set<string>();
  if (!native?.installed) return ids;
  for (const saved of native.installed.models)
    if (ready(saved, native) && (native.catalog || !loadUnavailable(saved.model, native))) ids.add(saved.model);
  for (const family of native.catalog?.families ?? []) for (const size of family.sizes ?? []) {
    if (!ids.has(size.id)) continue;
    const version = { ...size, edition:'', sourceFamily:family.family, images:family.images };
    if (modelUnavailable(version, native)) ids.delete(size.id);
  }
  return ids;
}

const installed = (v: CatalogVersion, n: NativeState) => n.installed?.models.find(m => m.model === v.id);
function catalogRow(v: CatalogVersion, n: NativeState) {
  const matches = n.catalog?.families?.find(f => f.family === v.sourceFamily)?.sizes?.filter(s => s.id === v.id);
  if (matches?.length !== 1 || matches[0].model !== v.model) return;
  // Never repopulate missing fit or engine fields from a stale menu item.
  return { ...matches[0], edition: v.edition, images: matches[0].images ?? v.images, sourceFamily: v.sourceFamily };
}

/** The same guard runs for pointer selection, keyboard confirmation and the final handoff.
 * A slow fit or an interrupted download still permits an explicit manual choice. */
export function quantUnavailable(v: CatalogVersion, native: Probe): string | null {
  if (!native || native.checking) return 'Waiting for GPU information…';
  if (!native.available || native.error || native.catalog?.error) return 'Model catalog unavailable';
  if (!native.installed?.models) return 'Checking installed models…';
  const reason = modelUnavailable(v, native);
  if (reason) return reason;
  const saved = installed(v, native);
  if (v.custom || saved?.custom) {
    const matches = v.custom && saved?.custom && (!saved.base_family || saved.base_family === v.sourceFamily)
      && (!saved.base_model || saved.base_model === v.model);
    return matches ? null : 'This version is no longer available.';
  }
  const current = catalogRow(v, native);
  if (!current) return 'This version is no longer available.';
  // An engine or catalog refresh can invalidate the row while a menu is open.
  return modelUnavailable(current, native);
}

function savedAllocation(saved: LocalModel | undefined, native: NativeState): FitHardware | null | undefined {
  if (!saved || (saved.gpu == null && saved.gpuRoles == null && !saved.gpuNone)) return;
  const cards = rows(native.hardware?.gpus, native.hardware?.engine_vendor);
  const { roles, invalid } = rolesForConfig(saved, cards);
  if (invalid || !roles) return null;
  const main = cards.find(c => roles[c.index] === 'main');
  if (!main) return null;
  return { ram_gb: native.hardware?.ram_gb, vram_gb: vramOn(roles, cards),
    shared: sharesMemory(main), gpuLimit: main.unified_gb || main.vram_gb || undefined };
}

function selectedPle(v: CatalogVersion, native: NativeState, cache?: CacheChoice | null, saved?: LocalModel) {
  const manual = !cache?.pleModel || cache.pleModel === v.id ? cache?.ple : undefined;
  return manual ?? saved?.q4Ple ?? starterPle(v, native);
}

/** Apply the current cache and GPU allocation on top of the catalog's weight fit.
 * Other engines supply their own placement verdicts, including explicit SSD traffic. */
export function quantFit(v: CatalogVersion, native: Probe, cache?: CacheChoice | null, hardware?: FitHardware | null): VersionFit {
  if (!native || native.checking || hardware === null) return 'unknown';
  const detected = modelHardware(native);
  if (!detected.gpu || (!detected.shared && !detected.vram_gb)) return 'unknown';
  const saved = installed(v, native);
  const allocation = hardware ?? savedAllocation(saved, native);
  if (allocation === null) return 'unknown';
  const hw = allocation ? { ...detected, ...allocation } : detected;
  const fit = estimatedFit(v, hw);
  if (fit === 'unknown' || (!v.qwen4 && fit !== 'fits')) return fit;
  const choices = v.qwen4?.contexts ?? v.glimmer?.contexts ?? v.dsv41?.contexts ?? native.catalog?.contexts;
  if (choices != null && !Array.isArray(choices)) return 'unknown';
  const context = cache?.context ?? saved?.context ?? versionContext(v, choices);
  if (!Number.isSafeInteger(context) || context <= 0) return 'unknown';
  const kv = cache?.kv ?? saved?.kv ?? v.qwen4?.kv ?? 'int8';
  const ram = hw.ram_gb ?? 0, vram = hw.vram_gb ?? 0;
  const shape = v.glimmer ?? v.dsv41 ?? v.hy4 ?? v.inkling ?? v.ling32 ?? v.nemochonk;
  if (shape) {
    if (shape.placement?.ssd_gb || shape.mode === 'near_resident_ssd') return 'ssd';
    if (shape.context != null && (!Number.isSafeInteger(shape.context) || context > shape.context)) return 'unknown';
    if (shape.unified != null && shape.unified !== hw.shared) return 'unknown';
    if (shape.placement) {
      const { ram_gb: host, vram_gb: device } = shape.placement;
      if (![host, device].every(n => Number.isFinite(n) && n >= 0) || host + device <= 0) return 'unknown';
      if (host + device > ram + vram || (hw.shared ? device > (hw.gpuLimit ?? ram + vram) :
          host > ram || device > vram)) return 'ssd';
    } else {
      const size = v.hy4?.ram_need_gb ?? versionMemoryGb(v);
      if (!size || !Number.isFinite(size) || size <= 0) return 'unknown';
      if (size > (v.hy4?.gguf ? ram : ram + vram)) return 'ssd';
    }
  } else if (v.qwen4) {
    const q = v.qwen4;
    if (!qwen4DeviceMatches(v, native, detected)) return 'unknown';
    // The fit verdict covers the planned context and cache. A selectable
    // longer window or heavier cache needs its own plan.
    const planned = q.context ?? DEFAULT_CONTEXT;
    const contexts = q.contexts ?? qwen4Contexts(v.model);
    const formats = qwen4KvChoices(v.model, q.backend);
    const choices = q.kv_choices ?? formats;
    const base = q.kv ?? 'int8';
    if (!Number.isSafeInteger(planned) || context > planned ||
        !Array.isArray(contexts) || !contexts.includes(context) || !Array.isArray(choices) ||
        ![kv, base].every(k => choices.includes(k) && formats.includes(k)) ||
        cacheGb(context, kv) > cacheGb(planned, base)) return 'unknown';
    const ple = selectedPle(v, native, cache, saved);
    const spill = q.mode === 'hybrid' ? Math.max(0, detected.vram_gb - vram) : 0;
    const budget = profileMemory(v, ple);
    if (!budget && ple === 'bf16') return 'unknown';
    if (profileStreams(v, ple)) return 'ssd';
    // When the saved card is smaller, each additional GiB offloaded to
    // system RAM needs space beyond the original hybrid estimate.
    if (budget && budget.ram + spill > ram + (hw.shared ? vram : 0)) return 'ssd';
    return fit;
  } else if (v.context_fit) {
    if (!ownPathFits(v.context_fit, hw.shared ? ram + vram : vram, context)) return 'unknown';
  } else if (['qwen', 'swift', 'coder', 'unsloth'].includes(v.sourceFamily)) {
    const requested = cache?.drafter ?? (saved?.draftLayer === false ? 'off' : saved?.drafting ?? 'mtp');
    const drafter = Object.hasOwn(DRAFTER_VRAM_GB, requested) ? requested : 'mtp';
    const dense = DENSE_GB - cacheGb(BASE_CONTEXT) + cacheGb(context, kv) + DRAFTER_VRAM_GB[drafter];
    if (!hw.shared && dense > vram) return 'unknown';
    // The shared pool also holds the cache and draft layer when the GPU has no dedicated memory.
    const adjusted = hw.shared ? { ram_gb: ram + vram - dense, vram_gb: 0 } : hw;
    if (!adjusted.ram_gb || adjusted.ram_gb <= 0) return 'unknown';
    if (v.experts_gb > 0 && fitOn(v, adjusted, true, { context, kv, drafter }).spillGb > 0) return 'ssd';
  }
  return 'fits';
}

// Explicit tiers from the engine catalog. Never infer speed or fidelity from file size
// or compare a modified checkpoint (Swift, Coder, Ornith, etc.) with its base model.
const QUALITY_TIERS = [
  ['unsloth', 'Q8_0', 'UD-Q6_K_XL', 'UD-Q5_K_XL', 'UD-Q4_K_XL'],
  ['qwen36', 'Q8_0', 'UD-Q6_K_XL', 'UD-Q4_K_XL'],
  ['inkling-2-mini', 'SQ-20', 'SQ-15', 'SQ-10'],
  ['hy4-flash', 'SQ-128', 'SQ-96', 'SQ-64'],
  ['qwen4-35b-a3b', 'Ultra', 'Balanced', 'Compact'],
  ['nemochonk', 'Ultra', 'Compact'],
];

/** These two starters can use an explicit Control drive plan. Keep them out
 * of in-memory rankings and never infer drive support from a memory shortfall. */
function plannedStreaming(v: CatalogVersion, native: NativeState, ple: string,
    cache?: CacheChoice | null, hardware?: FitHardware | null) {
  const q = v.qwen4;
  if (!q || !profileStreams(v, ple) || !profileMemory(v, ple) || q.mode === 'short' ||
      quantFit(v, native, cache, hardware) !== 'ssd') return false;
  const hw = modelHardware(native);
  // A plan made for the full card cannot certify a different allocation.
  if (hardware && ((hardware.vram_gb ?? hw.vram_gb) < hw.vram_gb ||
      (hardware.ram_gb ?? hw.ram_gb ?? 0) < (hw.ram_gb ?? 0))) return false;
  if (q.mode === 'drive') return true;
  // With a BF16 table on disk, the base build still has to fit.
  return quantFit(v, native, {context:cache?.context ?? q.context ?? DEFAULT_CONTEXT,
    kv:cache?.kv, ple:'default', pleModel:v.id}, hardware) === 'fits';
}

/** Shared by the first Chat, Discover and the version picker. A disk shortage
 * can be fixed in a folder review, but must never earn a recommendation. */
export function quantEligibility(v: CatalogVersion, native: NativeState, cache?: CacheChoice | null,
    hardware?: FitHardware | null, purpose: 'memory' | 'starter' = 'memory'): 'eligible' | 'storage' | null {
  if (!native.installed || v.custom || v.offered === false || modelUnavailable(v, native)) return null;
  const current = catalogRow(v, native);
  if (!current || current.custom || current.offered === false) return null;
  const saved = installed(v, native);
  if (saved) {
    if (saved.custom || !ready(saved, native)) return null;
  } else if (current.installed || current.files_on_disk || !(current.download_gb > 0) || !Number.isFinite(current.download_gb)) {
    return null;
  }
  const ple = selectedPle(current, native, cache, saved);
  const preset = purpose === 'starter' && !saved ? starterPle(current, native) : undefined;
  if (preset && (ple !== preset || !profileMemory(current, preset))) return null;
  if (preset && profileStreams(current, preset)) {
    if (!plannedStreaming(current, native, preset, cache, hardware)) return null;
  } else if (!canSuggest(current, native) || quantFit(current, native, cache, hardware) !== 'fits') return null;
  if (!saved) {
    const remaining = profileTransferGb(current, ple);
    if (!remaining) return null;
    if (native.downloadFreeBytes != null &&
        (!Number.isFinite(native.downloadFreeBytes) || native.downloadFreeBytes < starterStorageGb(current, remaining) * 1e9)) return 'storage';
  }
  return 'eligible';
}

/** Resolve the same small set from the complete catalog on each surface.
 * Pick the tested GSQ build by system RAM. Only a fresh target gets a
 * table preset. Compact and the smaller transfer remain alternatives. */
export function starterSelection(native: NativeState) {
  const sources = native.catalog?.families ?? [];
  const hw = modelHardware(native);
  const family = sources.find(f => f.family === QWEN4_FAMILY);
  const inkling = sources.find(f => f.family === 'inkling-2-mini');
  if (!family?.sizes.length) return null;
  const intel = vendorName(native.hardware?.engine_vendor || hw.gpu?.vendor) === 'intel';
  const gsq = ramBuild(native);
  const builds = [gsq, 'Compact', intel ? 'UD-Q4_K_XL' : 'Balanced', 'SQ-10'];
  const candidates: CatalogVersion[] = [];
  let storage: CatalogVersion | undefined;
  for (const model of builds) {
    const source = model === 'SQ-10' ? inkling : family;
    if (!model || !source || source.available === false || source.feed || source.experimental) continue;
    const matches = source.sizes.filter(v => v.model === model && !v.custom);
    if (matches.length !== 1) continue;
    const v: CatalogVersion = { ...matches[0], edition: '', sourceFamily: source.family, images: source.images };
    if (v.files_on_disk || v.installed || installed(v, native) || quantUnavailable(v, native)) continue;
    const ple = starterPle(v, native);
    if (model === gsq && !ple) continue;
    const allowed = quantEligibility(v, native, null, undefined, 'starter');
    if (!allowed) continue;
    const q = v.qwen4;
    if (q && model !== gsq) {
      const budget = profileMemory(v, ple);
      if (!budget || (hw.ram_gb ?? 0) + (hw.shared ? hw.vram_gb : 0) < budget.ram + 2 ||
          (!hw.shared && model !== 'UD-Q4_K_XL' && hw.vram_gb < 11.5) || (model === 'Balanced' && q.mode === 'hybrid')) continue;
    }
    if (allowed === 'storage') storage ??= v;
    else candidates.push(v);
  }
  // A modern host that explicitly reports an unknown free-space reading
  // can still open review. Withhold the automatic recommendation until verified.
  const unverified = native.downloadFreeBytes == null && (native.packaged || native.downloadFreeBytes === null);
  return { pick:unverified ? undefined : candidates[0], candidates, storage, unverified };
}

/** Resolve once per complete display family, before applying search or group filters.
 * A recommendation is advice only. It never changes selection or initiates a transfer. */
export function quantRecommendations(versions: readonly CatalogVersion[], native: Probe, cache?: CacheChoice | null,
    hardware?: FitHardware | null): Map<string, QuantGoal> {
  const goals = new Map<string, QuantGoal>();
  if (!versions.length || !native?.available || !native.installed || !native.catalog || native.checking || native.error ||
      native.catalog.error || hardware === null || !modelHardware(native).gpu) return goals;
  const eligible = versions.filter(v => quantEligibility(v, native, cache, hardware) === 'eligible');
  const put = (v: CatalogVersion | undefined, goal: QuantGoal) => {
    if (v && !goals.has(v.id)) goals.set(v.id, goal);
  };
  const starter = starterSelection(native);
  const exact = versions.filter(v => {
    if (!starter || installed(v, native)) return exactPick(v, native) && eligible.includes(v);
    const pick = starter.pick;
    return pick && v.id === pick.id && v.sourceFamily === pick.sourceFamily && v.model === pick.model &&
      quantEligibility(v, native, cache, hardware, 'starter') === 'eligible';
  });
  if (exact.length === 1) put(exact[0], 'system');
  const gsq = eligible.filter(v => v.sourceFamily === 'qwen');
  if (gsq.some(v => ['IQ2_XS', 'IQ3_XXS', 'IQ3_S'].includes(v.model)))
    put(gsq.find(v => v.model === 'Q2_0'), 'speed');
  for (const [family, ...tiers] of QUALITY_TIERS) {
    const comparable = tiers.map(code => eligible.find(v => v.sourceFamily === family && v.model === code)).filter(Boolean);
    if (comparable.length > 1) {
      put(comparable[0], 'quality');
      break;
    }
  }
  return goals;
}
