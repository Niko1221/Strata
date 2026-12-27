import { gpuReason, backendReason } from '../../server/model-support.mjs';
import { cardRoomGb, estimatedFit, fitOn, runCards, sharesMemory, vendorName } from './native-fit.ts';
import type { NativeState } from './native';
import type { CatalogVersion } from './native-catalog';

const SHAPE_BY_FAMILY: Record<string, string> = {
  'inkling-2-mini': 'inkling2',
  'hy4-flash': 'hy4',
  'ling-3.2-air': 'ling32',
  'nemochonk': 'nemochonk',
  'glimmer': 'glimmer',
  'deepseek41': 'dsv41',
  'qwen4-35b-a3b': 'q4_lite',
};

/** True when `family` runs on its own shape engine (e.g. `strata-inkling` or `strata-hy4`) and that shape engine or a ready model of that family is already installed. */
export const shapeEngineUsable = (native: NativeState | null | undefined, family?: string | null): boolean => {
  if (!family || !native) return false;
  const shape = SHAPE_BY_FAMILY[family];
  if (!shape) return false;
  const entries = native.engine?.shapes?.filter(s => s.shape === shape);
  if (entries?.length) {
    const vendor = vendorName(native.hardware?.engine_vendor || modelHardware(native).gpu?.vendor);
    return entries.some(s => s.usable === true && (!s.backend || !vendor || vendorName(s.backend) === vendor));
  }
  // A Qwen4 run configuration can belong to the main engine or q4-lite.
  // Its presence alone cannot prove that a suitable engine is installed.
  if (shape === 'q4_lite') return false;
  const prefix = `${family}-`;
  return (native.installed?.models ?? []).some(m => m.ready === true && !m.missing_files?.length && !m.retired && m.model.toLowerCase().startsWith(prefix));
};

function compatibleEngine(native: NativeState, family: string, version?: CatalogVersion, id?: string) {
  if (native.engine?.usable !== false && !native.engine?.wrongMake) return true;
  if (family === 'qwen4-35b-a3b' && (version?.qwen4?.main_route || version?.format === 'gguf' ||
      !/^(?:qwen4-35b-a3b-)?(Compact|Balanced|Ultra)$/i.test(version?.model ?? id ?? ''))) return false;
  return shapeEngineUsable(native, family);
}

export function gpuUnavailable(native: NativeState | null | undefined) {
  if (native?.checking || (native?.packaged && !native.hardware?.gpus)) return 'Waiting for GPU information…';
  return gpuReason(native?.hardware);
}

export function loadUnavailable(id: string, native: NativeState, version?: CatalogVersion) {
  const family = version?.sourceFamily ?? Object.keys(SHAPE_BY_FAMILY).find(f => id?.startsWith(f + '-')) ?? id;
  const reason = gpuUnavailable(native) || backendReason(native.hardware, family, version?.model ?? id, version);
  if (reason) return reason;
  if (!compatibleEngine(native, family, version, id)) return native.engine?.notice || 'Install a compatible engine to load this model.';
  if (version?.qwen4?.mode === 'short' || version?.qwen4?.feasible === false ||
      version?.glimmer?.feasible === false || version?.dsv41?.feasible === false ||
      version?.ling32?.feasible === false || version?.nemochonk?.feasible === false) return 'This model does not fit the selected setup.';
  return null;
}

/** Some older builds are still runnable from disk after leaving the download catalog. */
export function modelUnavailable(version: CatalogVersion, native: NativeState): string | null {
  const source = native.catalog?.families?.find(f => f.family === version.sourceFamily);
  if (source?.available === false) return source.unavailable_reason || 'Not supported by this engine';
  if (version.needsNewerEngine || version.engine_has_program === false) return 'Needs an engine update';
  const reason = gpuUnavailable(native) || backendReason(native.hardware, version.sourceFamily, version.model, version);
  if (reason) return reason;
  const saved = native.installed?.models.find(m => m.model === version.id);
  if (saved?.retired) return saved.retired.refusal || 'No longer offered';
  const ready = saved?.ready && !saved.missing_files?.length;
  // A retired catalog entry can still load as-is. Re-preparing it would require
  // an install that the engine now refuses, even if a stale config says ready.
  if (version.offered === false && (!ready || saved.settings_epoch?.refresh || saved.move?.ok))
    return version.offered_note || 'No longer offered';
  if (ready) return loadUnavailable(version.id, native, version);
  return null;
}

/** The shared part of an iGPU's address space is already in RAM, even if a
 * legacy low-memory recommendation from Control counted it a second time. */
export function modelHardware(native: NativeState) {
  const { gpus, engine_vendor, ram_gb } = native.hardware ?? {};
  const cards = runCards(gpus, engine_vendor);
  const vram_gb = cardRoomGb(cards);
  const gpu = cards.find(card => cardRoomGb([card]) === vram_gb);
  const shared = !!gpu && sharesMemory(gpu);
  const gpuLimit = shared && gpu ? gpu.unified_gb || gpu.vram_gb || undefined : undefined;
  return { gpu, ram_gb, vram_gb, shared, gpuLimit };
}

/** A placement belongs to a specific build and backend. Keep older builds
 * manually selectable while withholding unverified hardware claims. */
export function qwen4DeviceMatches(version: CatalogVersion, native: NativeState, hw = modelHardware(native)) {
  const q = version.qwen4;
  const vendor = vendorName(native.hardware?.engine_vendor || hw.gpu?.vendor);
  return !!q && !!hw.gpu && version.sourceFamily === 'qwen4-35b-a3b' &&
    q.build === version.model && q.feasible !== false && q.engine_exists === true &&
    !!q.backend && ['cuda', 'hip', 'sycl', 'metal'].includes(q.backend) && vendorName(q.backend) === vendor &&
    compatibleEngine(native, version.sourceFamily, version);
}

export function exactPick(version: CatalogVersion, native: NativeState) {
  const pick = native.catalog?.recommendation;
  return !!pick?.family && !!pick.model && pick.family === version.sourceFamily &&
    pick.model === version.model && !version.custom;
}

/** Separate suggestion eligibility from the manual ability to run on SSD. */
export function canSuggest(version: CatalogVersion, native: NativeState) {
  if (!native.available || native.checking || native.error || native.catalog?.error || version.custom ||
      version.offered === false || !compatibleEngine(native, version.sourceFamily, version) ||
      version.glimmer?.feasible === false || version.dsv41?.feasible === false || version.ling32?.feasible === false ||
      version.nemochonk?.feasible === false || version.qwen4?.mode === 'short' || modelUnavailable(version, native)) return false;
  const hw = modelHardware(native);
  if (!hw.gpu || (!hw.shared && !hw.vram_gb) || !Number.isFinite(hw.ram_gb)) return false;
  if (version.qwen4 && !qwen4DeviceMatches(version, native, hw)) return false;
  return estimatedFit(version, hw) === 'fits';
}

export function isModelPick(version: CatalogVersion, native: NativeState): boolean {
  return exactPick(version, native) && canSuggest(version, native);
}

/** File size and likely runtime placement answer different questions. Control
 * warns at 4 GB of streamed experts. Do not invent a split for other engines. */
export function expectedSsdGb(version: CatalogVersion, native: NativeState): number {
  const placement = (version.hy4 ?? version.inkling ?? version.ling32 ?? version.nemochonk ?? version.glimmer ?? version.dsv41)?.placement;
  if (placement) return placement.ssd_gb > 0 ? placement.ssd_gb : 0;
  if (!['qwen', 'coder', 'swift', 'unsloth'].includes(version.sourceFamily) || !(version.experts_gb > 0)) return 0;
  const hw = modelHardware(native);
  if (!hw.gpu || !hw.ram_gb || hw.gpu.vendor === 'apple') return 0;
  const { spillGb } = fitOn(version, hw);
  return spillGb >= 4 ? Math.round(spillGb) : 0;
}
