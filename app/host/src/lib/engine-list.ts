import type { NativeState } from './native';
import { nativeCatalogModels } from './native-catalog';

/** The parts of Settings > Engine that need no React: the list's shape, sizes, makes, version order, and which models need a newer engine. */
/** One engine package installed on this computer, as Control lists it (`strata components engines`, strata_control/engine_library.py). */
/** qwen, or the engine of a Qwen4 model shape: shape:<shape> (strata_control/engine_library.py SHAPE_PREFIX; an id, never shown). */
export type EngineFamily = 'qwen' | `shape:${string}`;
export interface InstalledEngine {
  family: EngineFamily;
  folder: string;
  version: string;
  backend: string;
  platform: string;
  variant: string;
  bytes: number;
  /** Active family default: the one a model starts on. */
  active: boolean;
  /** Whether a running process is currently executing from this engine folder. */
  running?: boolean;
  /** The newest one that can run on this computer. */
  newest: boolean;
  fits: boolean;
  /** Why this computer cannot run it: a code the page words, and its values. */
  why_code?: string | null;
  why_args?: string[];
  can_use: boolean;
  can_delete: boolean;
  blocked_code?: 'active' | 'running' | 'protected' | null;
  identity?: string;
  pinned?: boolean;
  fallback?: boolean;
  previous?: boolean;
  protected?: boolean;
  signed?: boolean;
  other_card?: boolean;
  test?: { mode: string; at: string; model?: string };
  build_id?: string;
  path?: string;
  root?: string;
  released_at?: string | null;
}
export interface EngineGroup {
  revision?: string;
  models?: {id: string; name: string; ready: boolean}[];
  family: EngineFamily; /** a model shape's engine: its shape (q4_lite) */ shape?: string; /** null for a shape: the page names it (engineGroupTitle) */ title: string | null; engines: InstalledEngine[]; recent_versions?: EngineOffer[]; }

/** The plain name of a model shape's engine when the catalog has no title for it (mirrors strata_control/shape_engine.py PROGRAM_TITLES). */
const SHAPE_NAMES: Record<string, string> = {
  q4_lite: 'Qwen4-35B-A3B',
  nemochonk: 'NemoChonk-Nano-95B-A7B',
  glimmer: 'Muse-Glimmer 1.5 30B',
  inkling: 'Inkling-2-Mini',
  inkling2: 'Inkling-2-Mini',
  hy4: 'Tencent Hy4.1-Flash',
  dsv41: 'DeepSeek-V4.1-Flash',
  ling32: 'Ling-3.2-Air',
};
/** The model family of the feed that runs on a shape's engine (strata_control/shape_engine.py family_of). */
const SHAPE_FAMILY_PREFIX = 'qwen4exp_';
/**
 * The heading of a group in Settings > Engine: Control's title for the Qwen engine; for a model shape's engine the model's own title from the
 * catalog, the shape's name when the catalog does not have it. No new words; the family id is never shown.
 */
export function engineGroupTitle(group: EngineGroup, catalogFamilies: readonly { family: string; title?: string | null }[] | null | undefined): string {
  if (group.title) return group.title;
  const shape = group.shape ?? (group.family.startsWith('shape:') ? group.family.slice(6) : '');
  const title = (catalogFamilies ?? []).find(f => f.family === SHAPE_FAMILY_PREFIX + shape)?.title;
  if (title?.trim()) return title.trim();
  /* One engine (owner 2026-12-14): nobody but an AMD PC sees the geometry's name q4_lite; the model's own name stands in for it (the shape stays in the data, never on the page). */
  const own = SHAPE_NAMES[shape];
  return own && !(group.engines.length > 0 && group.engines.every(e => e.backend === 'hip')) ? own : shape;
}
export interface EngineOffer {
  family: EngineFamily;
  version: string;
  bytes: number;
  identity: string;
  retry: boolean;
  repair?: boolean;
  backend?: string;
  variant?: string;
  platform?: string;
  released_at?: string | null;
  installable?: boolean;
}
export interface EngineList {
  available: boolean; policy_version?: number; comparison?: boolean; families: EngineGroup[]; total_bytes: number;
  busy?: boolean; queued?: { id: string; version: string }; notice?: string; offers?: EngineOffer[];
}

/** The make of graphics card an engine is built for, in the words a person knows. */
export const engineMake = (backend: string): string => ({ cuda: 'NVIDIA', hip: 'AMD', sycl: 'Intel', metal: 'Apple', cpu: 'CPU' } as Record<string, string>)[backend] ?? backend;

/** Logo family key for ModelLogo brand SVG marks (NVIDIA, AMD, Intel, Apple). */
export const engineVendorKey = (backend?: string | null): string => ({
  cuda: 'nvidia', nvidia: 'nvidia',
  hip: 'amd', rocm: 'amd', amd: 'amd',
  sycl: 'intel', intel: 'intel',
  metal: 'apple', apple: 'apple',
} as Record<string, string>)[String(backend ?? '').toLowerCase()] ?? '';

/** Uppercase backend/variant tag for clean engine metadata (e.g. CUDA13, ROCM, SYCL, METAL). */
export function engineBackendTag(backend?: string | null, variant?: string | null): string {
  const v = String(variant ?? '').trim();
  if (v) return v.toUpperCase();
  const b = String(backend ?? '').trim().toLowerCase();
  if (b === 'hip') return 'ROCM';
  if (b === 'cuda') return 'CUDA';
  if (b === 'sycl') return 'SYCL';
  if (b === 'metal') return 'METAL';
  return b ? b.toUpperCase() : '';
}

/** Format an ISO engine release timestamp as MM/DD/YYYY (empty when unavailable). */
export function formatEngineDate(iso?: string | null): string {
  if (!iso || typeof iso !== 'string') return '';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return '';
  const d = new Date(ts);
  const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(d.getUTCDate()).padStart(2, '0');
  const yyyy = String(d.getUTCFullYear());
  return `${mm}/${dd}/${yyyy}`;
}

/** Clean single-line engine metadata: "NVIDIA · CUDA13 · 861 MB · MM/DD/YYYY" (date omitted if offline/absent). */
export function formatEngineMeta(
  info: { backend?: string | null; variant?: string | null; bytes?: number | null; released_at?: string | null },
  locale?: string,
): string {
  const make = info.backend ? engineMake(info.backend) : '';
  const tag = engineBackendTag(info.backend, info.variant);
  const size = typeof info.bytes === 'number' && info.bytes > 0 ? engineSize(info.bytes, locale) : '';
  const date = formatEngineDate(info.released_at);
  return [make, tag && tag !== make.toUpperCase() ? tag : '', size, date].filter(Boolean).join(' · ');
}

/** "1.0 GB", or "640 MB" below a gigabyte: decimal units, like the Terminal and the release page. */
export function engineSize(bytes: number, locale?: string): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toLocaleString(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 })} GB`;
  return `${Math.max(1, Math.round(bytes / 1e6)).toLocaleString(locale)} MB`;
}

const parts = (v: string) => v.split(/[.\-+]/).map(p => (/^\d+$/.test(p) ? Number(p) : 0));
/** Is version a older than version b? ("0.1.9" < "0.1.10", "0.1.49" < "0.1.49.1"). */
export function versionLess(a: string, b: string): boolean {
  const x = parts(a), y = parts(b);
  for (let i = 0; i < Math.max(x.length, y.length); i++) if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) < (y[i] ?? 0);
  return false;
}

/**
 * The installed models that need a newer engine than `version` (the catalog's `engine_min`). A switch to an older engine warns about these and goes on:
 * Strata recommends, it does not force. Only the Qwen family has catalog minimums.
 */
export function modelsNeedingNewer(native: NativeState | null | undefined, engine: InstalledEngine): string[] {
  if (!native?.installed?.models.length || !native.catalog || engine.family !== 'qwen') return [];
  const sizes = nativeCatalogModels(native.catalog.families).flatMap(f => f.sizes) as unknown as { id: string; model: string; engine_min?: string | null }[];
  const names: string[] = [];
  for (const installed of native.installed.models) {
    const size = sizes.find(s => s.id === installed.model);
    if (size?.engine_min && versionLess(engine.version, size.engine_min)) names.push(installed.model_name || size.model || installed.model);
  }
  return names;
}

