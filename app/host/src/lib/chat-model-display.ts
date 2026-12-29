import type { NativeFamily } from './native';
import {
  DISCOVER_MODEL_TITLES,
  DSV41_FAMILY,
  GLIMMER_FAMILY,
  HY4_FAMILY,
  INKLING_FAMILY,
  LING_FAMILY,
  NEMOCHONK_FAMILY,
  catalogVersionLabel,
  displayModelTitle,
  nativeCatalogModels,
  nativeVersionLabel,
  type CatalogModel,
  type CatalogVersion,
} from './native-catalog';
import { QWEN4_FAMILY } from './qwen4';

export interface LocalModelLike {
  model: string;
  label?: string;
  model_name?: string;
  custom?: boolean;
  display_name?: string;
  base_family?: string;
}

export interface ChatLocalModelDisplay {
  title: string;
  subtitle: string | null;
  familyKey: string;
  logoTitle: string;
  quantLabel: string | null;
}

const normId = (value?: string | null) => String(value ?? '').trim().toLowerCase();

const SLUG_FAMILY_PATTERNS: readonly [RegExp, string][] = [
  [/qwen\s*4[-_.\s]*35b|qwen4[-_.\s]/i, QWEN4_FAMILY],
  [/qwen\s*3[._-]?8|flash[-_.\s]*next/i, 'qwen3.8'],
  [/nemochonk|mistral[-_.\s]*5/i, NEMOCHONK_FAMILY],
  [/hy\s*4(?:[._-]?1)?[-_.\s]*flash|hy4[-_.\s]/i, HY4_FAMILY],
  [/deepseek[-_.\s]*v?4[._-]?1|dsv41|deepseek41/i, DSV41_FAMILY],
  [/glimmer|muse[-_.\s]*glimmer/i, GLIMMER_FAMILY],
  [/ling[-_.\s]*3[._-]?2/i, LING_FAMILY],
  [/inkling[-_.\s]*2/i, INKLING_FAMILY],
  [/qwen\s*3[._-]?6|35b[-_.]?a3b|ornith/i, 'qwen3.6'],
];

function inferFamilyKey(item: LocalModelLike): string | null {
  if (item.base_family) {
    const base = item.base_family.toLowerCase();
    if (DISCOVER_MODEL_TITLES[base]) return base;
    if (['qwen', 'swift', 'coder', 'unsloth', 'gyro', 'nvfp4'].includes(base)) return 'qwen3.8';
    if (base === 'qwen36' || base === 'ornith') return 'qwen3.6';
  }
  const probe = `${item.model ?? ''} ${item.label ?? ''} ${item.model_name ?? ''}`;
  for (const [pattern, family] of SLUG_FAMILY_PATTERNS) {
    if (pattern.test(probe)) return family;
  }
  return null;
}

function inferQuantFallback(item: LocalModelLike, familyKey: string | null): string | null {
  const raw = (item.model || '').trim();
  if (!raw) return null;
  const prefixPatterns: Record<string, RegExp> = {
    [QWEN4_FAMILY]: /^qwen4[-_.]35b[-_.]a3b[-_.]/i,
    [HY4_FAMILY]: /^hy4(?:[._-]?1)?[-_.]flash[-_.]/i,
    [INKLING_FAMILY]: /^inkling[-_.]2[-_.]mini[-_.]/i,
    [LING_FAMILY]: /^ling[-_.]3[._-]?2[-_.]air[-_.]/i,
    [NEMOCHONK_FAMILY]: /^nemochonk(?:[-_.]nano[-_.]95b[-_.]a7b)?[-_.]/i,
    [GLIMMER_FAMILY]: /^(?:muse[-_.])?glimmer(?:[-_.]1[._-]?5)?[-_.]/i,
    [DSV41_FAMILY]: /^(?:deepseek[-_.]v?4[._-]?1[-_.]flash(?:[-_.]1214)?|dsv41)[-_.]?/i,
  };
  const stripped = familyKey && prefixPatterns[familyKey] ? raw.replace(prefixPatterns[familyKey], '') : raw;
  const clean = stripped.replace(/^gyro[-_.]/i, '').trim();
  if (!clean) return null;
  if (/^compact$/i.test(clean)) return 'Compact';
  if (/^balanced$/i.test(clean)) return 'Balanced';
  if (/^ultra$/i.test(clean)) return 'Ultra';
  if (/^smartest$/i.test(clean)) return 'Smartest';
  if (/^fastest$/i.test(clean)) return 'Fastest';
  const labeled = nativeVersionLabel(clean);
  if (labeled && labeled !== clean) return labeled;
  return clean.replace(/^gsq[-_.]rco[-_.]/i, 'GSQ-RCO · ').toUpperCase();
}

function resolveCatalogEntry(
  modelId: string,
  catalogGroups: readonly CatalogModel[],
): { family: CatalogModel; version: CatalogVersion } | null {
  const target = normId(modelId);
  if (!target) return null;
  for (const family of catalogGroups) {
    for (const version of family.sizes) {
      if (normId(version.id) === target) return { family, version };
    }
  }
  return null;
}

function resolveSingleDisplay(
  item: LocalModelLike,
  catalogGroups: readonly CatalogModel[],
): { title: string; familyKey: string; logoTitle: string; quantLabel: string | null } {
  if (item.custom === true) {
    const customTitle = (item.display_name || item.label || item.model_name || item.model).trim();
    const inferred = inferFamilyKey(item);
    return {
      title: customTitle,
      familyKey: `custom:${normId(item.model || customTitle)}`,
      logoTitle: inferred ? displayModelTitle(inferred, customTitle) : customTitle,
      quantLabel: null,
    };
  }
  const hit = resolveCatalogEntry(item.model, catalogGroups);
  if (hit) {
    const title = displayModelTitle(hit.family.family, hit.family.title);
    const quantLabel = catalogVersionLabel(hit.version) || null;
    return { title, familyKey: hit.family.family, logoTitle: title, quantLabel };
  }
  const inferred = inferFamilyKey(item);
  if (inferred) {
    const title = displayModelTitle(inferred, item.label || item.model_name || item.model);
    const quantLabel = inferQuantFallback(item, inferred);
    return { title, familyKey: inferred, logoTitle: title, quantLabel };
  }
  const fallback = (item.label || item.model_name || item.model).trim();
  const cleaned = fallback.replace(/^(\S+)\s+(?=\1[\s\d._-])/i, '').trim() || fallback;
  return { title: cleaned, familyKey: `other:${normId(cleaned)}`, logoTitle: cleaned, quantLabel: null };
}

/**
 * Clean canonical presentation for a local model in the chat top-bar chip and dropdown:
 * - Always uses the clean canonical family title (e.g. "Qwen4 35B", never "Qwen Qwen4-35B-A3B Compact" or "qwen4-35b-a3b-compact").
 * - Only attaches a quiet secondary quant caption when >1 quant of the same family is present locally.
 */
export function chatLocalModelDisplay(
  item: LocalModelLike,
  families?: readonly NativeFamily[] | null,
  allLocalItems?: readonly LocalModelLike[] | null,
): ChatLocalModelDisplay {
  const groups = families?.length ? nativeCatalogModels([...families]) : [];
  const resolved = resolveSingleDisplay(item, groups);
  let sameFamilyCount = 1;
  if (allLocalItems && allLocalItems.length > 1) {
    const distinctIds = new Set<string>();
    for (const other of allLocalItems) {
      const otherResolved = resolveSingleDisplay(other, groups);
      if (otherResolved.familyKey === resolved.familyKey) {
        distinctIds.add(normId(other.model || other.label || other.model_name));
      }
    }
    sameFamilyCount = distinctIds.size;
  }
  const subtitle = sameFamilyCount > 1 && resolved.quantLabel && resolved.quantLabel.toLowerCase() !== resolved.title.toLowerCase()
    ? resolved.quantLabel
    : null;
  return {
    title: resolved.title,
    subtitle,
    familyKey: resolved.familyKey,
    logoTitle: resolved.logoTitle,
    quantLabel: resolved.quantLabel,
  };
}
