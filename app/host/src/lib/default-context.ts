import type { CatalogVersion } from './native-catalog';
import { BASE_CONTEXT, cacheGb, DENSE_GB, MTP_VRAM_GB, ownPathFits, type ContextFit } from './native-fit';

/**
 * The conversation context a model opens with: 128K for every configuration, unless the person picks another (owner, 11-01). Where the
 * model's own largest choice is under 128K, that largest choice. The engine's own recommendation (catalog.recommendation.context, which the
 * Terminal still uses) is not what the app opens with.
 */
export const DEFAULT_CONTEXT = 131072;
export function defaultContext(choices: readonly number[] | null | undefined): number {
  const sizes = (choices ?? []).filter(n => Number.isFinite(n) && n > 0);
  const under = sizes.filter(n => n <= DEFAULT_CONTEXT);
  return under.length ? Math.max(...under) : sizes.length ? Math.min(...sizes) : DEFAULT_CONTEXT;
}

/** New downloads use the same starting window from Chat, Discover and the
 * guide. A family-specific placement hint can cap the default, but a general
 * recommendation or performance warning must not silently change the window. */
export function versionContext(version: CatalogVersion | undefined, choices?: readonly number[]) {
  const suggested = version?.inkling?.context ?? version?.hy4?.context ?? version?.ling32?.context ?? version?.nemochonk?.context ?? version?.glimmer?.context ?? version?.dsv41?.context;
  const normal = defaultContext(choices);
  if (!suggested || !Number.isSafeInteger(suggested) || suggested <= 0 || suggested >= normal) return normal;
  if (!choices?.length) return suggested;
  const allowed = choices.filter(n => n <= suggested && n > 0);
  return allowed.length ? Math.max(...allowed) : normal;
}

/** A prepared window stays exactly as installed. Only a new setup needs a default. */
export function openingContext(saved: number | null | undefined, choices: readonly number[] | null | undefined): number {
  return typeof saved === 'number' && Number.isSafeInteger(saved) && saved > 0 ? saved : defaultContext(choices);
}

/**
 * Graphics memory left for the model's own data after the conversation memory of this context (the app's estimate, the same figures as the This
 * computer card: dense weights and buffers, the conversation cache, the draft layer). Under ONE_GB the card is tight at this context.
 */
export function roomAfterContext(vramGb: number, context: number, kv = 'int8'): number {
  const dense = Math.max(DENSE_GB - cacheGb(BASE_CONTEXT), 0) + cacheGb(context, kv);
  return vramGb - dense - MTP_VRAM_GB;
}
/** A context past 32K that leaves a card under 1 GB for the model (the 32K default would leave more); for Qwen3.6 (`fit`, from the catalog), a context
 *  that does not fit the card by its own rule (#5715, strata_control/own_path_fit.py). Said as a warning; nothing is refused or lowered. */
export function contextIsTight(vramGb: number | null | undefined, context: number, kv = 'int8', fit?: ContextFit | null): boolean {
  const vram = Number(vramGb);
  if (!Number.isFinite(vram) || vram <= 0) return false;
  if (fit) return !ownPathFits(fit, vram, context);
  return context > BASE_CONTEXT && roomAfterContext(vram, context, kv) < 1;
}
