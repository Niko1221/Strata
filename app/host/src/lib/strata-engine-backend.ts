import type { ConfigDocument } from './config';
import type { EngineConfig } from './types';

/** Use the current Host catalog. A saved adapter value can belong to a different build. */
export function offersExternalBackends(engine: Pick<EngineConfig, 'expert'> | null | undefined): boolean {
  const field = engine?.expert?.find(p => p.id === 'runtime.backend');
  // Older Hosts did not expose options. Native-only Hosts offer just Automatic.
  return !!field && (!field.options || field.options.some(value => value !== 'Automatic'));
}

export type StrataEngineBackend = 'PrismML' | 'TurboQuant' | 'BasinKV';

export function resolveStrataEngineBackend(
  model: { local?: unknown; quant?: string } | null | undefined,
  backendHint?: string | null,
  allowExternal = true,
): StrataEngineBackend | null {
  if (!allowExternal) return null;
  if (backendHint === 'PrismML' || backendHint === 'TurboQuant' || backendHint === 'BasinKV') return backendHint;
  if (!model?.local) return null;
  if (model.quant === 'PQ2_0') return 'PrismML';
  if (model.quant === 'PTQ1_0') return 'TurboQuant';
  return null;
}

/** Carry an explicit adapter choice from local model import into the run settings. */
export function pinStrataEngineBackend<T extends Pick<ConfigDocument, 'expert'>>(
  doc: T,
  model: { local?: unknown; quant?: string } | null | undefined,
  backendHint?: string | null,
  allowExternal = true,
): T {
  const backend = resolveStrataEngineBackend(model, backendHint, allowExternal);
  if (!backend) return doc;
  if (doc.expert['runtime.backend'] === backend) return doc;
  const expert = { ...doc.expert, 'runtime.backend': backend };
  if (backend === 'BasinKV') {
    Object.assign(expert, { 'ctx.kType': 'FP16', 'ctx.vType': 'FP16' });
  }
  return { ...doc, expert };
}
