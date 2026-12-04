import type { ConfigDocument } from './config';

/** Hikari / Prism PQ2_0 and TurboQuant PTQ1_0 run on bundled PrismML, not native Q2_0 packs. */
export type StrataEngineBackend = 'PrismML' | 'TurboQuant' | 'BasinKV';

export function resolveStrataEngineBackend(
  model: { local?: unknown; quant?: string } | null | undefined,
  backendHint?: string | null,
): StrataEngineBackend | null {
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
): T {
  const backend = resolveStrataEngineBackend(model, backendHint);
  if (!backend) return doc;
  if (doc.expert['runtime.backend'] === backend) return doc;
  const expert = { ...doc.expert, 'runtime.backend': backend };
  if (backend === 'BasinKV') {
    Object.assign(expert, { 'ctx.kType': 'FP16', 'ctx.vType': 'FP16' });
  }
  return { ...doc, expert };
}
