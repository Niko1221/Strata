import type { NativeInstance } from './native';

/** The host's design-mode placeholder for the engine version; it is not an engine anyone installed. */
const PLACEHOLDER_ENGINE = /^strata-engine 0\.1\.0$/;
const SHAPE_COMPONENT_BY_ARCH: Record<string, string> = {
  qwen4exp_q4_lite: 'strata-q4-lite',
  nemochonk: 'strata-nemochonk',
  glimmer: 'strata-glimmer',
  'muse-glimmer': 'strata-glimmer',
  deepseek41: 'strata-dsv41',
  dsv41: 'strata-dsv41',
  ling32: 'strata-ling32',
  inkling2_loop: 'strata-inkling',
  hy4flash: 'strata-hy4',
};
export interface ShownEngineNative {
  available?: boolean;
  defaultId?: string | null;
  instances?: { id: string; status?: string; arch?: string | null; engineVersion?: string | null }[];
  engine?: { version?: string | null; shapes?: { component: string; version?: string | null; backend?: string | null }[] } | null;
  installed?: { engine?: { version?: string | null } | null } | null;
}
/** Use the same instance as the panel's live metrics. Older hosts may only report the installed shape. */
export function instanceEngineDetails(
  instance: Partial<Pick<NativeInstance, 'arch' | 'engineVersion' | 'backend' | 'metrics'>>,
  engine: ShownEngineNative['engine'],
) {
  const component = instance.arch ? SHAPE_COMPONENT_BY_ARCH[instance.arch] : undefined;
  const shape = component ? engine?.shapes?.find(s => s.component === component) : undefined;
  const reported = instance.metrics?.engine?.backend;
  return {
    version: instance.engineVersion?.trim() || shape?.version?.trim() || engine?.version,
    backend: instance.backend?.trim() || (typeof reported === 'string' && reported.trim()) || shape?.backend,
  };
}

/** Resolve the active default ready instance's engine version (including shape engines like strata-q4-lite, #10762). */
export function activeInstanceEngineVersion(native: ShownEngineNative | null | undefined): string | undefined {
  if (!native?.available || !native.defaultId || !Array.isArray(native.instances)) return undefined;
  const active = native.instances.find(i => i.id === native.defaultId && i.status === 'ready');
  if (!active) return undefined;
  if (typeof active.engineVersion === 'string' && active.engineVersion.trim()) return active.engineVersion.trim();
  const comp = active.arch ? SHAPE_COMPONENT_BY_ARCH[active.arch] : undefined;
  const shapeVer = comp ? native.engine?.shapes?.find(s => s.component === comp && s.version)?.version : null;
  return typeof shapeVer === 'string' && shapeVer.trim() ? shapeVer.trim() : undefined;
}
/** The engine version the app shows: the active default ready instance's resolved shape engine version (#10762),
 *  falling back to the installed generic engine version once the host has read it; never the placeholder. */
export function shownEngineVersion(native: ShownEngineNative | null | undefined, storeVersion: string | undefined): string | undefined {
  if (native?.available) return activeInstanceEngineVersion(native) ?? native.installed?.engine?.version ?? native.engine?.version ?? undefined;
  return storeVersion && !PLACEHOLDER_ENGINE.test(storeVersion) ? storeVersion : undefined;
}

