/**
 * Pure tray engine status projector (#5088): computes safe model label + state
 * and Load-last / Unload eligibility for the native tray menu.
 */
import type { NativeInstance, NativeState } from './native';

export type TrayEngineState = 'stopped' | 'loading' | 'running' | 'error';

export interface TrayEngineSummary {
  engineState: TrayEngineState;
  engineModel: string;
  canLoadLast: boolean;
  canUnload: boolean;
  lastModelId: string | null;
}

function cleanModelLabel(raw: string | null | undefined): string {
  const s = String(raw ?? '').trim();
  if (!s || /[\\/]|\.\.|:\/\//.test(s)) return '';
  return s.replace(/[\r\n\t\x00-\x1f]/g, '').slice(0, 48).trim();
}

function modelLabelFor(native: NativeState | null, modelId: string | null | undefined, fallback?: string | null): string {
  if (modelId && native?.catalog?.families) {
    const fam = native.catalog.families.find(f => f.sizes.some(sz => sz.id === modelId));
    if (fam?.title) return cleanModelLabel(fam.title);
  }
  return cleanModelLabel(fallback) || cleanModelLabel(modelId);
}

export function trayEngineSummary(native: NativeState | null | undefined): TrayEngineSummary {
  if (!native) {
    return { engineState: 'stopped', engineModel: '', canLoadLast: false, canUnload: false, lastModelId: null };
  }
  const instances = native.instances ?? [];
  const loadingInst: NativeInstance | undefined = instances.find(i => i.status === 'loading');
  const readyInst: NativeInstance | undefined = instances.find(i => i.status === 'ready');
  const errorInst: NativeInstance | undefined = instances.find(i => i.status === 'error');
  const loadingJob = (native.jobs ?? []).find(j => j.kind === 'load' && j.state === 'running');
  const failedJob = [...(native.jobs ?? [])].reverse().find(j => j.kind === 'load' && j.state === 'error');

  let engineState: TrayEngineState = 'stopped';
  let engineModel = '';

  if (loadingInst || loadingJob) {
    engineState = 'loading';
    engineModel = modelLabelFor(native, loadingInst?.model ?? loadingJob?.model, loadingInst?.label);
  } else if (readyInst) {
    engineState = 'running';
    engineModel = modelLabelFor(native, readyInst.model, readyInst.label);
  } else if (errorInst || failedJob) {
    engineState = 'error';
    engineModel = modelLabelFor(native, errorInst?.model ?? failedJob?.model, errorInst?.label);
  }

  const canUnload = Boolean(readyInst || loadingInst);
  const lastId = native.lastLoadedModel ?? null;
  const lastInstalledReady = Boolean(
    lastId && native.installed?.models?.some(m => m.model === lastId && m.ready),
  );
  const canLoadLast = Boolean(
    native.available && !canUnload && engineState !== 'loading' && lastInstalledReady,
  );

  return {
    engineState,
    engineModel,
    canLoadLast,
    canUnload,
    lastModelId: lastInstalledReady ? lastId : null,
  };
}
