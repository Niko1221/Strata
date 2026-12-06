import { get, send } from './client';

export interface HostModelVariant {
  id: string;
  name?: string;
  family?: string;
  quant?: string;
  label?: string;
  params?: string;
  blurb?: string;
  diskGb?: number;
  contextMax?: number;
  minMemoryGb?: number;
  state?: string;
  role?: string;
  designOnly?: boolean;
}

export interface HostModels {
  mode?: string;
  current?: string | null;
  loaded?: string | null;
  variants?: HostModelVariant[];
}

export async function listModels(): Promise<HostModels | null> {
  try {
    return await get<HostModels>('/api/models', 15_000);
  } catch {
    return null;
  }
}

export interface HostNativeState {
  available?: boolean;
  summary?: string;
  error?: string;
  instances?: Array<{
    id: string;
    model?: string;
    variantId?: string;
    apiModelId?: string;
    label?: string;
    status?: string;
    context?: { maxTokens?: number; usedTokens?: number };
  }>;
  defaultId?: string | null;
  jobs?: Array<{
    id?: string;
    kind?: string;
    state?: string;
    summary?: string | null;
    error?: string | null;
    model?: string;
  }>;
  catalog?: unknown;
  installed?: {
    models?: Array<{
      model: string;
      model_name?: string;
      diskGb?: number;
      context?: number;
      ready?: boolean;
      backend?: string;
      lowRamMode?: string;
    }>;
  } | null;
}

export async function nativeState(): Promise<HostNativeState | null> {
  try {
    // The cold native read builds the full catalog via Control; 8 s was
    // timing out during model loads and bouncing the UI onto demo rows.
    return await get<HostNativeState>('/api/native', 30_000);
  } catch {
    return null;
  }
}

export async function loadNativeModel(model: string): Promise<unknown> {
  return send('POST', '/api/native/operations', { kind: 'load', args: { model } }, 30_000);
}

/** Unload a loaded native instance by its instance id. */
export async function unloadNativeInstance(instanceId: string): Promise<unknown> {
  return send('POST', `/api/native/instances/${encodeURIComponent(instanceId)}/unload`, {}, 60_000);
}
