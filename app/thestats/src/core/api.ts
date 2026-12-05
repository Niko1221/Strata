import type { Consent, ThermalState } from './types';

async function getJson<T>(url: string, timeout = 2200): Promise<T | null> {
  try {
    const response = await fetch(url, { signal: AbortSignal.timeout(timeout) });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

async function postJson<T>(url: string, body: unknown, timeout = 130_000): Promise<T | null> {
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeout),
    });
    if (!response.ok && response.status !== 403) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  }
}

async function firstJson<T>(paths: string[], timeout: number): Promise<T | null> {
  for (const path of paths) {
    const value = await getJson<T>(path, timeout);
    if (value) return value;
  }
  return null;
}

async function firstPost<T>(paths: string[], body: unknown, timeout: number): Promise<T | null> {
  for (const path of paths) {
    const value = await postJson<T>(path, body, timeout);
    if (value) return value;
  }
  return null;
}

/** The host serves `/api/thermal/*` in the native app; the standalone helper serves `/thermal-api/*` in web dev. */
export const thermalApi = {
  state: () => firstJson<ThermalState>(['/api/thermal/state', '/thermal-api/state'], 2500),
  consent: (consent: Consent) => firstPost<ThermalState>(['/api/thermal/consent', '/thermal-api/consent'], { consent }, 5000),
  readDie: () => firstPost<{ ok: boolean; celsius?: number; reason?: string; denied?: boolean; state?: ThermalState }>(['/api/thermal/read-die', '/thermal-api/read-die'], {}, 130_000),
};

/** A best-effort view of the host's monitor endpoint. It is optional: the shell
 *  is fully usable in demo mode when no host is running. */
export interface HostMonitor {
  phase?: string;
  variantId?: string | null;
  outputTps?: number;
  promptTps?: number;
  totals?: { avgTps?: number; tokensIn?: number; tokensOut?: number; requests?: number; ttftMs?: number };
  context?: { usedTokens?: number; maxTokens?: number };
  hardware?: { ramUsedGb?: number; ramTotalGb?: number; cpuTempC?: number; gpuTempC?: number };
  expertCache?: { hitRate?: number; used?: number; total?: number; memoryGb?: number; source?: string };
  requests?: Array<{
    id?: string;
    state?: string;
    tps?: number;
    tokensOut?: number;
    tokensIn?: number;
    prompt?: string;
    hitRate?: number;
    startedAt?: string;
  }>;
  history?: Array<{ t?: number; outputTps?: number; promptTps?: number; ramUsedGb?: number }>;
}

export const hostApi = {
  monitor: () => getJson<HostMonitor>('/api/monitor?drives=0', 2200),
};
