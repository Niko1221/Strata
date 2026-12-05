import { get, send } from './client';

export interface OpenCodeStatus {
  configPath: string;
  linked: boolean;
  models: string[];
}

export interface OpenCodeLinkResult {
  configPath: string;
  models: string[];
  backup: string | null;
  baseURL?: string;
}

/** Whether the `strata` provider is present in the OpenCode config. `null` when the host is offline. */
export async function opencodeStatus(): Promise<OpenCodeStatus | null> {
  try {
    return await get<OpenCodeStatus>('/api/opencode/status', 8000);
  } catch {
    return null;
  }
}

/** Merge the `strata` provider (installed models + this host's /v1) into the OpenCode config. */
export async function linkOpenCode(): Promise<OpenCodeLinkResult> {
  return send<OpenCodeLinkResult>('POST', '/api/opencode/link', {}, 15_000);
}

/** Remove only the `strata` provider from the OpenCode config. */
export async function unlinkOpenCode(): Promise<{ configPath: string; removed: boolean; backup: string | null }> {
  return send('POST', '/api/opencode/unlink', {}, 15_000);
}
