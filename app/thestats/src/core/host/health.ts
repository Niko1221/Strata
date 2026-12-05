import { get } from './client';

export interface HostHealth {
  ok?: boolean;
  app?: string;
  version?: string;
}

export async function hostHealth(): Promise<HostHealth | null> {
  try {
    const value = await get<HostHealth>('/api/health', 1800);
    return value?.ok === false ? null : value;
  } catch {
    return null;
  }
}
