import { get, send } from './client';

export interface MachineGuardState {
  mode: string;
  swapUsedMb: number | null;
  powerW: number | null;
  presetCapGb: number;
  reducedGb: number;
  effectiveCapGb: number;
  guardOn: boolean;
  /** Opt-in powermetrics stream is running (Apple Silicon power source). */
  powerGuard?: boolean;
  /** Stream is waiting on the one administrator prompt. */
  powerStarting?: boolean;
  /** Why the stream could not start, when it failed. */
  powerError?: string | null;
  thermalGuardOn: boolean;
  thermalLimitC: number | null;
  lastAction: string;
  reason?: string;
  at: string | null;
}

/** The host machine guard's last tick. `null` when the host is offline. */
export async function machineGuardState(): Promise<MachineGuardState | null> {
  try {
    const value = await get<MachineGuardState>('/api/machine-guard/state', 6000);
    return value && typeof value === 'object' && typeof value.mode === 'string' ? value : null;
  } catch {
    return null;
  }
}

/** Send the mode/cap/thermal choice to the host guard. Throws on failure. */
export async function setMachineGuardSettings(settings: { mode?: string; capGb?: number; thermalLimitC?: number; powerGuard?: boolean }): Promise<MachineGuardState> {
  return send<MachineGuardState>('POST', '/api/machine-guard/settings', settings, 10_000);
}
