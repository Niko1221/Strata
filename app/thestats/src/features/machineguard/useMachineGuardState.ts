import { useEffect, useState } from 'react';
import { machineGuardState, type MachineGuardState } from '../../core/host';

/**
 * Shared host machine-guard state: fetches on mount and polls while mounted.
 * `setGuard` lets the mode control push its POST response straight in, so
 * Settings and the Models performance box never each re-implement polling.
 * Offline stays `null` (readings simply not shown) — never an error state.
 */
export function useMachineGuardState(pollMs = 10_000) {
  const [guard, setGuard] = useState<MachineGuardState | null>(null);

  useEffect(() => {
    let cancelled = false;
    const refresh = async () => {
      const next = await machineGuardState();
      if (!cancelled && next) setGuard(next);
    };
    void refresh();
    const timer = window.setInterval(() => { void refresh(); }, pollMs);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [pollMs]);

  return { guard, setGuard };
}
