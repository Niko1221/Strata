import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { hostApi, thermalApi, type HostMonitor } from './api';
import { initialTelemetry, nextTelemetry } from './demo';
import { useApp } from './store';
import type { Telemetry, ThermalState } from './types';

interface TelemetryValue {
  telemetry: Telemetry;
  thermal: ThermalState | null;
  live: boolean;
  readingDie: boolean;
  readDie: () => Promise<{ ok: boolean; celsius?: number; reason?: string; denied?: boolean }>;
  refresh: () => Promise<void>;
}

const TelemetryContext = createContext<TelemetryValue | null>(null);

function phaseOf(value: string | undefined): Telemetry['phase'] {
  return value === 'reading' || value === 'generating' || value === 'thinking' || value === 'error' ? value : 'idle';
}

function mapHost(monitor: HostMonitor, previous: Telemetry): Telemetry {
  const contextUsed = monitor.context?.usedTokens ?? previous.contextUsed;
  const contextMax = monitor.context?.maxTokens ?? previous.contextMax;
  // While a turn runs, outputTps is live. Between turns the host reports the
  // last answer's average (totals.avgTps), which is the honest "decode" number.
  const decode = monitor.outputTps || monitor.totals?.avgTps || previous.decodeTps;
  const history = monitor.history?.length
    ? monitor.history.slice(-90).map((point) => ({
        t: point.t ?? Date.now(),
        decode: point.outputTps || decode,
        prefill: point.promptTps ?? previous.prefillTps,
        memory: point.ramUsedGb ?? previous.memoryUsedGb,
        pressure: previous.history[previous.history.length - 1]?.pressure ?? 0,
      }))
    : [...previous.history.slice(-89), {
        t: Date.now(),
        decode,
        prefill: monitor.promptTps ?? previous.prefillTps,
        memory: monitor.hardware?.ramUsedGb ?? previous.memoryUsedGb,
        pressure: previous.history[previous.history.length - 1]?.pressure ?? 0,
      }];
  return {
    ...previous,
    source: 'live',
    phase: phaseOf(monitor.phase),
    decodeTps: decode,
    prefillTps: monitor.promptTps ?? previous.prefillTps,
    contextUsed,
    contextMax,
    memoryUsedGb: monitor.hardware?.ramUsedGb ?? previous.memoryUsedGb,
    memoryTotalGb: monitor.hardware?.ramTotalGb ?? previous.memoryTotalGb,
    expertHit: monitor.expertCache?.hitRate ?? previous.expertHit,
    requests: monitor.requests?.length
      ? monitor.requests.slice(0, 12).map((row, index) => ({
          id: row.id ?? `live-${index}`,
          at: row.startedAt ?? new Date().toISOString(),
          prompt: row.prompt ?? 'Live request',
          tokens: row.tokensOut ?? 0,
          tps: row.tps ?? 0,
          hit: row.hitRate ?? previous.expertHit,
          state: row.state === 'running' || row.state === 'queued' || row.state === 'error' ? row.state : 'done',
        }))
      : previous.requests,
    history,
  };
}

export function TelemetryProvider({ children }: { children: ReactNode }) {
  const { settings } = useApp();
  const [telemetry, setTelemetry] = useState<Telemetry>(initialTelemetry);
  const [thermal, setThermal] = useState<ThermalState | null>(null);
  const [live, setLive] = useState(false);
  const [readingDie, setReadingDie] = useState(false);
  const busy = useRef(false);

  const refresh = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      const [thermalState, monitor] = await Promise.all([thermalApi.state(), hostApi.monitor()]);
      if (thermalState) setThermal(thermalState);
      if (monitor) {
        setLive(true);
        setTelemetry((previous) => mapHost(monitor, previous));
      } else {
        setLive(false);
        setTelemetry((previous) => {
          if (settings.demoWhenOffline) return nextTelemetry(previous);
          const lastPressure = previous.history[previous.history.length - 1]?.pressure ?? 0;
          return {
            ...previous,
            source: 'offline',
            phase: 'idle',
            decodeTps: 0,
            prefillTps: 0,
            expertWindowMb: 0,
            tokensPerWindow: 0,
            acceptance: 0,
            history: [...previous.history.slice(-89), {
              t: Date.now(),
              decode: 0,
              prefill: 0,
              memory: previous.memoryUsedGb,
              pressure: lastPressure,
            }],
          };
        });
      }
    } finally {
      busy.current = false;
    }
  }, [settings.demoWhenOffline]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      if (document.visibilityState !== 'hidden') void refresh();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const readDie = useCallback(async () => {
    setReadingDie(true);
    try {
      const result = await thermalApi.readDie();
      const state = await thermalApi.state();
      if (state) setThermal(state);
      return result ?? { ok: false, reason: 'The thermal helper did not answer.' };
    } finally {
      setReadingDie(false);
    }
  }, []);

  const value = useMemo<TelemetryValue>(() => ({ telemetry, thermal, live, readingDie, readDie, refresh }), [telemetry, thermal, live, readingDie, readDie, refresh]);
  return <TelemetryContext.Provider value={value}>{children}</TelemetryContext.Provider>;
}

export function useTelemetry(): TelemetryValue {
  const value = useContext(TelemetryContext);
  if (!value) throw new Error('useTelemetry must be used inside TelemetryProvider');
  return value;
}
