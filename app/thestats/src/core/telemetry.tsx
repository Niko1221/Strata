import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { hostApi, thermalApi, type HostMonitor } from './api';
import { nativeState, qwen4Status, type HostNativeState, type Qwen4Status } from './host';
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

function prettifyVariant(id: string): string {
  return id.replace(/^strata-/, '').replace(/[-_]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Which model the live numbers belong to. The monitor alone does not say
 * (its variantId only exists around a turn), so identity comes from the
 * host's native instances: a ready/loading instance names the loaded model,
 * and a known-empty instance list means honestly "No model loaded". Without
 * this the demo seed identity (Qwen4…) would stick forever via the spread
 * below — that was the "default max speed of qwen 4" bug.
 */
function liveIdentity(monitor: HostMonitor, native: HostNativeState | null, previous: Telemetry, qwen4: Qwen4Status | null): Pick<Telemetry, 'model' | 'quant' | 'contextMax'> {
  const instance = native?.instances?.find((i) => i.status === 'ready' || i.status === 'loading') ?? native?.instances?.[0];
  if (instance) {
    const installed = native?.installed?.models?.find((m) => m.model === instance.model);
    return {
      model: instance.label || installed?.model_name || instance.model || instance.apiModelId || 'Loaded model',
      quant: installed?.backend ? installed.backend.toUpperCase() : '',
      contextMax: instance.context?.maxTokens ?? installed?.context ?? monitor.context?.maxTokens ?? previous.contextMax,
    };
  }
  // The custom Qwen4 engine runs outside Control; while its process is
  // alive it is the model the numbers belong to (when no native one is).
  if (qwen4?.running) {
    return { model: 'Qwen4-35B-A3B', quant: 'UD-Q2_K_XL', contextMax: qwen4.running.contextMax ?? previous.contextMax };
  }
  if (monitor.variantId) {
    return { model: prettifyVariant(monitor.variantId), quant: '', contextMax: monitor.context?.maxTokens ?? previous.contextMax };
  }
  if (native) return { model: 'No model loaded', quant: '', contextMax: monitor.context?.maxTokens ?? previous.contextMax };
  return { model: previous.model, quant: previous.quant, contextMax: monitor.context?.maxTokens ?? previous.contextMax };
}

function mapHost(monitor: HostMonitor, previous: Telemetry, native: HostNativeState | null, qwen4: Qwen4Status | null): Telemetry {
  const contextUsed = monitor.context?.usedTokens ?? previous.contextUsed;
  const identity = liveIdentity(monitor, native, previous, qwen4);
  const contextMax = identity.contextMax;
  // While a turn runs, outputTps is live. Between turns the host reports the
  // last answer's average (totals.avgTps), which is the honest "decode" number.
  // Never fall back to the demo seed speed once live: a fresh live session
  // with no turns yet honestly reads 0 until the loaded model answers.
  const decode = monitor.outputTps || monitor.totals?.avgTps || (previous.source === 'live' ? previous.decodeTps : 0);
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
  const firstLive = previous.source !== 'live';
  return {
    ...previous,
    source: 'live',
    model: identity.model,
    quant: identity.quant,
    // Window stats the monitor shape does not carry must not keep their
    // demo seed values once live; they earn real values from live turns.
    ...(firstLive ? { windowMs: 0, tokensPerWindow: 0, acceptance: 0, expertWindowMb: 0, tokensOut: monitor.totals?.tokensOut ?? 0 } : {}),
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
  const nativeRef = useRef<HostNativeState | null>(null);
  const qwen4Ref = useRef<Qwen4Status | null>(null);
  const tickRef = useRef(0);

  const refresh = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      tickRef.current += 1;
      // Native state names the loaded model, but asking Control every 2 s is
      // churn; refresh it on the first tick and then every fifth (~10 s).
      const wantNative = tickRef.current === 1 || tickRef.current % 5 === 0;
      const [thermalState, monitor, native, qwen4] = await Promise.all([
        thermalApi.state(),
        hostApi.monitor(),
        wantNative ? nativeState() : Promise.resolve(nativeRef.current),
        wantNative ? qwen4Status() : Promise.resolve(qwen4Ref.current),
      ]);
      if (native) nativeRef.current = native;
      if (qwen4) qwen4Ref.current = qwen4;
      if (thermalState) setThermal(thermalState);
      if (monitor) {
        setLive(true);
        setTelemetry((previous) => mapHost(monitor, previous, nativeRef.current, qwen4Ref.current));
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
