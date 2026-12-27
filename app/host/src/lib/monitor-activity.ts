import type { NativeInstance } from './native';
import type { MonitorState, ServeRequest } from './types';
import { completed } from './monitor-display';

type Phase = MonitorState['phase'];
export const phaseLabel: Record<Phase, string> = {
  reading: 'Reading your message',
  thinking: 'Thinking',
  generating: 'Generating a reply',
  loading: 'Loading model',
  idle: 'Waiting for a request',
  error: 'Model unavailable',
};

/** Native timestamps are epoch seconds. A missing source clock must stay unknown. */
export function engineTime(seconds: unknown): number | undefined {
  return typeof seconds === 'number' && seconds > 0 && seconds <= 8.64e12
    ? Math.trunc(seconds * 1000)
    : undefined;
}

const reading = (n: unknown) => typeof n === 'number' && Number.isFinite(n) && n >= 0 ? n : NaN;

/** Shared by the model rows and selected/aggregate headline. Activity from a previous
 * poll must not override a more recent lifecycle transition (loading, exit, etc.). */
export function nativeActivity(instance: NativeInstance) {
  const { status, metrics } = instance;
  const live = metrics?.live;
  const phaseName = instance.phase || live?.state;
  const transitioning = status === 'loading' || status === 'unloading';
  const phase: Phase = transitioning ? 'loading'
    : status === 'error' ? 'error'
    : phaseName === 'queued' ? 'idle'
    : phaseName === 'idle' && reading(live?.running) > 0 ? 'generating'
    : Object.hasOwn(phaseLabel, phaseName) ? phaseName : 'error';
  const inactive = transitioning || phase === 'error';
  const busy = phase === 'reading' || phase === 'thinking' || phase === 'generating';
  const unavailable = status === 'ready' && !metrics;
  const running = live?.running != null ? reading(live.running) : busy ? 1 : live ? 0 : NaN;
  return {
    phase,
    active: unavailable ? NaN : inactive ? 0 : running,
    queued: unavailable ? NaN : inactive ? 0 : reading(live?.queued),
    outputTps: inactive ? NaN : reading(live?.tok_s),
    promptTps: inactive ? NaN : reading(live?.prefill_tok_s_mean),
    sampledAt: engineTime(metrics?.time),
  };
}

export function aggregatePhase(rows: { phase: Phase }[]): Phase {
  const priority: Phase[] = ['generating', 'thinking', 'reading', 'loading', 'error'];
  return priority.find(phase => rows.some(row => row.phase === phase)) ?? 'idle';
}

/** Keep an independent comparison index even while the log shows a single model. */
export function latestCompleted(requests: ServeRequest[]) {
  const latest: Record<string, ServeRequest> = Object.create(null);
  for (const row of requests) {
    if (!row.instanceId || !completed(row)) continue;
    const previous = latest[row.instanceId];
    if (!previous || row.at > previous.at) latest[row.instanceId] = row;
  }
  return latest;
}
