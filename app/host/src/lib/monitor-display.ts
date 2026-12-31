import type { NativeInstance, NativeState } from './native';
import type { MonitorState, ServeRequest } from './types';

export const staleMs = 10_000;
export function isStale(at: number | undefined, now: number) {
  return !!at && Number.isFinite(at) && now - at >= staleMs;
}

/** Never carry a reading across unload/reload, even if an instance ID is recycled. */
export function retainReadings(native: NativeState, previous: NativeInstance[]) {
  const interrupted = new Set<string>();
  const instances = native.instances.map((item) => {
    if (item.status !== 'ready' || item.phase !== 'unavailable') return item;
    interrupted.add(item.id);
    if (item.metrics) return item;
    const prior = previous.find(
      (p) =>
        p.id === item.id &&
        p.model === item.model &&
        p.loadedAt === item.loadedAt &&
        p.status === 'ready' &&
        p.metrics &&
        p.gpus.join() === item.gpus.join(),
    );
    return prior ? { ...item, metrics: prior.metrics, phase: prior.phase } : item;
  });
  return { native: interrupted.size ? { ...native, instances } : native, interrupted };
}

export function requestStatus(request: ServeRequest) {
  const finish = request.finishReason?.toLowerCase() ?? '';
  if (request.state === 'error' || ['failed', 'error'].includes(finish)) return 'Error';
  if (request.cancelRequested || ['cancel', 'cancelled', 'canceled', 'disconnect', 'disconnected', 'aborted'].includes(finish)) return 'Stopped';
  if (request.state === 'queued') return 'Queued';
  if (request.state === 'generating') return 'Generating';
  return ['length', 'max_tokens'].includes(finish) ? 'Max tokens' : 'Done';
}

export function completed(request: ServeRequest) {
  return request.state === 'done' && ['Done', 'Max tokens'].includes(requestStatus(request));
}

/** The output limit isn't an estimate of answer length. Only reading has progress. */
export function displayReading(data: MonitorState) {
  const requests = data.requests ?? [];
  const last = requests.find(completed);
  const recent = requests.find((r) => r.state === 'done' || r.state === 'error');
  const writing = data.phase === 'generating' || data.phase === 'thinking';
  const reading = data.phase === 'reading';
  const waiting = data.phase === 'idle' && data.queue.waiting > 0;
  const idle = data.phase === 'idle' && !waiting && !(data.queue.running > 0);
  const active = writing || reading;
  const available = data.telemetry?.throughput !== 'unavailable';
  const rate = active ? (available ? (reading ? data.promptTps : data.outputTps) : null) : idle ? last?.tps : null;
  const secondary = writing ? (available ? data.promptTps : null) : idle ? last?.promptTps : null;
  const status = waiting
    ? 'Queued'
    : idle && recent
      ? requestStatus(recent)
      : data.phase === 'idle' && !idle
        ? 'Active'
        : { generating: 'Generating', thinking: 'Thinking', reading: 'Reading', loading: 'Loading', error: 'Error', idle: 'Idle' }[data.phase];
  return { active, idle, waiting, reading, writing, status, last, recent, rate, secondary };
}
