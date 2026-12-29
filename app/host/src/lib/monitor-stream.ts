type Snapshot = Record<string, unknown> & { history: unknown[] };
type Frame = { seq: number; value: Snapshot; keep?: number };

/** Rebuild the existing MonitorState event, keeping transport details out of the store. */
export function monitorStream(emit: (value: Snapshot) => void, recover: (signal: AbortSignal) => Promise<Frame>) {
  let seq = -1;
  let history: unknown[] = [];
  let pending: AbortController | undefined;

  function receive({ seq: next, keep, value }: Frame) {
    if (!Number.isSafeInteger(next) || next <= seq || !Array.isArray(value?.history)) return;
    if (keep !== undefined) {
      if (next !== seq + 1 || seq < 0 || !Number.isSafeInteger(keep) || keep < 0 || keep > history.length || value.history.length > 1) {
        // A missed frame only invalidates telemetry. Keep chat/task events flowing
        // while a single request fetches an authoritative base for this stream.
        if (!pending) {
          const request = new AbortController();
          pending = request;
          const timeout = setTimeout(() => request.abort(), 5000);
          recover(request.signal).then(snapshot => {
            if (!request.signal.aborted && snapshot.keep === undefined) receive(snapshot);
          }).catch(() => { /* Retry on the next gap. */ }).finally(() => {
            clearTimeout(timeout);
            if (pending === request) pending = undefined;
          });
        }
        return;
      }
      const retained = keep === history.length ? history : history.slice(history.length - keep);
      value = { ...value, history: value.history.length ? retained.concat(value.history) : retained };
    }
    seq = next;
    history = value.history;
    emit(value);
  }

  function reset() {
    pending?.abort();
    pending = undefined;
    history = [];
    seq = -1;
  }
  return { receive, reset };
}
