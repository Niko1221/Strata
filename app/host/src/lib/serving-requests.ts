import type { ServeRequest } from './types';

export type RequestFilter = 'all' | 'active' | 'done' | 'error';
export type RequestSort = 'at' | 'durationMs';

export function inProgress(r: ServeRequest) {
  return r.state === 'generating' || r.state === 'queued';
}

/** The host initializes duration to zero. Only a terminal zero is a measurement. */
export function recordedDuration(r: ServeRequest) {
  return !inProgress(r) && Number.isFinite(r.durationMs) && r.durationMs >= 0 ? r.durationMs : null;
}

export function requestStatus(r: ServeRequest) {
  if (inProgress(r)) return r.cancelRequested ? 'Cancelling…' : r.state === 'queued' ? 'Queued' : 'Generating';
  // A normal completion can race an abort. Don't label it cancelled.
  if (r.state === 'done') return 'Done';
  return r.cancelRequested && (!r.error || /cancelled|canceled|aborted/i.test(r.error)) ? 'Cancelled' : 'Error';
}

export function requestView(rows: ServeRequest[], model: string, filter: RequestFilter, term: string, sort: RequestSort) {
  const counts = { generating: 0, queued: 0, done: 0, error: 0 };
  const matches = rows.filter(r => {
    if (model !== 'all' && r.instanceId !== model) return false;
    counts[r.state]++;
    if (filter === 'active' ? !inProgress(r) : filter !== 'all' && filter !== r.state) return false;
    return !term || [r.client, r.endpoint, r.model, r.id].some(value => value?.toLowerCase().includes(term));
  });
  matches.sort((a, b) => {
    if (sort === 'durationMs') {
      const byTime = (recordedDuration(b) ?? -1) - (recordedDuration(a) ?? -1);
      if (byTime) return byTime;
    }
    return b.at.localeCompare(a.at);
  });
  return { matches, counts };
}
