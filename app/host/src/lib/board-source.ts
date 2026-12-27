import { api } from './client';
import type { BoardPending, PendingCall } from './board';
import type { Task } from './tasks';

interface Snapshot {
  tasks: Task[];
  pending: BoardPending[] | null;
  /** The task list has settled. The approval feed has its own loading/error state. */
  ready: boolean;
  error: string;
  approvalError: string;
}
interface WaitingChat {
  chatId: string;
  folder: string | null;
  pending: PendingCall[];
}

let snapshot: Snapshot = { tasks: [], pending: null, ready: false, error: '', approvalError: '' };
const listeners = new Set<() => void>();
const active = () => listeners.size > 0 && document.visibilityState !== 'hidden';
const message = (e: unknown) => e instanceof Error ? e.message : String(e);

function publish(change: Partial<Snapshot>) {
  snapshot = { ...snapshot, ...change };
  listeners.forEach(listener => listener());
}

/** Each feed has one outstanding read. A recheck or mutation during that read
 * invalidates its result and schedules one more read before resolving callers. */
function feed<T>(read: (signal: AbortSignal) => Promise<T>, apply: (data: T, tick: boolean) => void, fail: (error: string) => void) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let inFlight: Promise<void> | undefined;
  let repeat = false;
  let lastTick = 0;

  async function poll() {
    try {
      do {
        repeat = false;
        try {
          const data = await read(AbortSignal.timeout?.(12_000));
          if (repeat || !active()) continue;
          // Even without new data, advance relative times and the seven-day window.
          const tick = Date.now() - lastTick >= 30_000;
          if (tick) lastTick = Date.now();
          apply(data, tick);
        } catch (e) {
          if (!repeat && active()) fail(message(e));
        }
      } while (repeat && active());
    } finally {
      inFlight = undefined;
      if (active()) timer = setTimeout(refresh, 4000);
    }
  }

  function refresh() {
    clearTimeout(timer);
    if (!active()) return;
    if (inFlight) repeat = true;
    return inFlight ??= poll();
  }

  return { refresh, stop: () => { clearTimeout(timer); } };
}

const taskFeed = feed(async signal => {
  const { tasks } = await api.get<{ tasks: Task[] }>('/api/tasks', signal);
  if (!Array.isArray(tasks)) throw new Error('Couldn’t load tasks.');
  return tasks;
}, (tasks, tick) => {
  if (tick || !snapshot.ready || snapshot.error || JSON.stringify(tasks) !== JSON.stringify(snapshot.tasks)) {
    publish({ tasks, error: '', ready: true });
  }
}, error => {
  if (snapshot.error !== error || !snapshot.ready) publish({ error, ready: true });
});

const approvalFeed = feed(async signal => {
  const { chats } = await api.get<{ chats: WaitingChat[] }>('/api/agent/pending', signal);
  const seen = new Set<string>();
  return chats.map(({ chatId, folder, pending }) => {
    const callIds = pending.map(p => p.callId);
    if (!chatId || seen.has(chatId) || callIds.some(id => !id) || new Set(callIds).size !== callIds.length) {
      throw new Error('Couldn’t verify approvals.');
    }
    seen.add(chatId);
    return { chatId, folder, callIds, calls: pending };
  });
}, pending => {
  if (JSON.stringify(pending) !== JSON.stringify(snapshot.pending)) publish({ pending, approvalError: '' });
}, approvalError => {
  // Keep remembered questions visible but never answerable.
  if (snapshot.approvalError !== approvalError || snapshot.pending !== null) publish({ pending: null, approvalError });
});

export const refreshApprovals = approvalFeed.refresh;
export const refreshTasks = taskFeed.refresh;

/** First visit and visibility changes resume both feeds. Writes refresh only their own feed. */
export function refreshBoard() {
  const tasks = taskFeed.refresh();
  void refreshApprovals();
  return tasks;
}

function stopPolling() {
  taskFeed.stop();
  approvalFeed.stop();
  if (snapshot.pending !== null) publish({ pending: null });
}

function visibilityChanged() {
  if (active()) void refreshBoard();
  else stopPolling();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  if (listeners.size === 1) {
    window.addEventListener('strata:tasks', taskFeed.refresh);
    document.addEventListener('visibilitychange', visibilityChanged);
    void refreshBoard();
  }
  return () => {
    listeners.delete(listener);
    if (!listeners.size) {
      stopPolling();
      window.removeEventListener('strata:tasks', taskFeed.refresh);
      document.removeEventListener('visibilitychange', visibilityChanged);
    }
  };
}

export const boardSource = { subscribe, getSnapshot: () => snapshot };
