/**
 * MCP 2.0 Live Progress Telemetry & Tasks Extension (`io.modelcontextprotocol/tasks`) Manager (#12470 / G-39).
 *
 * - Attaches unique `_meta.progressToken` to outgoing MCP tool calls and correlates incoming
 *   `notifications/progress` and `notifications/message` notifications to the active tool card.
 * - Detects long-running MCP Tasks (`result.task.taskId`), polls `tasks/get` respecting server
 *   `pollInterval`, streams task state transitions (`working` -> `input_required` -> `completed` /
 *   `failed` / `cancelled`), fetches final tool output via `tasks/result`, and supports user-initiated
 *   cancellation via `tasks/cancel`.
 */
import { randomUUID } from 'node:crypto';
import { MCP_EXT_TASKS } from './mcp-protocol.mjs';

const MAX_PROGRESS_LINES = 40;
const TERMINAL_STATUSES = new Set(['completed', 'failed', 'cancelled']);
const VALID_STATUSES = new Set(['working', 'input_required', 'completed', 'failed', 'cancelled']);

function cleanText(value, max = 300) {
  return String(value ?? '').replace(/\0/g, '').trim().slice(0, max);
}

function normalizeStatus(status) {
  const s = String(status ?? 'working').toLowerCase();
  return VALID_STATUSES.has(s) ? s : 'working';
}

function computePct(current, total) {
  if (!Number.isFinite(current) || !Number.isFinite(total) || total <= 0) return null;
  return Math.max(0, Math.min(100, Math.round((current / total) * 100)));
}

/** True when a `tools/call` response delegates execution to an MCP 2.0 Task. */
export function isMcpTaskResult(result) {
  if (!result || typeof result !== 'object') return false;
  if (result.task && typeof result.task === 'object' && typeof result.task.taskId === 'string' && result.task.taskId.trim()) {
    return true;
  }
  const metaTask = result._meta?.[MCP_EXT_TASKS];
  return Boolean(metaTask && typeof metaTask.taskId === 'string' && metaTask.taskId.trim());
}

/** Extract normalized task descriptor from a `tools/call` task response. */
export function extractMcpTask(result) {
  const raw = result?.task ?? result?._meta?.[MCP_EXT_TASKS];
  if (!raw || typeof raw.taskId !== 'string' || !raw.taskId.trim()) return null;
  return {
    taskId: raw.taskId.trim(),
    status: normalizeStatus(raw.status),
    statusMessage: raw.statusMessage ? cleanText(raw.statusMessage) : null,
    pollIntervalMs: Number.isFinite(Number(raw.pollInterval)) && Number(raw.pollInterval) > 0
      ? Number(raw.pollInterval)
      : null,
    ttlMs: Number.isFinite(Number(raw.ttl)) && Number(raw.ttl) > 0 ? Number(raw.ttl) : null,
    cancellable: raw.cancellable !== false,
  };
}

export class McpTaskManager {
  /**
   * @param {{ onProgress?: (ev: object) => void, onTaskUpdate?: (ev: object) => void, onHeartbeat?: (ev: object) => void, defaultPollMs?: number, minPollMs?: number, maxPollMs?: number }} [opts]
   */
  constructor(opts = {}) {
    this.onProgress = opts.onProgress ?? (() => {});
    this.onTaskUpdate = opts.onTaskUpdate ?? (() => {});
    this.onHeartbeat = opts.onHeartbeat ?? (() => {});
    this.defaultPollMs = opts.defaultPollMs ?? 1000;
    this.minPollMs = opts.minPollMs ?? 50;
    this.maxPollMs = opts.maxPollMs ?? 15_000;

    /** @type {Map<string, { callId: string, lines: string[], current: number|null, total: number|null, pct: number|null, message: string|null }>} */
    this.tokens = new Map();
    /** @type {Map<string, string>} callId -> progressToken */
    this.callToToken = new Map();
    /** @type {Map<string, { taskId: string, callId: string, rpc: any, status: string, statusMessage: string|null, cancellable: boolean, abort: AbortController }>} */
    this.tasks = new Map();
  }

  /** Inject `_meta.progressToken` into outgoing `tools/call` params and register correlation. */
  attachProgressToken(callId, params = {}) {
    const id = String(callId || randomUUID());
    const token = `strata-prog-${randomUUID().slice(0, 12)}`;
    this.tokens.set(token, { callId: id, lines: [], current: null, total: null, pct: null, message: null });
    this.callToToken.set(id, token);
    const meta = params._meta && typeof params._meta === 'object' ? { ...params._meta, progressToken: token } : { progressToken: token };
    return { token, params: { ...params, _meta: meta } };
  }

  /** Release progress tracking when a call completes. */
  releaseCall(callId) {
    const id = String(callId || '');
    const token = this.callToToken.get(id);
    if (token) {
      this.tokens.delete(token);
      this.callToToken.delete(id);
    }
  }

  /** Handle incoming MCP server JSON-RPC notifications (`notifications/progress`, `notifications/message`, `notifications/tasks/status`). */
  handleNotification(notification) {
    const method = notification?.method;
    const params = notification?.params ?? {};

    if (method === 'notifications/progress') {
      const tokenKey = params.progressToken !== undefined && params.progressToken !== null ? String(params.progressToken) : '';
      const entry = this.tokens.get(tokenKey);
      if (!entry) return false;
      const current = Number.isFinite(Number(params.progress)) ? Number(params.progress) : entry.current;
      const total = Number.isFinite(Number(params.total)) && Number(params.total) > 0 ? Number(params.total) : entry.total;
      const pct = computePct(current, total);
      const message = typeof params.message === 'string' && params.message.trim() ? cleanText(params.message) : entry.message;
      if (typeof params.message === 'string' && params.message.trim()) {
        entry.lines.push(cleanText(params.message, 240));
        if (entry.lines.length > MAX_PROGRESS_LINES) entry.lines.splice(0, entry.lines.length - MAX_PROGRESS_LINES);
      }
      entry.current = current;
      entry.total = total;
      entry.pct = pct;
      entry.message = message;
      const payload = {
        callId: entry.callId,
        progressToken: tokenKey,
        current,
        total,
        pct,
        message,
        lines: [...entry.lines],
      };
      this.onHeartbeat({ kind: 'progress', callId: entry.callId, at: Date.now() });
      this.onProgress(payload);
      return true;
    }

    if (method === 'notifications/message') {
      const line = cleanText(
        [params.logger ? `[${params.logger}]` : '', typeof params.data === 'string' ? params.data : JSON.stringify(params.data ?? '')]
          .filter(Boolean)
          .join(' '),
        240,
      );
      if (!line) return false;
      // Route to explicitly tagged callId/progressToken if provided, else the most recently opened active call.
      const explicitToken = params._meta?.progressToken ? String(params._meta.progressToken) : null;
      const entry = (explicitToken && this.tokens.get(explicitToken)) || [...this.tokens.values()].at(-1) || null;
      if (!entry) return false;
      entry.lines.push(line);
      if (entry.lines.length > MAX_PROGRESS_LINES) entry.lines.splice(0, entry.lines.length - MAX_PROGRESS_LINES);
      entry.message = line;
      this.onHeartbeat({ kind: 'message', callId: entry.callId, at: Date.now() });
      this.onProgress({
        callId: entry.callId,
        current: entry.current,
        total: entry.total,
        pct: entry.pct,
        message: entry.message,
        lines: [...entry.lines],
      });
      return true;
    }

    if (method === 'notifications/tasks/status') {
      const taskId = typeof params.taskId === 'string' ? params.taskId.trim() : '';
      const rec = this.tasks.get(taskId);
      if (!rec) return false;
      rec.status = normalizeStatus(params.status);
      rec.statusMessage = params.statusMessage ? cleanText(params.statusMessage) : rec.statusMessage;
      this.onHeartbeat({ kind: 'task-status', callId: rec.callId, taskId, at: Date.now() });
      this.onTaskUpdate({
        callId: rec.callId,
        taskId,
        status: rec.status,
        statusMessage: rec.statusMessage,
        cancellable: rec.cancellable && !TERMINAL_STATUSES.has(rec.status),
      });
      return true;
    }

    return false;
  }

  /**
   * Track an MCP 2.0 Task until completion, failure, cancellation, or input_required.
   *
   * @param {{ callId: string, task: ReturnType<typeof extractMcpTask>, rpc: { request: (method: string, params?: object) => Promise<any> }, signal?: AbortSignal, maxDurationMs?: number }} opts
   */
  async trackTask({ callId, task, rpc, signal, maxDurationMs = 3_600_000 }) {
    if (!task?.taskId) throw new Error('Invalid MCP task descriptor.');
    const abort = new AbortController();
    const rec = {
      taskId: task.taskId,
      callId: String(callId),
      rpc,
      status: task.status,
      statusMessage: task.statusMessage,
      cancellable: task.cancellable !== false,
      abort,
    };
    this.tasks.set(task.taskId, rec);

    const onOuterAbort = () => { void this.cancelTask(task.taskId); };
    signal?.addEventListener?.('abort', onOuterAbort, { once: true });

    const emitStatus = () => {
      this.onHeartbeat({ kind: 'task', callId: rec.callId, taskId: rec.taskId, at: Date.now() });
      this.onTaskUpdate({
        callId: rec.callId,
        taskId: rec.taskId,
        status: rec.status,
        statusMessage: rec.statusMessage,
        cancellable: rec.cancellable && !TERMINAL_STATUSES.has(rec.status),
      });
    };

    emitStatus();

    const deadline = Date.now() + Math.max(1000, maxDurationMs);
    let pollMs = Math.max(this.minPollMs, Math.min(this.maxPollMs, task.pollIntervalMs ?? this.defaultPollMs));

    try {
      while (!TERMINAL_STATUSES.has(rec.status)) {
        if (abort.signal.aborted) {
          rec.status = 'cancelled';
          emitStatus();
          return { isError: true, cancelled: true, taskId: rec.taskId, content: [{ type: 'text', text: rec.statusMessage || 'Task cancelled.' }] };
        }
        if (Date.now() >= deadline) {
          rec.status = 'failed';
          rec.statusMessage = 'Task timed out waiting for completion.';
          emitStatus();
          return { isError: true, taskId: rec.taskId, content: [{ type: 'text', text: rec.statusMessage }] };
        }

        await new Promise(resolve => {
          const t = setTimeout(resolve, pollMs);
          t.unref?.();
          abort.signal.addEventListener('abort', () => { clearTimeout(t); resolve(); }, { once: true });
        });
        if (abort.signal.aborted) continue;

        const state = await rpc.request('tasks/get', { taskId: rec.taskId });
        rec.status = normalizeStatus(state?.status ?? rec.status);
        if (typeof state?.statusMessage === 'string') rec.statusMessage = cleanText(state.statusMessage);
        if (Number.isFinite(Number(state?.pollInterval)) && Number(state.pollInterval) > 0) {
          pollMs = Math.max(this.minPollMs, Math.min(this.maxPollMs, Number(state.pollInterval)));
        }
        emitStatus();

        if (rec.status === 'input_required') {
          return {
            inputRequired: true,
            taskId: rec.taskId,
            status: 'input_required',
            statusMessage: rec.statusMessage,
            content: [{ type: 'text', text: rec.statusMessage || 'The tool requires additional input before continuing.' }],
          };
        }
      }

      if (rec.status === 'cancelled') {
        return { isError: true, cancelled: true, taskId: rec.taskId, content: [{ type: 'text', text: rec.statusMessage || 'Task cancelled.' }] };
      }
      if (rec.status === 'failed') {
        return { isError: true, taskId: rec.taskId, content: [{ type: 'text', text: rec.statusMessage || 'The background tool task failed.' }] };
      }

      // Completed: fetch final payload via `tasks/result`.
      const finalResult = await rpc.request('tasks/result', { taskId: rec.taskId });
      return finalResult ?? { content: [{ type: 'text', text: rec.statusMessage || 'Completed.' }] };
    } finally {
      signal?.removeEventListener?.('abort', onOuterAbort);
      this.tasks.delete(task.taskId);
    }
  }

  /** Cancel an active MCP 2.0 task via `tasks/cancel`. */
  async cancelTask(taskId) {
    const id = String(taskId ?? '').trim();
    const rec = this.tasks.get(id);
    if (!rec) return { ok: false, reason: 'not-found' };
    rec.status = 'cancelled';
    rec.statusMessage = 'Cancelled by user.';
    rec.abort.abort();
    this.onTaskUpdate({
      callId: rec.callId,
      taskId: id,
      status: 'cancelled',
      statusMessage: rec.statusMessage,
      cancellable: false,
    });
    try {
      await rec.rpc.request('tasks/cancel', { taskId: id });
    } catch { /* best-effort cancel RPC */ }
    return { ok: true, taskId: id, callId: rec.callId };
  }

  activeTasks() {
    return [...this.tasks.values()].map(({ taskId, callId, status, statusMessage, cancellable }) => ({
      taskId, callId, status, statusMessage, cancellable,
    }));
  }
}
