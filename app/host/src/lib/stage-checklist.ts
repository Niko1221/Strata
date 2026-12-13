import { tr } from './i18n';
import type { ToolCall } from './types';

export interface StageItem {
  id: string;
  title: string;
  state: 'done' | 'active' | 'pending';
  durationMs?: number;
}

export interface StageSummary {
  items: StageItem[];
  activeIndex: number;
  doneCount: number;
  activeTitle: string | null;
}

function normalizeTodoState(raw: unknown): 'done' | 'active' | 'pending' {
  const s = String(raw ?? '').toLowerCase();
  if (s === 'completed' || s === 'done') return 'done';
  if (s === 'in_progress' || s === 'active' || s === 'running') return 'active';
  return 'pending';
}

const MCP_MEM_PREFIX = ['mcp', 'strata-memory', ''].join('__');
const MCP_VB_PREFIX = ['mcp', 'strata-visual-browser', ''].join('__');
const MCP_BR_PREFIX = ['mcp', 'browser', ''].join('__');

function autoStageBucket(name: string): { key: string; title: string } | null {
  if (name === 'todo_write') return null;
  if (name === 'read' || name === 'glob' || name === 'grep' || name === 'working_directory' || name.startsWith(MCP_MEM_PREFIX)) {
    return { key: 'explore', title: 'Inspect workspace & context' };
  }
  if (name === 'write' || name === 'edit') {
    return { key: 'build', title: 'Write & update files' };
  }
  if (name.startsWith(MCP_VB_PREFIX) || name.startsWith(MCP_BR_PREFIX) || name === 'present' || name === 'read_image') {
    return { key: 'verify-ui', title: 'Verify in browser & preview' };
  }
  if (name === 'pwsh' || name === 'bash' || name.startsWith('job_')) {
    return { key: 'run', title: 'Run commands & checks' };
  }
  if (name === 'web_fetch' || name === 'web_search') {
    return { key: 'web', title: 'Look up references' };
  }
  return { key: 'work', title: 'Run project tools' };
}

/**
 * Derives structured high-level stages from `todo_write` tool calls (when present),
 * or automatically groups multi-step tool sequences (>= 3 calls) into clean stages.
 */
export function deriveStages(tools: readonly ToolCall[] | undefined, streaming: boolean): StageSummary | null {
  const list = tools ?? [];
  const todoCalls = list.filter(t => t.name === 'todo_write' && Array.isArray(t.args?.todos) && (t.args.todos as unknown[]).length > 0);

  if (todoCalls.length > 0) {
    const latest = todoCalls.at(-1)!;
    const rawTodos = latest.args!.todos as Record<string, unknown>[];
    const items: StageItem[] = rawTodos
      .map((item, idx) => {
        const title = String(item?.content ?? item?.title ?? '').trim();
        if (!title) return null;
        let state = normalizeTodoState(item?.status ?? item?.state);
        if (!streaming && state === 'active') state = 'done';
        return { id: String(item?.id ?? `todo-${idx}`), title, state };
      })
      .filter((x): x is StageItem => x !== null)
      .slice(0, 8);

    if (!items.length) return null;
    if (streaming && !items.some(i => i.state === 'active')) {
      const firstPending = items.findIndex(i => i.state === 'pending');
      if (firstPending >= 0) items[firstPending] = { ...items[firstPending], state: 'active' };
    }
    const activeIndex = items.findIndex(i => i.state === 'active');
    const doneCount = items.filter(i => i.state === 'done').length;
    return {
      items,
      activeIndex,
      doneCount,
      activeTitle: activeIndex >= 0 ? items[activeIndex].title : null,
    };
  }

  const realTools = list.filter(t => t.name !== 'todo_write' && !t.superseded);
  if (realTools.length < 3) return null;

  const groups: { key: string; title: string; durationMs: number; hasRunning: boolean }[] = [];
  for (const t of realTools) {
    const bucket = autoStageBucket(t.name);
    if (!bucket) continue;
    const prev = groups.at(-1);
    const dur = typeof t.durationMs === 'number' && t.durationMs > 0 ? t.durationMs : 0;
    const running = t.state === 'running' || t.state === 'proposed';
    if (prev && prev.key === bucket.key) {
      prev.durationMs += dur;
      if (running) prev.hasRunning = true;
    } else if (groups.length < 6) {
      groups.push({ key: bucket.key, title: bucket.title, durationMs: dur, hasRunning: running });
    } else {
      groups.at(-1)!.durationMs += dur;
      if (running) groups.at(-1)!.hasRunning = true;
    }
  }

  if (groups.length < 2) return null;

  const items: StageItem[] = groups.map((g, idx) => {
    const isLast = idx === groups.length - 1;
    const active = streaming && (g.hasRunning || (isLast && !groups.some(x => x.hasRunning)));
    return {
      id: `auto-${idx}-${g.key}`,
      title: tr(g.title),
      state: active ? 'active' : 'done',
      ...(g.durationMs >= 500 ? { durationMs: g.durationMs } : {}),
    };
  });
  const activeIndex = items.findIndex(i => i.state === 'active');
  const doneCount = items.filter(i => i.state === 'done').length;
  return {
    items,
    activeIndex,
    doneCount,
    activeTitle: activeIndex >= 0 ? items[activeIndex].title : null,
  };
}

export function formatStageDuration(ms: number): string {
  const sec = Math.max(0, Math.round(ms / 1000));
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${String(sec % 60).padStart(2, '0')}s`;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return `${h}h ${String(m).padStart(2, '0')}m`;
}
