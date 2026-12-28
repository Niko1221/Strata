import { tr } from './i18n';
import type { ToolCall } from './types';

export interface StageItem {
  id: string;
  title: string;
  state: 'done' | 'active' | 'pending' | 'failed' | 'declined' | 'unknown' | 'stopped';
  durationMs?: number;
}

export interface StageSummary {
  items: StageItem[];
  planned: boolean;
  stopped: boolean;
  declined: number;
  failed: number;
  activeIndex: number;
  doneCount: number;
  activeTitle: string | null;
}

function normalizeTodoState(raw: unknown, streaming: boolean, stopped: boolean): StageItem['state'] {
  const s = String(raw ?? '').toLowerCase();
  if (s === 'completed' || s === 'done') return 'done';
  if (s === 'in_progress' || s === 'active' || s === 'running') return stopped ? 'stopped' : streaming ? 'active' : 'unknown';
  if (s === 'failed' || s === 'error') return 'failed';
  if (s === 'declined' || s === 'denied') return 'declined';
  if (s === 'cancelled' || s === 'canceled' || s === 'stopped') return 'stopped';
  return s === 'pending' || s === 'todo' ? 'pending' : 'unknown';
}

const MCP_MEM_PREFIX = ['mcp', 'strata-memory', ''].join('__');
const MCP_VB_PREFIX = ['mcp', 'strata-visual-browser', ''].join('__');
const MCP_BR_PREFIX = ['mcp', 'browser', ''].join('__');

function autoStageBucket(name: string): { key: string; title: string } | null {
  if (name === 'todo_write') return null;
  if (name === 'read' || name === 'read_batch' || name === 'find_tools' || name === 'result_range' || name === 'glob' || name === 'grep' || name === 'working_directory' || name.startsWith(MCP_MEM_PREFIX)) {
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

/** A checklist describes intent. Only the latest successful todo write may
 * supply its denominator. Tool receipts alone cannot predict remaining work. */
export function deriveStages(tools: readonly ToolCall[] | undefined, streaming: boolean, stopped = false): StageSummary | null {
  const list = (tools ?? []).filter(t => !t.superseded);
  const latest = list.filter(t => t.name === 'todo_write' && t.state === 'done').at(-1)?.args?.todos;
  const items: StageItem[] = [];
  if (Array.isArray(latest)) latest.forEach((item, index) => {
    const title = String(item?.content ?? item?.title ?? '').trim();
    if (title) items.push({ id: `${index}-${item?.id ?? 'todo'}`, title,
      state: normalizeTodoState(item?.status ?? item?.state, streaming, stopped) });
  });
  const planned = !!items.length;
  const receipts = list.filter(t => t.name !== 'todo_write' || t.state === 'denied' || t.state === 'error');
  if (!planned) {
    if (receipts.length < 3) return null;
    for (const t of receipts) {
      const title = tr(t.verb || autoStageBucket(t.name)?.title || t.name);
      const state = t.background ? 'active' : t.unsure ? 'unknown' : t.state === 'proposed' ? 'pending' : t.state === 'approved' ? 'pending'
        : normalizeTodoState(t.state, streaming, stopped);
      items.push({ id: t.id, title: t.target ? title + ' · ' + t.target : title, state,
        durationMs: t.durationMs && t.durationMs >= 500 ? t.durationMs : undefined });
    }
  }
  const active = items.map(i => i.state === 'active'), activeIndex = planned ? active.indexOf(true) : active.lastIndexOf(true);   // a command in the background runs beside the newest step
  return {
    items, planned, stopped, activeIndex,
    activeTitle: items[activeIndex]?.title ?? null,
    doneCount: items.filter(i => i.state === 'done').length,
    declined: Math.max(items.filter(i => i.state === 'declined').length, receipts.filter(t => t.state === 'denied').length),
    failed: Math.max(items.filter(i => i.state === 'failed').length, receipts.filter(t => t.state === 'error' && !t.unsure).length),
  };
}

export function stageLabel({ items, planned, stopped, doneCount, declined, failed }: StageSummary): string {
  const parts: string[] = [];
  if (stopped) parts.push(tr('Stopped'));
  if (planned) parts.push(tr('{0} of {1} done', [doneCount, items.length]));
  else if (doneCount || (!failed && !declined)) parts.push(tr('{0} done', [doneCount]));
  if (declined) parts.push(tr('{0} declined', [declined]));
  if (failed) parts.push(tr('{0} failed', [failed]));
  if (!planned && items.some(item => item.state === 'unknown')) parts.push(tr('Unconfirmed'));
  return parts.join(' · ');
}

export function formatStageDuration(ms: number): string {
  const sec = Math.max(0, Math.round(ms / 1000));
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${String(sec % 60).padStart(2, '0')}s`;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return `${h}h ${String(m).padStart(2, '0')}m`;
}
