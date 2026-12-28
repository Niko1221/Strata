import { tr } from './i18n';
import type { IconName } from '../components/ui';
import type { ToolCall } from './types';

export interface StageItem {
  id: string;
  title: string;
  verb?: string;
  target?: string;
  fullTarget?: string;
  icon?: IconName;
  added?: number;
  removed?: number;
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

/** Extract clean basename for file paths, clean host/path for URLs, or single-line trimmed query. */
export function cleanStepTarget(raw: string | undefined | null, kind: 'file' | 'url' | 'search' | 'command' | 'other' = 'other'): { display: string; full: string } {
  const full = String(raw ?? '').replace(/\s+/g, ' ').trim();
  if (!full) return { display: '', full: '' };
  if (kind === 'url' || /^https?:\/\//i.test(full)) {
    const stripped = full.replace(/^https?:\/\/(?:www\.)?/i, '').replace(/\/$/, '');
    return { display: stripped, full };
  }
  if (kind === 'file' || /^[a-zA-Z]:[\\/]|^\/[^\s]/.test(full) || /[\\/][^\\/\s]+\.[a-zA-Z0-9]{1,8}$/.test(full)) {
    const parts = full.split(/[\\/]+/).filter(Boolean);
    const base = parts.at(-1) ?? full;
    return { display: base, full };
  }
  if (kind === 'search') {
    const cleaned = full.replace(/\|/g, ' | ').replace(/\s+/g, ' ').trim();
    return { display: cleaned, full };
  }
  return { display: full, full };
}

function lineDeltaOf(t: ToolCall): { added?: number; removed?: number } {
  const args = t.args as Record<string, unknown> | undefined;
  if (!args || typeof args !== 'object') return {};
  if (typeof args.old_string === 'string' && typeof args.new_string === 'string') {
    const oldLines = args.old_string ? args.old_string.split(/\r?\n/).length : 0;
    const newLines = args.new_string ? args.new_string.split(/\r?\n/).length : 0;
    if (oldLines || newLines) return { added: newLines, removed: oldLines };
  }
  if (t.name === 'write' && typeof args.content === 'string' && args.content) {
    return { added: args.content.split(/\r?\n/).length, removed: 0 };
  }
  return {};
}

export function formatStageStep(t: ToolCall, state: StageItem['state']): Pick<StageItem, 'verb' | 'target' | 'fullTarget' | 'icon' | 'added' | 'removed'> {
  const active = state === 'active';
  const rawTarget = t.target || (typeof t.args?.file_path === 'string' ? t.args.file_path
    : typeof t.args?.path === 'string' ? t.args.path
    : typeof t.args?.url === 'string' ? t.args.url
    : typeof t.args?.query === 'string' ? t.args.query
    : typeof t.args?.pattern === 'string' ? t.args.pattern
    : typeof t.args?.description === 'string' ? t.args.description
    : typeof t.args?.command === 'string' ? t.args.command : '');

  switch (t.name) {
    case 'read':
    case 'read_batch': {
      const c = cleanStepTarget(rawTarget, 'file');
      return { verb: tr(active ? 'Reading' : 'Read'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'file' };
    }
    case 'read_image': {
      const c = cleanStepTarget(rawTarget, 'file');
      return { verb: tr(active ? 'Inspecting' : 'Inspected'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'image' };
    }
    case 'edit': {
      const c = cleanStepTarget(rawTarget, 'file');
      return { verb: tr(active ? 'Editing' : 'Edited'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'pencil', ...lineDeltaOf(t) };
    }
    case 'write': {
      const c = cleanStepTarget(rawTarget, 'file');
      return { verb: tr(active ? 'Writing' : 'Wrote'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'pencil', ...lineDeltaOf(t) };
    }
    case 'grep':
    case 'glob': {
      const c = cleanStepTarget(rawTarget, 'search');
      return { verb: tr(active ? 'Searching' : 'Searched'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'search' };
    }
    case 'web_search': {
      const c = cleanStepTarget(rawTarget, 'search');
      return { verb: tr(active ? 'Searching web' : 'Web search'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'search' };
    }
    case 'web_fetch': {
      const c = cleanStepTarget(rawTarget, 'url');
      return { verb: tr(active ? 'Opening' : 'Opened'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'link' };
    }
    case 'pwsh':
    case 'bash': {
      const c = cleanStepTarget(rawTarget, 'command');
      return { verb: tr(active ? 'Running' : 'Ran'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'play' };
    }
    default: {
      if (t.name.startsWith(MCP_MEM_PREFIX)) {
        const c = cleanStepTarget(rawTarget, 'search');
        return { verb: tr(active ? 'Searching' : 'Searched'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'search' };
      }
      if (t.name.startsWith(MCP_VB_PREFIX) || t.name.startsWith(MCP_BR_PREFIX)) {
        const c = cleanStepTarget(rawTarget, 'url');
        return { verb: tr(active ? 'Checking' : 'Checked'), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'computer' };
      }
      const rawVerb = t.verb || autoStageBucket(t.name)?.title || t.name;
      const conciseVerb = rawVerb
        .replace(/^Read a file$/i, active ? 'Reading' : 'Read')
        .replace(/^Edited a file$/i, active ? 'Editing' : 'Edited')
        .replace(/^Wrote a file$/i, active ? 'Writing' : 'Wrote')
        .replace(/^Searched inside files$/i, active ? 'Searching' : 'Searched')
        .replace(/^Searched the web$/i, active ? 'Searching web' : 'Web search')
        .replace(/^Opened a web page$/i, active ? 'Opening' : 'Opened')
        .replace(/^Ran a command$/i, active ? 'Running' : 'Ran');
      const c = cleanStepTarget(rawTarget, 'other');
      return { verb: tr(conciseVerb), target: c.display || undefined, fullTarget: c.full || undefined, icon: 'tool' };
    }
  }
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
      const state = t.background ? 'active' : t.unsure ? 'unknown' : t.state === 'proposed' ? 'pending' : t.state === 'approved' ? 'pending'
        : normalizeTodoState(t.state, streaming, stopped);
      const rawVerb = t.verb || autoStageBucket(t.name)?.title;
      const legacyVerb = rawVerb ? tr(rawVerb) : t.name;
      const legacyTitle = t.target ? `${legacyVerb} · ${t.target}` : legacyVerb;
      // Preserve explicit background / unconfirmed status copy verbatim (e.g. "Running in the background · cmd").
      if (t.background || t.unsure) {
        items.push({
          id: t.id,
          title: legacyTitle,
          fullTarget: t.target || undefined,
          state,
          durationMs: t.durationMs && t.durationMs >= 500 ? t.durationMs : undefined,
        });
        continue;
      }
      const formatted = formatStageStep(t, state);
      items.push({
        id: t.id,
        title: legacyTitle,
        verb: formatted.verb,
        target: formatted.target,
        fullTarget: formatted.fullTarget,
        icon: formatted.icon,
        added: formatted.added,
        removed: formatted.removed,
        state,
        durationMs: t.durationMs && t.durationMs >= 500 ? t.durationMs : undefined,
      });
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

/** Calm flagship summary heading ("Worked for 1m 29s · 7 steps" when done, or live active step while working). */
export function stageHeading(summary: StageSummary, { streaming, durationMs }: { streaming: boolean; durationMs?: number }): string {
  const { items, planned, stopped, doneCount, declined, failed, activeIndex, activeTitle } = summary;
  const activeItem = activeIndex >= 0 ? items[activeIndex] : undefined;
  const conciseActive = activeItem?.verb
    ? (activeItem.target ? `${activeItem.verb} ${activeItem.target}` : activeItem.verb)
    : activeTitle;
  const cleanDone = !stopped && !declined && !failed && doneCount === items.length && !items.some(i => i.state === 'unknown');
  if (streaming) {
    if (conciseActive) return `${conciseActive}…`;
    if (planned) return tr('{0} of {1} done', [doneCount, items.length]);
    return tr(items.length === 1 ? 'Working · 1 step' : 'Working · {0} steps', [items.length]);
  }
  if (!cleanDone) {
    const base = stageLabel(summary);
    return activeTitle ? `${base} · ${activeTitle}` : base;
  }
  const stepText = tr(items.length === 1 ? '1 step' : '{0} steps', [items.length]);
  if (durationMs && durationMs >= 1000) {
    return tr('Worked for {0} · {1}', [formatStageDuration(durationMs), stepText]);
  }
  return tr('Worked · {0}', [stepText]);
}

export function formatStageDuration(ms: number): string {
  const sec = Math.max(0, Math.round(ms / 1000));
  if (sec < 60) return `${sec}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${String(sec % 60).padStart(2, '0')}s`;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return `${h}h ${String(m).padStart(2, '0')}m`;
}
