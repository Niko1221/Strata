import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { elapsed } from '../lib/chat-metrics';
import { useStore } from '../lib/store';
import { CrewRow } from './CrewRow';
import type { SessionAgent } from '../lib/types';

/** One helper the host reports as running, with the work it is on right now. */
type HelperRow = {
  chatId: string;
  id: string;
  name: string;
  status: string;
  durationMs: number;
  tokens: number;
  chatTitle: string;
  runningTool?: boolean;
  lastStep?: { verb?: string; target?: string; said?: string } | null;
  todos?: { content: string; status: string }[];
};

/** The labels a running helper can show. Only working and queued reach this card; finished ones are left out by the host. */
const states: Record<string, string> = { working: 'In progress', queued: 'Queued' };

const STATUSES: SessionAgent['status'][] = ['working', 'completed', 'failed', 'queued', 'cancelled'];
const plainStatus = (value: string): SessionAgent['status'] =>
  STATUSES.includes(value as SessionAgent['status']) ? value as SessionAgent['status'] : 'queued';

/**
 * Monitor card: the helpers running right now across every chat. It asks the host every 5 s while the page is visible and
 * stops asking when it is hidden, like the rest of the Monitor screen. Each row names its chat so the person can see where the work is.
 * With Crew view on, the same helpers are listed compactly with the work each one is on.
 */
export function MonitorHelpers() {
  const [helpers, setHelpers] = useState<HelperRow[] | null>(null);
  const crewView = useStore(s => s.crewView);
  useEffect(() => {
    let alive = true;
    const ask = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      api.get<{ helpers: HelperRow[] }>('/api/agent/helpers')
        .then(v => { if (alive) setHelpers(v.helpers ?? []); })
        .catch(() => { if (alive) setHelpers([]); });
    };
    ask();
    const timer = setInterval(ask, 5000);
    return () => { alive = false; clearInterval(timer); };
  }, []);
  if (helpers === null) return null;
  return <section className="st-card monitor-helpers" aria-label={tr("Helpers")} data-snapshot-skip>
    <h2 className="h4">{tr("Helpers")}</h2>
    {helpers.length === 0
      ? <p className="small muted">{tr("No helpers are running.")}</p>
      : crewView
        ? <div className="stack">
            {helpers.map(h => <CrewRow
              key={`${h.chatId}:${h.id}`}
              agent={{
                id: h.id,
                name: h.name,
                description: h.chatTitle,
                status: plainStatus(h.status),
                durationMs: h.durationMs,
                updatedAt: Date.now() - h.durationMs,
                runningTool: h.runningTool === true,
                lastStep: h.lastStep ?? null,
                todos: h.todos,
              }}
              now={Date.now()}
            />)}
          </div>
        : <div className="stack">
            {helpers.map(h => <div key={`${h.chatId}:${h.id}`} className="monitor-helper-row">
              <span className="strong">{tr(h.name)}</span>
              {h.chatTitle ? <span className="xs muted">{tr(h.chatTitle)}</span> : null}
              <span className="xs muted">{tr(states[h.status] ?? 'In progress')}</span>
              <span className="xs muted num">{elapsed(h.durationMs)}</span>
            </div>)}
          </div>}
  </section>;
}
