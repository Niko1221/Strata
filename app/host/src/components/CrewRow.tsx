import { tr } from '../lib/i18n';
import { elapsed } from '../lib/chat-metrics';
import { crewWork, type CrewWork, type CrewWorkSource } from '../lib/crew-work';
import type { SessionAgent } from '../lib/types';

const states: Record<SessionAgent['status'], string> = {
  working: 'In progress',
  completed: 'Completed',
  failed: 'Failed',
  queued: 'Queued',
  cancelled: 'Cancelled',
};

/** The translated line for a crew row's current work. */
function workText(work: CrewWork | null): string | null {
  if (!work) return null;
  switch (work.kind) {
    case 'said': return work.text;
    case 'step': return [work.verb ? tr(work.verb) : '', work.target].filter(Boolean).join(' ');
    case 'todo': return tr(work.text);
    case 'working': return tr('Working…');
    case 'description': return tr(work.text);
  }
}

export function CrewRow({
  agent,
  now = Date.now(),
  onClick,
}: {
  agent: CrewWorkSource & { id: string; name: string; durationMs: number; updatedAt?: number };
  now?: number;
  onClick?: () => void;
}) {
  const work = workText(crewWork(agent));
  const state = states[agent.status] ?? states.queued;
  const duration = agent.durationMs + (agent.status === 'working' ? Math.max(0, now - (agent.updatedAt ?? now)) : 0);
  const title = [agent.name, work ?? tr(state), tr(elapsed(duration))].filter(Boolean).join(' · ');
  const inner = <>
    <span className="crew-row__dot" aria-hidden="true" />
    <span className="crew-row__info">
      <strong className="crew-row__name">{agent.name}</strong>
      {work ? <span className="crew-row__work">{work}</span> : null}
      <span className="crew-row__status">{tr(state)}</span>
    </span>
    <span className="crew-row__time">{elapsed(duration)}</span>
  </>;
  return onClick
    ? <button type="button" className="crew-row" data-status={agent.status} title={title} onClick={onClick}>{inner}</button>
    : <div className="crew-row" data-status={agent.status} title={title}>{inner}</div>;
}
