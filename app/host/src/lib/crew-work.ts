import type { SessionAgent } from './types';

/** One step a helper reported: a tool it used ({ verb, target }) or words it wrote ({ said }). */
export interface CrewStep {
  verb?: string;
  target?: string;
  said?: string;
}

/** What a crew row needs to name the helper's work: the popover passes steps, the Monitor passes the host's clipped lastStep. */
export interface CrewWorkSource {
  status: SessionAgent['status'];
  description: string;
  runningTool?: boolean;
  steps?: CrewStep[];
  lastStep?: CrewStep | null;
  todos?: { content: string; status: string }[];
}

/** The helper's current work, before translation: the newest step, an in-progress to-do, "working", or the queued task. */
export type CrewWork =
  | { kind: 'said'; text: string }
  | { kind: 'step'; verb: string; target: string }
  | { kind: 'todo'; text: string }
  | { kind: 'working' }
  | { kind: 'description'; text: string };

function clean(value: string | undefined): string {
  return typeof value === 'string' ? value.trim() : '';
}

export function crewWork(agent: CrewWorkSource): CrewWork | null {
  if (agent.status === 'working') {
    const step = agent.lastStep ?? agent.steps?.at(-1);
    if (step) {
      const said = clean(step.said);
      if (said) return { kind: 'said', text: said };
      const verb = clean(step.verb);
      const target = clean(step.target);
      if (verb || target) return { kind: 'step', verb, target };
    }
    const todo = agent.todos?.find(t => t.status === 'in_progress');
    if (todo && clean(todo.content)) return { kind: 'todo', text: todo.content.trim() };
    if (agent.runningTool) return { kind: 'working' };
    return null;
  }
  if (agent.status === 'queued') {
    // The host prefixes a queued helper's description with "Waiting for its turn."; the row already says "Queued",
    // so the work line names only the task.
    let description = clean(agent.description);
    const wait = 'Waiting for its turn.';
    if (description === wait) description = '';
    else if (description.startsWith(`${wait} `)) description = description.slice(wait.length).trim();
    return description ? { kind: 'description', text: description } : null;
  }
  return null;
}
