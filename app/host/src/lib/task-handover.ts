import { tr } from './i18n';
import { inWords } from './app-lines';
import type { Task } from './tasks';
import type { Session } from './types';
import { loopEndNote } from './loop';
import { sessionTitle } from './session-title';
import { blockedReason, hasTaskResult, outcomeLabel, stoppedLine, taskAnswer, taskFiles, taskOutcome, when } from './task-outcome';

/** Only strip the host's generated note (server/task-report.mjs). Quoted
 * paragraphs in the answer are part of the answer, not approval requests. */
export function splitTaskOutput(output: string, reason?: string | null): { found: string; did: string[]; attention: string } {
  let text = String(output ?? '').trim();
  let attention = '';
  const note = /\n\n> ([^\n]*)$/.exec(text);
  if (note && (note[1] === reason || /^This task (?:wanted to change something and )?needed a yes\b/.test(note[1]))) {
    attention = blockedReason(note[1]);
    text = text.slice(0, note.index).trim();
  }
  const cut = /\n\n---\n\n\*\*What it did\*\*\n\n([\s\S]*)$/.exec(text);
  const did = cut ? cut[1].split('\n').map(line => {
    const step = line.replace(/^-\s*/, '').trim();
    return step.startsWith('Could not do this by itself:') ? blockedReason(step) : step;
  }).filter(Boolean) : [];
  return { found: (cut ? text.slice(0, cut.index) : text).trim(), did, attention };
}

const MAX_STEPS = 10, MAX_STEP = 160;

export const taskHandoverTitle = (task: Task) => tr('Continuing from the task “{0}”', [task.title]);

/** Also used verbatim for the preview before the new conversation is sent. */
export function taskHandoverMessage(task: Task): string {
  const outcome = taskOutcome(task);
  const started = when(task.lastRunAt, task.timeZone);
  const ran = started && [started, task.timeZone].filter(Boolean).join(' · ');
  const time = !ran || outcome === 'never' ? '' : outcome === 'done' ? tr('(ran {0}, finished).', [ran])
    : outcome === 'error' ? tr('(ran {0}, did not finish).', [ran]) : tr('(started {0}).', [ran]);
  const parts = [[`**${taskHandoverTitle(task)}**`, time].filter(Boolean).join(' ')];
  const label = [outcomeLabel(task), hasTaskResult(task) && task.demo ? tr('Example') : ''].filter(Boolean).join(' · ');
  parts.push(`**${label}**`);
  if (task.error && (outcome === 'error' || outcome === 'interrupted')) {
    parts.push(`**${tr('What went wrong')}**\n\n${tr(task.error.trim())}`);
  }
  const { found, did, attention } = splitTaskOutput(taskAnswer(task), task.attention);
  if (outcome === 'blocked') {
    const operation = hasTaskResult(task) && (blockedReason(task.attention) || attention);
    if (operation) parts.push(operation);
    parts.push(tr('Strata denied this operation because it needed permission. There’s no pending request to approve.'));
  } else if (attention) parts.push(`**${tr('Needs your attention')}**\n\n${attention}`);
  if (found) parts.push(`**${outcome === 'blocked' ? tr('Partial result') : tr('What it found')}**\n\n${found}`);
  if (stoppedLine(task)) parts.push(stoppedLine(task));
  if (did.length) {
    // the steps of a long run are many and long: the first ones, shortened
    const shown = did.slice(0, MAX_STEPS).map(l => `- ${l.length > MAX_STEP ? `${l.slice(0, MAX_STEP - 1)}…` : l}`);
    if (did.length > MAX_STEPS) shown.push(`- ${tr('…and {0} more steps', [did.length - MAX_STEPS])}`);
    parts.push(`**${tr('What it did')}**\n\n${shown.join('\n')}`);
  }
  const files = taskFiles(task);
  if (files.length) parts.push(`**${tr('Files')}**\n\n${files.map(f => `- ${f.path}`).join('\n')}`);
  parts.push(tr('Please help me take it from here.'));
  return parts.join('\n\n');
}

export const chatHandoverTitle = (session: Pick<Session, 'title' | 'messages' | 'defaultTitle'>) => tr('Continuing from the chat “{0}”', [sessionTitle(session)]);

/**
 * "Continue in a new chat" on a chat or a loop that went wrong (the board): what was asked last, what went wrong or what the last answer
 * was, and, for a loop, how it ended, so the new chat can take it from there.
 */
export function chatHandoverMessage(session: Session): string {
  const real = session.messages.filter(m => !m.local);
  const answer = [...real].reverse().find(m => m.role === 'assistant');
  const asked = [...real].reverse().find(m => m.role === 'user');
  const parts = [`**${chatHandoverTitle(session)}**`];
  const loop = session.loop;
  if (loop) {
    const ended = loop.endedWhy && loop.endedWhy !== 'stopped' && loop.endedWhy !== 'closed' ? `\n\n${loopEndNote(loop.endedWhy, loop.answers)}` : '';
    parts.push(`**${tr('The loop')}**\n\n${loop.prompt}${ended}`);
  } else if (asked?.content) parts.push(`**${tr('What I asked')}**\n\n${asked.content.trim().slice(0, 1500)}`);
  if (answer?.error) parts.push(`**${tr('What went wrong')}**\n\n${tr(String(answer.error).trim())}`);
  const said = (answer ? inWords(answer).content ?? '' : '').trim() || (loop?.lastText ?? '');
  if (said) parts.push(`**${tr('The last answer')}**\n\n${said.slice(0, 2000)}`);
  parts.push(tr('Please help me take it from here.'));
  return parts.join('\n\n');
}
