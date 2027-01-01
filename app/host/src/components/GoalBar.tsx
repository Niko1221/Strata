import { Suspense, useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { sayLines } from '../lib/app-lines';
import { clockTime } from '../lib/format';
import { WORDS, endsText, goalAction, openGoals, useGoal, useGoalSheet, type Goal } from '../lib/goal';
import { lazyScreen } from '../lib/lazy-screen';
import { usePlanQuiet } from '../lib/plan';
import { plainError, pushToast, resumeGoal, useStore } from '../lib/store';
import { Btn, Dialog, Icon, IconBtn } from './ui';

const GoalPage = lazyScreen(() => import('./GoalPage'), m => m.GoalPage);
const buttonsOf = (goal: Goal) => goal.can ?? { pause: goal.phase === 'active', resume: goal.phase === 'paused' || goal.phase === 'blocked', edit: goal.phase !== 'complete' };
const sum = (ends: Record<string, number> = {}) => Object.values(ends).reduce((a, n) => a + n, 0);
/** Where the goal is, in one short phrase. */
export function goalStatusText(goal: Goal, awaitingQuestion = false): string {
  if (awaitingQuestion && (goal.can ? goal.can.pause : goal.phase !== 'complete')) return tr('Waiting for your answer');
  if (goal.word) {
    const { run, can, round, maxRounds } = goal, open = can?.pause || can?.resume, needs = run?.ends['needs you'], since = goal.word === 'waits' && goal.since && Date.now() - goal.since > 60_000, words = since ? tr('Waiting since {0}', [clockTime(goal.since!)]) : tr(WORDS[goal.word] ?? goal.word, [goal.of]);
    if (!open && goal.word !== 'rests' && sum(run?.ends) > 1) return endsText(run?.ends);
    const step = ['works', 'looks', 'checks'].includes(goal.word) && round > 0 ? '. ' + (run && run.part > 1 ? tr('Part {0}, step {1} of {2}', [run.part, round, maxRounds]) : tr('Step {0} of {1}', [round, maxRounds])) : '';
    return words + (goal.why ? ': ' + sayLines(goal.why, goal.said) : '') + step + (open && needs ? ` · ${endsText({ 'needs you': needs })}` : '');
  }
  switch (goal.phase) {
    case 'paused': return tr('Paused');
    case 'blocked': return goal.blockedKey ? tr(goal.blockedKey) : goal.blocked || tr('Needs you');
    case 'complete': return goal.why ? sayLines(goal.why, goal.said) : tr('The assistant says the goal is done.');
    default: return tr('Working');   // no "step 1 of 256": the host's round count is not a measure of progress
  }
}

/** The host owns the goal; every button asks it and draws the answer. */
export function GoalBar({ chatId, embedded = false }: { chatId: string | null | undefined; embedded?: boolean }) {
  const goal = useGoal(chatId, !embedded);
  const plan = usePlanQuiet(chatId), streaming = useStore(s => s.streaming);
  const awaitingQuestion = useStore(s => !!(chatId && s.agentAsks[chatId]?.length));
  const [editing, setEditing] = useState(false), [removing, setRemoving] = useState(false), [text, setText] = useState('');
  const [target, setTarget] = useState<string>(), [was, setWas] = useState(''), [busy, setBusy] = useState(false);
  useEffect(() => { setEditing(false); setRemoving(false); }, [chatId]);
  if (!chatId || !goal) return null;
  const inPlan = plan?.state === 'running' || plan?.state === 'paused';
  if (embedded !== inPlan) return null;
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    try { await fn(); }
    catch (e) { pushToast('error', tr("The goal was not changed"), plainError(e)); }
    finally { setBusy(false); }
  };
  const can = buttonsOf(goal), red = goal.said?.some(l => [l, ...(l.values ?? [])].some(x => /failed and was not run again|speaks of a failure/.test((x as { key?: string } | null)?.key ?? ''))), many = (goal.open ?? 0) > 1 ? goal.open! : 0, status = goalStatusText(goal, awaitingQuestion);
  return <>
    <div className="goalbar" data-phase={goal.phase} data-word={goal.word} role="group" aria-label={tr("Goal")}>
      <Icon name={goal.word ? (goal.word === 'reached' ? 'check' : 'bolt') : goal.phase === 'complete' && !red ? 'check' : 'bolt'} size={16}/>
      <span className="goalbar__text" title={goal.word || goal.why ? `${goal.objective} · ${status}` : goal.objective}><strong>{goal.run && goal.step ? tr('Goal {0} of {1}', [goal.step.index, goal.step.total]) : tr("Goal")}</strong><span> · {goal.objective}</span><span className="goalbar__state"> · {status}</span></span>
      {goal.can?.seek && <Btn size="sm" variant="ghost" disabled={busy} onClick={() => void run(() => goalAction(chatId, 'look'))}>{tr(goal.can.seek)}</Btn>}
      {goal.run && <Btn size="sm" variant="ghost" onClick={() => openGoals(chatId, false)}>{tr("Open")}</Btn>}
      {!(embedded && plan?.state === 'paused') && (can.resume
        ? <IconBtn name="play" title={tr("Resume the goal")} size={16} disabled={busy || streaming} onClick={() => void resumeGoal()}/>
        : can.pause && <IconBtn name="pause" title={tr(goal.why?.startsWith('Going on in') ? 'Not now' : 'Pause the goal')} size={16} disabled={busy} onClick={() => void run(() => goalAction(chatId, 'pause'))}/>)}
      {can.edit ? <IconBtn name="pencil" title={tr("Edit the goal")} size={16} disabled={busy} onClick={() => { setText(goal.objective); setWas(goal.objective); setTarget(goal.id); setEditing(true); }}/> : null}
      <IconBtn name="x" title={tr("Remove the goal")} size={16} disabled={busy} onClick={() => { setTarget(goal.id); setRemoving(true); }}/>
    </div>
    <Dialog open={editing} compact title={tr("Edit the goal")} onClose={() => setEditing(false)} actions={<><Btn onClick={() => setEditing(false)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={busy || !text.trim()} onClick={() => void run(async () => { await goalAction(chatId, 'edit', text.trim(), target, was); setEditing(false); })}>{tr("Save goal")}</Btn></>}>
      <label className="input-field"><span>{tr("What should the assistant keep working towards?")}</span><textarea className="st-input" rows={3} value={text} onChange={e => setText(e.target.value)} autoFocus/></label>
    </Dialog>
    <Dialog open={removing} compact title={many ? tr("Remove all {0} goals of this list?", [many]) : tr("Remove this goal?")} onClose={() => setRemoving(false)} actions={<><Btn onClick={() => setRemoving(false)}>{tr(many ? "Cancel" : "Keep goal")}</Btn><Btn variant="danger" disabled={busy} onClick={() => void run(async () => { await goalAction(chatId, 'clear', undefined, target); setRemoving(false); })}>{tr(many ? "Remove" : "Remove goal")}</Btn></>}>
      <p>{tr(many ? "The one in work stops and the others do not begin. Your chat and files stay as they are." : "The assistant stops working towards it. Your chat and files stay as they are.")}</p>
    </Dialog>
  </>;
}

export function GoalSheet(props: { chatId: string | null | undefined; mode: string; start: (line: string, accepted: () => void) => unknown }) {
  const sheet = useGoalSheet();
  return sheet && sheet.chat === props.chatId ? <Suspense fallback={null}><GoalPage {...props} chatId={sheet.chat} card={sheet.card}/></Suspense> : null;
}
