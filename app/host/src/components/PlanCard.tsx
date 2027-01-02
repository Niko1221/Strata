import { useEffect, useId, useRef, useState } from 'react';
import { sayLines } from '../lib/app-lines';
import { tr } from '../lib/i18n';
import {
  cancelQueued, loadPlan, loadQueue, planDrafts, planEdit, planLimits, planReject, planStillRunning, queuedWhen, stepTooLong,
  stepsDone, usePlanNotStarted, usePlanQuiet, useQueue, validSteps, type EditedStep, type Plan, type QueuedMessage,
} from '../lib/plan';
import { approvePlan, forgetWaitingInput, pushToast, startPlanGoal, useStore } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { useImeKeys } from '../lib/ime-keys';
import { Btn, Icon, IconBtn } from './ui';
import { GoalBar } from './GoalBar';
import '../styles/chat-plan.css';

const STEP_WORDS = { done: 'done', running: 'working on it', failed: 'failed', skipped: 'skipped', pending: 'waiting' } as const;
const problemText = (e: unknown) => plainFailureText(e instanceof Error ? e.message : String(e)).message;

export function PlanSteps({ plan, active = false }: { plan: Plan; active?: boolean }) {
  return <ol className="plan__steps">
    {plan.steps.map((s, i) => <li key={s.id} className="plan__step" data-state={s.state === 'running' && !active ? 'historical' : s.state} aria-current={active && s.state === 'running' ? 'step' : undefined}>
      <span className="plan__no" aria-hidden="true">{s.state === 'done' ? <Icon name="check" size={13}/> : s.state === 'failed' ? <Icon name="x" size={13}/> : i + 1}</span>
      <span className="plan__text">{s.text}{s.state === 'done' && s.summary ? <small>{sayLines(s.summary, s.said)}</small> : s.detail ? <small>{s.detail}</small> : null}{s.state === 'running' && !active
        ? <small>{tr('Last reported step')}</small>
        : <span className="sr-only"> ({tr(STEP_WORDS[s.state])})</span>}</span>
    </li>)}
  </ol>;
}

function planCount(plan: Plan): string {
  if (['proposed', 'approved', 'rejected', 'handed'].includes(plan.state)) return tr('{0} steps', [plan.steps.length]);
  return tr('{0} of {1} done', [stepsDone(plan), plan.steps.length]);
}

function ResumePlan({ chatId, plan }: { chatId: string; plan: Plan }) {
  const streaming = useStore(s => s.streaming);
  const planMode = useStore(s => s.sessions.find(c => c.id === chatId)?.preferences?.mode === 'plan');
  const [busy, setBusy] = useState(false);
  return <Btn icon="play" variant="ghost" size="sm" disabled={busy || streaming} onClick={async () => {
    setBusy(true);
    try { await startPlanGoal(plan.id, chatId); }
    catch (e) { pushToast('error', tr('The plan could not resume'), problemText(e)); }
    finally { setBusy(false); }
  }}>{tr(planMode ? 'Resume in Ask first' : 'Resume')}</Btn>;
}

/** Running and paused plans share one disclosure next to the input. Switching chats resets the open state. */
export function PlanDock({ chatId }: { chatId: string | null | undefined }) {
  const plan = usePlanQuiet(chatId);
  if (!chatId || !plan || (plan.state !== 'running' && plan.state !== 'paused')) return null;
  return <Progress key={chatId + '/' + plan.id} chatId={chatId} plan={plan}/>;
}

function Progress({ chatId, plan }: { chatId: string; plan: Plan }) {
  const [open, setOpen] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  const id = useId();
  const paused = plan.state === 'paused';
  const streaming = useStore(s => s.activeSession === chatId && s.streaming);
  const [check, setCheck] = useState<{plan: Plan; active?: boolean}>();
  const [revision, retry] = useState(0);
  useEffect(() => {
    if (paused || streaming) return;
    let current = true;
    void planStillRunning(chatId).then(active => {
      if (!current) return;
      setCheck({plan,active});
      if (!active) void loadPlan(chatId);
    }, () => { if (current) setCheck({plan}); });
    return () => { current = false; };
  }, [chatId, plan, paused, streaming, revision]);
  const unconfirmed = !streaming && !paused && (check?.plan !== plan || !check.active);
  const step = unconfirmed || paused ? 0 : plan.steps.findIndex(s => s.state === 'running') + 1;
  const label = unconfirmed ? tr(check?.plan === plan && check.active === false ? 'No active run' : 'Status unconfirmed') : step ? tr('Step {0} of {1}', [step, plan.steps.length]) : planCount(plan);
  const text = open && plan.title ? plan.title : plan.steps[step - 1]?.text || plan.title;
  return <section className="plan-dock" aria-label={tr('Plan')} data-open={open} onKeyDown={e => {
    if (e.key === 'Escape' && open && e.currentTarget.contains(e.target as Node)) {
      e.preventDefault(); e.stopPropagation(); setOpen(false); toggle.current?.focus();
    }
  }}>
    <div className="plan-dock__line">
      <button ref={toggle} type="button" className="plan-dock__toggle" aria-expanded={open} aria-controls={id} onClick={() => setOpen(v => !v)} title={text}>
        <Icon name={paused ? 'pause' : 'layers'} size={15}/>
        <span className="plan-dock__count" aria-live="polite" aria-atomic="true">{paused ? tr('Paused') + ' · ' : ''}{label}</span>
        <span className="plan-dock__step">{text}</span>
        <Icon name="chevron" size={13}/>
      </button>
      {(paused || (unconfirmed && check?.plan === plan && check.active === false)) && <ResumePlan chatId={chatId} plan={plan}/>}
      {unconfirmed && <Btn size="sm" onClick={() => retry(n => n + 1)}>{tr('Check status')}</Btn>}
    </div>
    <div id={id} className="plan-dock__body" hidden={!open}>
      {open && <>
        {unconfirmed && <p className="plan__note">{tr('Last recorded steps. Review any changes before repeating work.')}</p>}
        <PlanSteps plan={plan} active={!unconfirmed && !paused}/>
        <GoalBar embedded chatId={chatId}/>
      </>}
    </div>
  </section>;
}

/** The review stays with the original prompt. Progress lives at the composer and finished plans collapse. */
export function PlanCard({ chatId, planId }: {
  chatId: string | null | undefined; planId: string;
}) {
  const plan = usePlanQuiet(chatId);
  if (!chatId || !plan || plan.id !== planId || plan.state === 'running' || plan.state === 'paused') return null;
  return <PlanReview key={chatId + '/' + plan.id} chatId={chatId} plan={plan}/>;
}

function PlanReview({ chatId, plan }: { chatId: string; plan: Plan }) {
  const streaming = useStore(s => s.streaming);
  const mode = useStore(s => {
    const prefs = s.sessions.find(c => c.id === chatId)?.preferences;
    return prefs?.agent === false ? 'chat' : prefs?.mode;
  });
  const attempt = useStore(s => {
    if (plan.state !== 'approved') return;
    const rows = s.sessions.find(c => c.id === chatId)?.messages;
    if (rows) for (let i = rows.length - 1; i >= 0; i--) {
      const row = rows[i];
      if (row.planRun?.id === plan.id) return row.planRun;
      if (row.planId === plan.id) break;
    }
  });
  const notStarted = usePlanNotStarted(chatId, plan) || attempt?.state === 'rejected';
  const [checked, setChecked] = useState<{ plan: Plan; attempt: typeof attempt; active: boolean }>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [draft, setDraft] = useState(() => {
    const old = planDrafts.get(chatId);
    return old?.planId === plan.id ? old : undefined;
  });
  const root = useRef<HTMLElement>(null);
  const ime = useImeKeys();
  const proposed = plan.state === 'proposed';
  const revision = plan.updatedAt ?? JSON.stringify([plan.title, plan.steps, plan.caution]);
  const conflict = draft && draft.revision !== revision;
  const run = async (fn: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    setError('');
    try { await fn(); }
    catch (e) { setError(problemText(e)); }
    finally { setBusy(false); }
  };
  function edit(steps: EditedStep[], focus?: number) {
    const next = { planId: plan.id, revision: draft?.revision ?? revision, steps };
    planDrafts.set(chatId, next);
    setDraft(next);
    if (focus !== undefined) requestAnimationFrame(() => root.current?.querySelectorAll<HTMLTextAreaElement>('.plan__input')[focus]?.focus());
  }
  function finishEditing() {
    planDrafts.delete(chatId);
    setDraft(undefined);
    setError('');
    requestAnimationFrame(() => root.current?.querySelector<HTMLButtonElement>('.plan-edit')?.focus());
  }
  const problem = error && <p className="plan-problem" role="alert">{tr(error)}</p>;
  if (draft && (proposed || plan.state === 'approved')) {
    const valid = !busy && !conflict && validSteps(plan, draft.steps);
    const save = () => valid && void run(async () => {
      await planEdit(chatId, plan, draft.steps);
      finishEditing();
    });
    const limit = draft.steps.length >= planLimits.steps;
    return <section ref={root} className="plan plan-review" aria-label={tr("Edit the plan")} aria-busy={busy}
      onKeyDown={e => {
        if (ime.owns(e)) return;
        if (e.key === 'Enter' && e.target instanceof HTMLTextAreaElement) { e.preventDefault(); if (!e.shiftKey) save(); }
        if (e.key === 'Escape' && !busy) { e.preventDefault(); e.stopPropagation(); finishEditing(); }
      }}>
      <div className="plan__head"><b>{tr("Edit the plan")}</b><span>{tr('{0} of {1} steps', [draft.steps.length, planLimits.steps])}</span></div>
      {conflict && <p role="alert" className="plan-problem">{tr('The plan changed. Copy any edits you need, then cancel to review the latest version.')}</p>}
      <div className="plan__edit">
        {draft.steps.map((step, i) => {
          const original = plan.steps.find(s => s.id === step.id);
          const input = (field: 'text' | 'detail') => {
            const value = step[field] ?? '';
            const excess = stepTooLong(value, field, original?.[field]);
            const label = field === 'text' ? tr('Step {0}', [i + 1]) : tr('Step {0} details', [i + 1]);
            return <>
              <textarea rows={1} {...ime.events} className={field === 'text' ? 'st-input plan__input' : 'st-input plan__detail'} value={value}
                disabled={busy} aria-label={label} aria-invalid={excess || (field === 'text' && !value.trim())}
                placeholder={field === 'detail' ? tr('Optional details') : tr('Describe the step')}
                onChange={e => edit(draft.steps.map((s, j) => i === j ? { ...s, [field]: e.target.value.replace(/[\r\n]+/g, ' ') } : s))}/>
              {excess && <small className="plan-problem" role="alert">{tr('Use at most {0} characters', [planLimits[field]])} · {value.trim().length}</small>}
            </>;
          };
          return <div className="plan__row" key={step.id}>
            <span className="plan__no" aria-hidden="true">{i + 1}</span>
            <div className="plan__fields">
              {input('text')}
              {step.detail !== undefined ? input('detail') :
                <button className="plan-add-detail" type="button" disabled={busy} onClick={e => {
                  const fields = e.currentTarget.parentElement;
                  edit(draft.steps.map((s, j) => i === j ? { ...s, detail: '' } : s));
                  requestAnimationFrame(() => fields?.querySelector<HTMLTextAreaElement>('.plan__detail')?.focus());
                }}>{tr('Add details')}</button>}
            </div>
            <IconBtn name="x" size={15} title={tr("Remove step {0}", [i + 1])} disabled={busy || draft.steps.length < 2}
              onClick={() => edit(draft.steps.filter((_, n) => n !== i), Math.min(i, draft.steps.length - 2))}/>
          </div>;
        })}
        <Btn size="sm" disabled={busy || limit} icon="plus" onClick={() => edit([...draft.steps, { id: crypto.randomUUID(), text: '' }], draft.steps.length)}>{tr("Add a step")}</Btn>
      </div>
      {problem}
      <div className="plan__acts">
        <Btn size="sm" variant="primary" disabled={!valid} onClick={save}>{tr(busy ? 'Saving…' : 'Save changes')}</Btn>
        <Btn size="sm" variant="ghost" disabled={busy} onClick={finishEditing}>{tr("Cancel")}</Btn>
      </div>
    </section>;
  }
  const approve = () => run(() => approvePlan(chatId, plan.id));
  const goal = () => run(() => startPlanGoal(plan.id, chatId));
  const uncertain = plan.state === 'approved' && !notStarted && !streaming && attempt?.state !== 'complete';
  const active = checked?.plan === plan && checked.attempt === attempt ? checked.active : undefined;
  if (!proposed && !notStarted && !uncertain) {
    const labels = { approved: 'Approved', rejected: 'Rejected', done: 'Complete', stopped: 'Stopped', proposed: 'Awaiting approval', running: 'In progress', paused: 'Paused', handed: 'Runs as goals' };
    return <details className="plan-record">
      <summary><Icon name="layers" size={15}/><span>{plan.title || tr('Plan')}</span>{tr(labels[plan.state])}<Icon name="chevron" size={13}/></summary>
      <PlanSteps plan={plan}/>
    </details>;
  }
  const recover = uncertain && active === false;
  return <section ref={root} className="plan plan-review" data-state={plan.state} aria-label={tr('Plan')} aria-busy={busy}>
    <div className="plan__head"><b><Icon name="layers" size={16}/>{tr(proposed ? 'Awaiting approval' : notStarted ? 'Approved · Couldn’t start' : 'Approved')}</b><span>{planCount(plan)}</span></div>
    {plan.title && <h3 className="plan-title">{plan.title}</h3>}
    <PlanSteps plan={plan}/>
    {plan.caution && <p className="plan__note" role="status">{tr(plan.caution)}</p>}
    {problem}
    <div className="plan-decision">
      {uncertain ? <p className="plan__note" role="status">{tr(active === true ? 'This chat is still working. Check again after it finishes.' : recover ? 'No active run. Review any changes already made before editing and approving again.' : 'Execution status is unknown. Check before repeating any work.')}</p>
        : <p className="plan__note">{tr(mode === 'bypass' ? 'Approval starts one turn in Auto mode. Commands may run automatically.' :
          mode === 'chat' ? 'Approval starts one turn in Chat mode.' :
          mode === 'plan' ? 'Approving or starting a goal switches this chat from Plan to Ask first.' :
          'Approval starts one turn in Ask first mode.')}</p>}
      <div className="plan__acts">
        {uncertain ? <Btn size="sm" icon="refresh" disabled={busy} onClick={() => void run(async () => {
          setChecked({ plan, attempt, active: await planStillRunning(chatId) });
        })}>{tr('Check status')}</Btn>
          : <Btn size="sm" variant="primary" icon="check" disabled={busy || streaming} onClick={approve}>{tr(busy ? 'Working…' : proposed ? 'Approve & run' : 'Run here')}</Btn>}
        {(!uncertain || recover) && <>
          <Btn size="sm" className="plan-edit" icon="pencil" disabled={busy} onClick={() => edit(plan.steps.map(({ id, text, detail }) => ({ id, text, detail })), 0)}>{tr("Edit")}</Btn>
          <Btn size="sm" variant="ghost" disabled={busy} onClick={() => void run(() => planReject(chatId, plan.id))}>{tr(proposed ? "Reject" : "Cancel")}</Btn>
        </>}
      </div>
      {proposed && mode !== 'chat' && <details className="plan-goal">
        <summary><Icon name="bolt" size={15}/>{tr('Run as a continuous goal')}<Icon name="chevron" size={13}/></summary>
        <p>{tr('Continue across turns until the plan finishes or you stop it.')}</p>
        <Btn size="sm" icon="play" disabled={busy || streaming} onClick={goal}>{tr("Start as goal")}</Btn>
      </details>}
    </div>
  </section>;
}

export function PlanPanel({ chatId }: { chatId: string | null | undefined }) {
  const plan = usePlanQuiet(chatId);
  const streaming = useStore(s => s.activeSession === chatId && s.streaming);
  if (!chatId || !plan) return <aside className="ts-panel plan-panel" id="plan-content" aria-label={tr("Plan")}><p className="ts-empty">{tr("There is no plan in this chat.")}</p></aside>;
  return <aside className="ts-panel plan-panel" id="plan-content" aria-label={tr("Plan")}>
    <div className="plan__head"><b>{tr(plan.state === 'paused' ? 'Paused' : 'Plan')}</b><span>{planCount(plan)}</span></div>
    {plan.title ? <p className="plan__goal">{plan.title}</p> : null}
    <PlanSteps plan={plan} active={plan.state === 'running' && streaming}/>
    {plan.state === 'paused' && <ResumePlan chatId={chatId} plan={plan}/>}
  </aside>;
}

type TakeBack = (chatId: string, text: string) => void;

function QueuedRow({ chatId, item, when, onTakeBack }: {
  chatId: string; item: QueuedMessage; when: string; onTakeBack?: TakeBack;
}) {
  const [busy, setBusy] = useState(false);
  const remove = async (restore: boolean) => {
    if (busy) return;
    setBusy(true);
    try {
      await cancelQueued(chatId, item.id);
      if (restore) onTakeBack?.(chatId, item.text);
      forgetWaitingInput(chatId, item.id);
    } catch (e) { void loadQueue(chatId); pushToast('error', tr('The message was not cancelled'), problemText(e)); }
    finally { setBusy(false); }
  };
  return <div className="queued">
    <div className="queued__bubble">{item.text}</div>
    <div className="queued__line"><span>{when}</span>
      {onTakeBack && <button className="queued-edit" type="button" disabled={busy} onClick={() => void remove(true)}>{tr('Take back')}</button>}
      <IconBtn name="x" title={tr('Cancel this message')} disabled={busy} onClick={() => void remove(false)} size={14}/>
    </div>
  </div>;
}

export function QueuedMessages({ chatId, onTakeBack }: { chatId: string | null | undefined; onTakeBack?: TakeBack }) {
  const items = useQueue(chatId), plan = usePlanQuiet(chatId);
  if (!chatId || !items.length) return null;
  return <>{items.map((item, i) => {
    const when = queuedWhen(item, i, plan);
    return <QueuedRow key={chatId + '/' + item.id} chatId={chatId} item={item} when={tr(when.id, when.args)} onTakeBack={onTakeBack}/>;
  })}</>;
}
