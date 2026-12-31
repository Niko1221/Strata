import '../styles/task-editor.css';
import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import { api, ApiError } from '../lib/client';
import { boardSource, refreshTasks } from '../lib/board-source';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { useSettingsDraft } from '../lib/settings-drafts';
import { useNative } from '../lib/native';
import { useTaskSnapshot } from '../lib/use-board';
import { permissionLabel, scheduleText, when } from '../lib/task-outcome';
import {
  confirmedCreation, matchesTaskFields, needsTaskAccessReview, newTaskRequestId, taskExtendedFrequencies, taskFields, taskPath, taskPromptLimit, taskSuggestion, taskTitleLimit, validTaskTime,
  type Task, type TaskFields, type TaskSuggestion,
} from '../lib/tasks';
import { Btn, Dialog, ErrorNotice, Icon, Select } from './ui';

const frequencies: Record<string, string> = { hourly: 'Every hour', daily: 'Every day', weekdays: 'Weekdays', weekly: 'Every week', monthly: 'Every month', once: 'Once' };
const handoffOptions: { key: 'lastLine' | 'files' | 'memory'; label: string }[] = [
  { key: 'lastLine', label: 'Summary line' },
  { key: 'files', label: 'Created files' },
  { key: 'memory', label: 'Save to memory' },
];
const alertOptions: { value: 'toast' | 'os' | 'banner' | 'none'; label: string }[] = [
  { value: 'toast', label: 'Toast' },
  { value: 'os', label: 'OS notification' },
  { value: 'banner', label: 'Banner' },
  { value: 'none', label: 'Silent' },
];
const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const permissionHints = {
  plan: 'Summarize or inspect. No changes allowed.',
  manual: 'If a change needs permission, the run ends. You can continue in a new chat.',
  bypass: 'Run tools and edit files without asking. Applies to every run, including Run once.',
};
const runningMessage = 'This task is running. Your draft is here. Save again when the run finishes.';
const message = (error: unknown) => error instanceof Error ? error.message : String(error);

function onShortcut(event: KeyboardEvent, action: () => void) {
  if (event.key === 'Enter' && (event.metaKey || event.ctrlKey) && !event.nativeEvent.isComposing && !event.defaultPrevented) {
    event.preventDefault();
    if (!event.repeat) action();
  }
}

/** Keep generated data separate from the form until the person accepts the preview. */
function DraftDialog({ editor, description, onDescribe, onClose, onUse }: {
  editor: TaskFields;
  description: string;
  onDescribe: (value: string) => void;
  onClose: () => void;
  onUse: (draft: TaskSuggestion) => void;
}) {
  const ime = useImeKeys();
  const [preview, setPreview] = useState<TaskSuggestion | null>(null);
  const [demo, setDemo] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const review = useRef<HTMLDivElement>(null);

  useEffect(() => { if (preview) review.current?.focus(); }, [preview]);

  async function suggest() {
    if (pending || !description.trim()) return;
    setPending(true);
    setError('');
    try {
      const result = await api.post<{ draft: unknown; demo?: boolean }>('/api/tasks/draft', {
        description: description.trim(), timeZone: editor.timeZone,
      });
      const draft = taskSuggestion(result?.draft);
      if (!draft) throw new Error(tr('The model did not return a usable draft. Try again or set up manually.'));
      setDemo(!!result.demo);
      setPreview(draft);
    } catch (e) {
      setError(message(e));
    } finally {
      setPending(false);
    }
  }

  return <Dialog open className="task-editor" title={tr(preview ? 'Review draft' : 'Draft with AI')} onClose={onClose} actions={<>
    <Btn onClick={onClose}>{tr(preview ? 'Keep my draft' : 'Write manually')}</Btn>
    {preview
      ? <Btn variant="primary" icon="check" onClick={() => onUse(preview)}>{tr('Use draft')}</Btn>
      : <Btn variant="primary" icon="thinking" disabled={pending || !description.trim()} aria-busy={pending}
          onClick={() => void suggest()}>{tr(pending ? 'Drafting…' : 'Suggest a task')}</Btn>}
  </>}>
    {preview ? <div className="task-editor-panel" ref={review} tabIndex={-1}>
      {demo && <span className="muted">{tr('Example suggestion.')}</span>}
      <strong dir="auto">{preview.title}</strong>
      <p dir="auto" className="task-editor__draft">{preview.prompt}</p>
      <strong className="task-editor__line"><Icon name="clock" size={16}/>{scheduleText({ ...editor, ...preview })} · <bdi>{editor.timeZone}</bdi></strong>
      <p className="muted">{tr('This draft changes only the name, instructions and timing.')}</p>
    </div> : <div className="task-editor-panel">
      <label className="input-field">
        <span>{tr('What would you like Strata to do?')}</span>
        <textarea className="st-input" name="description" data-initial-focus maxLength={taskPromptLimit} readOnly={pending}
          value={description} placeholder={tr('Help me practise Spanish every morning…')}
          {...ime.events} onKeyDown={e => { if (!ime.owns(e)) onShortcut(e, () => void suggest()); }}
          onChange={e => { onDescribe(e.target.value); setError(''); }}/>
      </label>
      <p className="muted" role="status">{tr(pending ? 'Drafting…' : 'Your own instructions stay in place until you use the draft.')}</p>
      {error && <ErrorNotice message={error} onRetry={() => void suggest()}/>}
    </div>}
  </Dialog>;
}

/** The host schedules real minutes across daylight-saving changes. Never guess a date locally. */
function NextRun({ query, timeZone }: { query: string; timeZone: string }) {
  const [attempt, setAttempt] = useState(0);
  const [next, setNext] = useState<string | null>(null);
  const retry = () => setAttempt(n => n + 1);
  useEffect(() => {
    const controller = new AbortController();
    setNext(null);
    const timer = window.setTimeout(async () => {
      try {
        const { nextRunAt } = await api.get<{ nextRunAt: string }>(`/api/tasks/next?${query}`,
          AbortSignal.any([controller.signal, AbortSignal.timeout(12000)]));
        if (!controller.signal.aborted) {
          setNext(when(nextRunAt, timeZone));
          const delay = Date.parse(nextRunAt) - Date.now();
          if (delay > 0) refresh = window.setTimeout(retry, delay + 1000);
        }
      } catch {
        if (!controller.signal.aborted) setNext('');
      }
    }, 180);
    let refresh: number | undefined;
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      window.clearTimeout(refresh);
    };
  }, [query, timeZone, attempt]);

  return <p role="status">
    {next ? tr('Next run · {0}', [next]) : tr(next === null ? 'Calculating the next run…' : 'Couldn’t preview the next run.')}
    {' · '}<bdi>{timeZone}</bdi>
    {next === '' && <button className="text-action" type="button" onClick={retry}>{tr('Try again')}</button>}
  </p>;
}

function Schedule({ editor, change, disabled, showErrors, allTasks, currentTaskId, modelOptions }: {
  editor: TaskFields;
  change: (fields: Partial<TaskFields>) => void;
  disabled: boolean;
  showErrors: boolean;
  allTasks: Task[];
  currentTaskId?: string;
  modelOptions: { value: string; label: string }[];
}) {
  const id = useId();
  const { frequency, weekday, at, timeZone, enabled } = editor;
  const query = new URLSearchParams({
    frequency,
    weekday: String(weekday),
    at,
    timeZone,
    ...(frequency === 'monthly' ? { monthDay: String(editor.monthDay ?? 1) } : {}),
  }).toString();
  const invalidTime = !validTaskTime(at);
  const chainOptions = [
    { value: '', label: 'None (stop after this task)' },
    ...allTasks.filter(t => t.id && !t.archived && t.id !== currentTaskId).map(t => ({ value: t.id!, label: t.title })),
  ];
  const activeHandoff = editor.handoffKeys ?? ['lastLine', 'files'];
  function toggleHandoff(key: 'lastLine' | 'files' | 'memory', checked: boolean) {
    const next = checked ? [...new Set([...activeHandoff, key])] : activeHandoff.filter(k => k !== key);
    change({ handoffKeys: next });
  }
  return <>
    <strong className="task-editor__name" dir="auto">{editor.title}</strong>
    <div className="task-editor__repeat">
      <label className="task-editor__line">
        <input type="checkbox" name="enabled" aria-describedby={id + '-schedule-hint'} checked={enabled} disabled={disabled} onChange={e => change({ enabled: e.target.checked })}/>
        <strong>{tr('Run on schedule')}</strong>
      </label>
      <p className="muted" id={id + '-schedule-hint'}>{enabled
        ? tr('Missed runs are skipped unless catch-up is enabled below.')
        : tr('Save paused. Choose {0} when you’re ready.', [tr('Run once')])}</p>
    </div>
    {enabled && <>
      <div className="task-editor__timing">
        <div className="input-field">
          <span>{tr('Repeat')}</span>
          <Select ariaLabel={tr('Repeat task')} value={frequency} disabled={disabled}
            options={taskExtendedFrequencies.map(value => ({ value, label: frequencies[value] }))}
            onChange={frequency => change({ frequency, at: frequency === 'hourly' && invalidTime ? '09:00' : at })}/>
        </div>
        {frequency === 'weekly' && <div className="input-field">
          <span>{tr('Day')}</span>
          <Select ariaLabel={tr('Day of week')} value={String(weekday)} disabled={disabled}
            options={days.map((label, i) => ({ value: String(i), label }))} onChange={value => change({ weekday: Number(value) })}/>
        </div>}
        {frequency === 'monthly' && <label className="input-field">
          <span>{tr('Day of month')}</span>
          <input name="monthDay" className="st-input" type="number" min={1} max={28} disabled={disabled}
            value={editor.monthDay ?? 1} onChange={e => change({ monthDay: Math.max(1, Math.min(28, Number(e.target.value) || 1)) })}/>
        </label>}
        {frequency === 'hourly'
          ? <p className="task-editor__hourly muted">{tr('On the hour')}</p>
          : <label className="input-field">
              <span>{tr('Time')}</span>
              <input name="at" className="st-input" type="time" required value={at} disabled={disabled}
                aria-invalid={showErrors && invalidTime} aria-describedby={showErrors && invalidTime ? id + '-time' : undefined}
                onChange={e => change({ at: e.target.value })}/>
              {showErrors && invalidTime && <small className="field-problem" id={id + '-time'}>{tr('Choose a valid time.')}</small>}
            </label>}
      </div>
      <div className="task-editor__next">
        <bdi>{timeZone}</bdi>
        {!invalidTime && <NextRun key={query} query={query} timeZone={timeZone}/>}
      </div>
    </>}
    <div role="radiogroup" aria-labelledby={id + '-access'}>
      <strong id={id + '-access'} className="task-editor__line"><Icon name="shield" size={17}/>{tr('What this task may do')}</strong>
      <div className="task-editor__permissions">
        {(['plan', 'manual', 'bypass'] as const).map(mode => <label key={mode} data-mode={mode}>
          <input type="radio" name="mode" value={mode} checked={editor.mode === mode} disabled={disabled}
            aria-labelledby={id + mode} aria-describedby={id + mode + '-hint'} onChange={() => change({ mode })}/>
          <span>
            <strong id={id + mode}>{permissionLabel(mode)}</strong>
            <small id={id + mode + '-hint'}>{tr(permissionHints[mode])}</small>
          </span>
        </label>)}
      </div>
    </div>
    <details className="disclosure">
      <summary>{tr('Cycle, model & alerts (optional)')}</summary>
      <div className="stack stack--sm">
        <div className="input-field">
          <span>{tr('Model profile')}</span>
          <Select ariaLabel={tr('Model profile')} value={editor.modelProfileId ?? ''} disabled={disabled}
            options={modelOptions} onChange={value => change({ modelProfileId: value || null })}/>
        </div>
        <div className="input-field">
          <span>{tr('Chain next task')}</span>
          <Select ariaLabel={tr('Chain next task')} value={editor.nextTaskId ?? ''} disabled={disabled}
            options={chainOptions} onChange={value => change({ nextTaskId: value || null })}/>
        </div>
        {editor.nextTaskId && <>
          <div className="stack stack--xs">
            <span className="small muted">{tr('Handoff context')}</span>
            <div className="row" style={{ flexWrap: 'wrap', gap: '12px' }}>
              {handoffOptions.map(opt => <label key={opt.key} className="task-editor__line">
                <input type="checkbox" disabled={disabled} checked={activeHandoff.includes(opt.key)}
                  onChange={e => toggleHandoff(opt.key, e.target.checked)}/>
                <span>{tr(opt.label)}</span>
              </label>)}
            </div>
          </div>
          <label className="input-field">
            <span>{tr('Max chain hops')}</span>
            <input name="maxHops" className="st-input" type="number" min={1} max={12} disabled={disabled}
              value={editor.maxHops ?? 6} onChange={e => change({ maxHops: Math.max(1, Math.min(12, Number(e.target.value) || 6)) })}/>
          </label>
        </>}
        <label className="task-editor__line">
          <input type="checkbox" name="catchUpMissed" disabled={disabled} checked={Boolean(editor.catchUpMissed)}
            onChange={e => change({ catchUpMissed: e.target.checked })}/>
          <span>{tr('Run once on startup if missed while Strata was closed')}</span>
        </label>
        <div className="input-field">
          <span>{tr('Alert mode')}</span>
          <Select ariaLabel={tr('Alert mode')} value={editor.alertMode ?? 'toast'} disabled={disabled}
            options={alertOptions} onChange={value => change({ alertMode: value as TaskFields['alertMode'] })}/>
        </div>
      </div>
    </details>
  </>;
}

export function TaskEditor({ task, onClose, onSaved, canRun }: {
  task: Task;
  onClose: () => void;
  onSaved: (task: Task) => void;
  canRun: boolean;
}) {
  const id = useId();
  const ime = useImeKeys();
  const [original] = useState(() => taskFields(task));
  const [createRequestId] = useState(newTaskRequestId);
  const [editor, setEditor] = useState(original);
  // A paused task still needs valid timing in storage. Keep an incomplete
  // edit in the form for re-enabling, and fall back only when committing.
  const lastTime = useRef(validTaskTime(original.at) ? original.at : '09:00');
  const [step, setStep] = useState<0 | 1>(0);
  const [modal, setModal] = useState<'ai' | 'access' | null>(null);
  const [description, setDescription] = useState('');
  const [showErrors, setShowErrors] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const body = useRef<HTMLDivElement>(null);
  const { tasks, error: loadError } = useTaskSnapshot();
  const native = useNative();
  const modelOptions = (() => {
    const opts: { value: string; label: string }[] = [{ value: '', label: 'Current loaded model' }];
    const seen = new Set<string>(['']);
    for (const inst of native?.instances ?? []) {
      const val = inst.apiModelId || inst.model || inst.id;
      if (val && !seen.has(val)) {
        seen.add(val);
        opts.push({ value: val, label: `${inst.label || val} (running)` });
      }
    }
    for (const m of native?.installed?.models ?? []) {
      const val = m.model;
      if (val && !seen.has(val)) {
        seen.add(val);
        opts.push({ value: val, label: m.display_name || m.model_name || val });
      }
    }
    return opts;
  })();
  const running = !!task.id && !loadError && tasks.find(t => t.id === task.id)?.status === 'running';
  const invalidTitle = !editor.title.trim() || editor.title.length > taskTitleLimit;
  const invalidPrompt = !editor.prompt.trim() || editor.prompt.length > taskPromptLimit;
  const toSchedule = !step && !task.id;

  function change(fields: Partial<TaskFields>) {
    if (fields.at && validTaskTime(fields.at)) lastTime.current = fields.at;
    setEditor(previous => ({ ...previous, ...fields }));
    setError('');
  }

  const fieldEqual = (k: keyof TaskFields) => {
    const a = editor[k];
    const b = original[k];
    if (Array.isArray(a) || Array.isArray(b)) return JSON.stringify(a) === JSON.stringify(b);
    return (a ?? null) === (b ?? null);
  };
  const dirty = !!description.trim() || ([...new Set([...Object.keys(original), ...Object.keys(editor)])] as (keyof TaskFields)[]).some(key => !fieldEqual(key));
  const leave = useSettingsDraft(dirty, saving, !!error);
  const cancel = () => leave(onClose);

  function go(next: 0 | 1, focus = next ? '[name="enabled"]' : '[name="title"]') {
    setStep(next);
    requestAnimationFrame(() => {
      const scroller = body.current?.closest('.dialog-body');
      if (scroller) scroller.scrollTop = 0;
      body.current?.querySelector<HTMLElement>(focus)?.focus();
    });
  }

  function validInstructions() {
    if (!invalidTitle && !invalidPrompt) return true;
    setShowErrors(true);
    go(0, invalidTitle ? '[name="title"]' : '[name="prompt"]');
    return false;
  }

  function selectStep(next: 0 | 1, keyboard = false) {
    if (!next || validInstructions()) go(next, keyboard ? '[aria-selected="true"]' : undefined);
  }

  async function submit(confirmed = false) {
    if (saving || !validInstructions()) return;
    if (toSchedule) return go(1);
    if (running) return;
    if (editor.enabled && !validTaskTime(editor.at)) {
      setShowErrors(true);
      return go(1, '[name="at"]');
    }
    const nextTarget = editor.nextTaskId ? tasks.find(t => t.id === editor.nextTaskId && !t.archived) : undefined;
    const chainHasBypass = nextTarget?.mode === 'bypass' && editor.nextTaskId !== original.nextTaskId;
    if (!confirmed && (needsTaskAccessReview(original, editor) || chainHasBypass)) return setModal('access');
    setModal(null);
    setError('');
    setSaving(true);
    const fields: TaskFields = { ...editor, title: editor.title.trim(), prompt: editor.prompt.trim(),
      at: validTaskTime(editor.at) ? editor.at : lastTime.current };
    if (!task.id) {
      if (fields.modelProfileId === null) delete fields.modelProfileId;
      if (fields.nextTaskId === null) delete fields.nextTaskId;
    }
    let saved: Task;
    try {
      saved = task.id ? await api.patch<Task>(taskPath(task, 'edit'), fields)
        : await api.post<Task>('/api/tasks', { ...fields, createRequestId }, AbortSignal.timeout?.(15_000));
      if (!matchesTaskFields(saved, fields) || (task.id ? saved.id !== task.id :
          saved.createRequestId !== undefined && saved.createRequestId !== createRequestId)) {
        throw new Error(tr('Strata couldn’t confirm the change. Check whether it was saved before trying again.'));
      }
    } catch (e) {
      // The write may have succeeded even though its response never arrived.
      if (!task.id && !(e instanceof ApiError && e.status >= 400 && e.status < 500)) {
        await refreshTasks();
        const snapshot = boardSource.getSnapshot();
        const committed = !snapshot.error && confirmedCreation(snapshot.tasks, createRequestId, fields);
        if (committed) return onSaved(committed);
      }
      const reason = message(e);
      setError(reason === 'Stop the current run before editing.' ? tr(runningMessage) : reason);
      setSaving(false);
      requestAnimationFrame(() => body.current?.querySelector<HTMLElement>('.task-editor__error')?.focus());
      return;
    }
    onSaved(saved);
  }

  return <>
    <Dialog open className="task-editor" title={tr(task.id ? 'Edit task' : 'New task')} onClose={cancel} actions={<>
      <Btn disabled={saving} onClick={() => step ? go(0) : cancel()}>{tr(step ? 'Back' : 'Cancel')}</Btn>
      {toSchedule
        ? <Btn variant="primary" onClick={() => selectStep(1)}>{tr('Choose schedule')}<Icon name="chevron" className="wizard-next" size={14}/></Btn>
        : <Btn variant="primary" icon="check" disabled={saving || running} aria-busy={saving} onClick={() => void submit()}>
            {tr(saving ? 'Saving…' : task.id ? 'Save changes' : editor.enabled ? 'Create and schedule' : 'Save paused')}
          </Btn>}
    </>}>
      <div ref={body} onKeyDown={event => { if (!ime.owns(event)) onShortcut(event, () => void submit()); }}>
        <div className="st-tabs task-editor-steps" role="tablist" aria-label={tr('Task setup steps')}>
          {([0, 1] as const).map(index => <button key={index} type="button" className="st-tab" role="tab"
            id={id + '-tab-' + index} aria-selected={step === index} aria-controls={id + '-panel-' + index}
            tabIndex={step === index ? 0 : -1} disabled={saving}
            onClick={() => selectStep(index)}
            onKeyDown={e => {
              if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
              e.preventDefault();
              selectStep(e.key === 'Home' ? 0 : e.key === 'End' ? 1 : step ? 0 : 1, true);
            }}>
            <Icon name={index ? 'clock' : 'pencil'} size={16}/>{tr(index ? 'Schedule' : 'Instructions')}
          </button>)}
        </div>

        <div className="task-editor-panel" role="tabpanel" hidden={step !== 0} id={id + '-panel-0'} aria-labelledby={id + '-tab-0'}>
          <label className="input-field">
            <span className="task-editor__label">
              <span id={id + '-name'}>{tr('Name')}</span>
              <small id={id + '-name-note'} className={showErrors && invalidTitle ? 'field-problem' : 'muted'}>
                {showErrors && invalidTitle ? tr('Use a task name of 1–120 characters.') : `${editor.title.length} / ${taskTitleLimit}`}
              </small>
            </span>
            <input {...ime.events} name="title" className="st-input" data-initial-focus required maxLength={taskTitleLimit} disabled={saving}
              aria-labelledby={id + '-name'} aria-describedby={id + '-name-note'} aria-invalid={showErrors && invalidTitle}
              placeholder={tr('Weekly summary')} value={editor.title} onChange={e => change({ title: e.target.value })}
              onKeyDown={e => {
                if (ime.owns(e)) { e.stopPropagation(); return; }
                if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey) {
                  e.preventDefault();
                  body.current?.querySelector('textarea')?.focus();
                }
              }}/>
          </label>
          <label className="input-field">
            <span className="task-editor__label">
              <span id={id + '-instructions'}>{tr('Instructions')}</span>
              <small id={id + '-prompt-note'} className={showErrors && invalidPrompt ? 'field-problem' : 'muted'}>
                {showErrors && invalidPrompt ? tr('Use instructions of 1–12,000 characters.') : `${editor.prompt.length} / ${taskPromptLimit}`}
              </small>
            </span>
            <textarea {...ime.events} name="prompt" className="st-input" rows={6} required maxLength={taskPromptLimit} disabled={saving}
              aria-labelledby={id + '-instructions'} aria-describedby={id + '-prompt-note ' + id + '-source'} aria-invalid={showErrors && invalidPrompt}
              placeholder={tr('Summarize these project notes and list any open questions.')}
              value={editor.prompt} onChange={e => change({ prompt: e.target.value })}/>
          </label>
          <p className="muted" id={id + '-source'}>{tr('Paste the text here or name the exact source, like notes/week.md. Chat attachments aren’t included.')}</p>
          {task.id ? <button className="task-editor__summary" type="button" disabled={saving} onClick={() => selectStep(1)}>
            <span>
              <strong>{!editor.enabled && <>{tr('Paused')} · </>}{scheduleText(validTaskTime(editor.at) ? editor : { ...editor, at: lastTime.current })}</strong>
              <small>{permissionLabel(editor.mode)} · <bdi>{editor.timeZone}</bdi></small>
            </span>
            <span className="task-editor__line">{tr('Review schedule')}<Icon name="chevron" className="wizard-next" size={14}/></span>
          </button> : canRun
            ? <Btn block icon="thinking" onClick={() => setModal('ai')}>{tr('Draft with AI')}</Btn>
            : <p className="muted">{tr('Load a model to draft with AI.')}</p>}
        </div>

        <div className="task-editor-panel" role="tabpanel" hidden={step !== 1} id={id + '-panel-1'} aria-labelledby={id + '-tab-1'}>
          {step === 1 && <Schedule editor={editor} change={change} disabled={saving} showErrors={showErrors} allTasks={tasks} currentTaskId={task.id} modelOptions={modelOptions}/>}
        </div>
        {running && <p className="task-editor__running" role="status">{tr(runningMessage)}</p>}
        {error && !running && <div tabIndex={-1} className="task-editor__error">
          <ErrorNotice message={error} onRetry={() => void submit()}/>
        </div>}
      </div>
    </Dialog>

    {modal === 'ai' && <DraftDialog editor={editor} description={description} onDescribe={setDescription}
      onClose={() => setModal(null)} onUse={draft => { change(draft); setModal(null); go(0); }}/>}
    {modal === 'access' && <Dialog open compact className="task-editor-confirm"
      title={tr(original.mode === 'bypass' ? 'Keep automatic changes?' : 'Allow automatic changes?')}
      onClose={() => setModal(null)} actions={<>
        <Btn data-initial-focus onClick={() => { setModal(null); go(1, 'input[type="radio"]:checked'); }}>{tr('Review permissions')}</Btn>
        <Btn variant="primary" icon="shield" disabled={running} onClick={() => void submit(true)}>{tr('Allow and save')}</Btn>
      </>}>
      <div className="task-editor-panel">
        <strong dir="auto">{editor.title}</strong>
        <p>{tr('This task can run tools and edit files without asking. This applies to every run, including Run once.')}</p>
        <p className="muted">{editor.enabled ? <>{scheduleText(editor)} · <bdi>{editor.timeZone}</bdi></> : tr('Paused')}</p>
        {running && <p role="status">{tr(runningMessage)}</p>}
      </div>
    </Dialog>}
  </>;
}
