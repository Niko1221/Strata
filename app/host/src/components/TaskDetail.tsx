import { useEffect, useState } from 'react';
import { tr } from '../lib/i18n';
import { formatTurnElapsed } from '../lib/live-status';
import { splitTaskOutput } from '../lib/task-handover';
import {
  blockedReason, hasTaskResult, outcomeLabel, permissionLabel, scheduleText, stoppedLine,
  taskAnswer, taskFiles, taskOutcome, when, type TaskOutcome,
} from '../lib/task-outcome';
import { taskTimeoutLabel, type Task } from '../lib/tasks';
import { CopyBtn } from './CopyBtn';
import { Markdown } from './Markdown';
import { Icon, type IconName } from './ui';
import '../styles/task-detail.css';

export { scheduleText, when };

const icons: Record<TaskOutcome, IconName> = {
  never: 'clock', running: 'activity', done: 'check', blocked: 'shield',
  error: 'error', stopped: 'stop', interrupted: 'warning',
};

/** Only the visible running task needs a seconds clock, outside the live region. */
function Elapsed({ started }: { started: number }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const clock = setInterval(() => { if (!document.hidden) setNow(Date.now()); }, 1000);
    return () => clearInterval(clock);
  }, []);
  return <span>{formatTurnElapsed(started, now)}</span>;
}

function RunNote({ task, outcome }: { task: Task; outcome: TaskOutcome }) {
  if (outcome === 'blocked') {
    const operation = hasTaskResult(task) && blockedReason(task.attention);
    return <aside className="task-detail__note">
      {operation && <strong dir="auto">{operation}</strong>}
      <p>{tr('Strata denied this operation because it needed permission. There’s no pending request to approve.')}</p>
    </aside>;
  }
  if (outcome === 'error') {
    const reason = task.error?.trim();
    return <aside className="task-detail__note">
      {reason && reason.length <= 220 && !reason.includes('\n')
        ? <p dir="auto">{tr(reason)}</p>
        : <p>{tr('The task couldn’t finish. Check Details before trying again.')}</p>}
    </aside>;
  }
  if (outcome === 'stopped') return <p>{tr('Stopping this run leaves any changes it already made in place.')}</p>;
  if (outcome === 'interrupted') return <p>{tr('This run ended unexpectedly. Check for changes before running it again.')}</p>;
  if (outcome === 'never') return <p>{tr('Run this task to see its first result here.')}</p>;
  return null;
}

/** The saved settings can change after a run. Keep them separate from the
 * permission and model recorded by the host for the attempt itself. */
export function TaskDetail({ task }: { task: Task }) {
  const outcome = taskOutcome(task);
  const started = Date.parse(task.lastRunAt ?? '');
  const ended = Date.parse(task.finishedAt ?? '');
  const zone = task.timeZone || Intl.DateTimeFormat().resolvedOptions().timeZone;
  const start = outcome !== 'never' && when(task.lastRunAt, zone);
  const end = outcome !== 'never' && outcome !== 'running' && !(ended < started) && when(task.finishedAt, zone);
  const next = when(task.nextRunAt, zone);
  const active = task.enabled && !task.archived;
  const files = taskFiles(task);
  const { found, did } = splitTaskOutput(taskAnswer(task), task.attention);
  const error = (outcome === 'error' || outcome === 'interrupted') && task.error;
  const answerLabel = outcome === 'blocked' ? tr('Partial result') : tr('Result');

  return <div className="task-detail" data-outcome={outcome}>
    <div className="task-detail__state">
      <span className="task-detail__badge" role="status" aria-atomic="true">
        <Icon name={icons[outcome]} size={15}/>{outcomeLabel(task)}
        {hasTaskResult(task) && task.demo && tr(' · Example')}
      </span>
      {outcome === 'running' && Number.isFinite(started)
        ? <Elapsed started={started}/>
        : (end || start) && <span>{end || tr('Started {0}', [start])} · <bdi>{zone}</bdi></span>}
    </div>

    <RunNote task={task} outcome={outcome}/>
    {stoppedLine(task) && <p dir="auto">{stoppedLine(task)}</p>}
    {found ? <section className="task-detail__result">
      <header><h3>{answerLabel}</h3>
        <CopyBtn text={found} label={answerLabel} title={tr('Copy result for {0}', [task.title])} size={17}/>
      </header>
      <div className="task-answer" dir="auto"><Markdown text={found}/></div>
    </section> : outcome === 'done' && <p>{tr('No answer was recorded for this run.')}</p>}

    <section className="task-detail__settings" aria-label={tr('Schedule')}>
      <Icon name="clock" size={17}/>
      <div>
        <strong>{scheduleText(task)}</strong>
        <p>{!active ? tr('Paused') : next ? tr('Next run · {0}', [next]) : tr('Next run unavailable')} · <bdi>{zone}</bdi></p>
      </div>
      <Icon name="shield" size={17}/><span>{permissionLabel(task.mode)}</span>
    </section>

    <div className="task-detail__more">
      <details className="st-collapse">
        <summary><Icon name="chevron" size={15}/>{tr('Instructions')}</summary>
        <p dir="auto">{task.prompt}</p>
      </details>
      <details className="st-collapse">
        <summary><Icon name="chevron" size={15}/>{tr('Details')}
          {files.length > 0 && <span className="task-detail__count">
            <Icon name="file" size={15}/><span className="sr-only">{tr('Recorded files')}</span>{files.length}
          </span>}
        </summary>
        <dl>
          {task.id && <><dt>{tr('Task ID')}</dt><dd><bdi>{task.id}</bdi></dd></>}
          <dt>{tr('Run limit')}</dt><dd>{tr(taskTimeoutLabel(task.timeoutMs))}</dd>
          {start && <><dt>{tr('Started')}</dt><dd>{start} · <bdi>{zone}</bdi></dd></>}
          {end && <><dt>{tr('Ended')}</dt><dd>{end} · <bdi>{zone}</bdi></dd></>}
          {outcome !== 'never' && <>
            <dt>{tr('Run permissions')}</dt><dd>{task.lastMode ? permissionLabel(task.lastMode) : tr('Not recorded')}</dd>
            <dt>{tr('Model')}</dt><dd><bdi>{task.modelLabel || tr('Not recorded')}</bdi></dd>
          </>}
        </dl>
        {error && <><h4>{tr('Original error')}</h4><pre dir="auto">{error}</pre></>}
        {files.length > 0 && <>
          <h4>{tr('Recorded files')}</h4>
          <ul className="task-detail__files">{files.map(f => <li key={f.path}>
            <Icon name="file" size={16}/><bdi dir="ltr">{f.path}</bdi>
            <CopyBtn text={f.path} label={tr('File path')} title={tr('Copy path for {0}', [f.name || f.path])} size={16}/>
          </li>)}</ul>
        </>}
        {did.length > 0 && <>
          <h4>{tr('What it did')}</h4>
          <ul>{did.map((step, i) => <li key={i} dir="auto">{step}</li>)}</ul>
        </>}
      </details>
    </div>
  </div>;
}
