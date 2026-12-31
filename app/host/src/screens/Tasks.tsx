import '../styles/board.css';
import '../styles/tasks.css';
import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { useLocation, navigate } from '../lib/router';
import { SettingsDraftBoundary } from '../lib/settings-drafts';
import { Btn, Dialog, Icon, Select, Seg, ErrorNotice, StateMark, type IconName } from '../components/ui';
import { ListLoading, SearchField, useListWindow } from '../components/ListTools';
import { cardTime, TaskBoard } from '../components/TaskBoard';
import { FloatingMenu } from '../components/FloatingMenu';
import { Popover } from '../components/Popover';
import { useNative } from '../lib/native';
import { chatInstance, instanceReady } from '../lib/no-model';
import { Screen } from '../components/layout';
import { api } from '../lib/client';
import { boardSource, refreshTasks } from '../lib/board-source';
import { useTaskSnapshot } from '../lib/use-board';
import {
  continueChatInNewChat,
  continueTaskInNewChat,
  ensureFullChat,
  go,
  pushToast,
  selectSession,
  useStore,
} from '../lib/store';
import { blankTask as blank, taskPath, taskReviewCurrent, type Task } from '../lib/tasks';
import { chatHandoverMessage, taskHandoverMessage } from '../lib/task-handover';
import { outcomeLabel, scheduleText, taskOutcome, when, type TaskOutcome } from '../lib/task-outcome';
import { TaskEditor } from '../components/TaskEditor';
import { TaskDetail } from '../components/TaskDetail';

type View = 'board' | 'schedule';
type Operation = 'run' | 'stop' | 'pause' | 'resume' | 'remove' | 'dismiss';
type Confirmation = { kind: 'remove' | 'run' | 'resume'; task: Task } | { kind: 'chat'; message: string; send: () => void };
type Menu = { id: string; anchor: HTMLElement };
const icons: Record<TaskOutcome, IconName> = {
  blocked: 'shield',
  never: 'clock',
  running: 'activity',
  done: 'check',
  error: 'error',
  stopped: 'stop',
  interrupted: 'warning',
};

// Only remember a return trip to a conversation. Detail URLs keep the list mounted.
let returnToBoard: { id: string; query: string; scroll: number } | undefined;

function TasksInfoPopover({ label, text }: { label: string; text: string }) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  return (
    <span className="tasks-board-info">
      <button
        className="tasks-board-info__btn"
        type="button"
        aria-label={label}
        aria-haspopup="dialog"
        aria-expanded={!!anchor}
        onClick={e => setAnchor(anchor ? null : e.currentTarget)}
      >
        <Icon name="info" size={16} />
      </button>
      {anchor && (
        <Popover title={label} anchor={anchor} onClose={() => setAnchor(null)}>
          <p className="small">{text}</p>
        </Popover>
      )}
    </span>
  );
}

function RunAction({
  task,
  canRun,
  operation,
  onRun,
  primary,
}: {
  task: Task;
  canRun: boolean;
  operation?: Operation;
  onRun: (task: Task) => void;
  primary?: boolean;
}) {
  const outcome = taskOutcome(task);
  const running = outcome === 'running';
  const load = !running && !canRun;
  const retry = task.enabled && (outcome === 'error' || outcome === 'interrupted');
  const label =
    operation === 'stop'
      ? tr('Stopping…')
      : operation === 'run'
        ? tr('Starting…')
        : running
          ? tr('Stop')
          : load
            ? tr('Load model')
            : !task.enabled
              ? tr('Run once')
              : retry
                ? tr('Retry')
                : tr('Run now');
  return (
    <Btn
      variant={primary ? 'primary' : 'secondary'}
      size={primary ? 'md' : 'sm'}
      className="task-run"
      disabled={!!operation || (!!task.archived && !running)}
      aria-label={tr('{0} · {1}', [label, task.title])}
      title={running ? tr('Stop this run') : !task.enabled && !load ? tr('Run once and keep the schedule paused') : label}
      icon={running ? 'stop' : load ? 'models' : retry ? 'refresh' : 'bolt'}
      onClick={() => onRun(task)}
    >
      {label}
    </Btn>
  );
}

function LastAttempt({ task, open }: { task: Task; open: () => void }) {
  const outcome = taskOutcome(task);
  const at = Date.parse((outcome === 'running' ? task.lastRunAt : (task.finishedAt ?? task.lastRunAt)) ?? '');
  const duration = Number.isFinite(at)
    ? cardTime({ at, timeKind: outcome === 'running' ? 'started' : 'plain' }, Date.now())
    : '';
  if (outcome === 'never')
    return (
      <span className="task-attempt">
        <Icon name="clock" size={16} />
        {outcomeLabel(task)}
      </span>
    );
  return (
    <button
      type="button"
      className="task-attempt"
      data-outcome={outcome}
      onClick={open}
      aria-label={tr('{0} · {1}', [outcomeLabel(task), task.title])}
    >
      <span>
        <Icon name={icons[outcome]} size={16} />
        {outcomeLabel(task)}
      </span>
      {duration && <small>{duration}</small>}
    </button>
  );
}

const matches = (task: Task, filter: string) =>
  !filter || task.title.toLowerCase().includes(filter) || task.prompt.toLowerCase().includes(filter);
const nextTime = (task: Task) => (task.enabled && task.nextRunAt ? Date.parse(task.nextRunAt) : Infinity);
const moreLabel = (task: Task) => tr('More actions for {0}', [task.title]);

export function TasksScreen() {
  const location = useLocation();
  const library = useStore(s => s.library);
  // Tasks use the host's default local model. A stale default or another
  // instance being ready cannot authorize a run on that model.
  const nativeReady = useNative(n => {
    if (!n?.instances.length) return null;
    const selected = chatInstance(n);
    return !!selected && instanceReady(selected);
  });
  const loaded = library?.variants.find(v => v.id === library.loaded);
  const canRun = nativeReady ?? !!loaded;
  const { tasks, ready, error: loadError, pending: approvals, approvalError } = useTaskSnapshot();
  const view: View = location.query.get('view') === 'schedule' ? 'schedule' : 'board';
  const [query, setQuery] = useState(() => (view === 'board' ? (returnToBoard?.query ?? '') : ''));
  const [sort, setSort] = useState('next');
  const [editor, setEditor] = useState<Task | null>(null);
  const [confirmation, setConfirmation] = useState<Confirmation | null>(null);
  const [menu, setMenu] = useState<Menu | null>(null);
  const [reveal, setReveal] = useState<{ id: string; view: View }>();
  const inflight = useRef(new Map<string, Operation>());
  const stopping = useRef(new Map<string, Task['lastRunAt']>());
  const [operations, setOperations] = useState(new Map<string, Operation>());
  const [failure, setFailure] = useState<{ id: string; message: string; operation: Operation } | null>(null);
  const search = useRef<HTMLInputElement>(null);
  useEffect(() => {
    for (const [id, started] of stopping.current) {
      if (!loadError && tasks.some(t => t.id === id && t.status === 'running' && t.lastRunAt === started)) continue;
      stopping.current.delete(id);
      inflight.current.delete(id);
      setOperations(new Map(inflight.current));
    }
  }, [tasks, loadError, operations]);
  const pending = new Set(operations.keys());
  const currentTask = location.param ? tasks.find(t => t.id === location.param) : undefined;
  const managed = menu && tasks.find(t => t.id === menu.id);
  const target = confirmation && confirmation.kind !== 'chat' ? confirmation.task : undefined;
  const busy = !!target?.id && pending.has(target.id);
  const staleReview = !!target && !busy && (!!loadError ||
    !taskReviewCurrent(target, tasks.find(t => t.id === target.id)));
  const filter = query.trim().toLowerCase();
  const visible =
    view === 'schedule'
      ? tasks
          .filter(t => !t.archived && matches(t, filter))
          .sort((a, b) => (sort === 'next' ? nextTime(a) - nextTime(b) : 0) || a.title.localeCompare(b.title))
      : [];
  const list = useListWindow(view + sort + filter);
  const setView = (next: View, id?: string) => navigate('tasks', id, next === 'schedule' ? { view: 'schedule' } : undefined);
  const detail = (id: string) => setView(view, id);
  const clear = () => {
    setQuery('');
    search.current?.focus();
  };
  const open = (task: Task) => setEditor(task);
  const create = () => open(blank());
  function openExample() {
    open({
      ...blank(),
      frequency: 'weekly',
      title: tr('Weekly summary'),
      prompt: tr(
        'Summarize these sample project notes in three bullets. Name the open question.\n\n• The launch brief is ready.\n• Translations are in review.\n• Who will sign off on the final design?',
      ),
    });
  }
  const wantsNew = location.query.has('new');
  useEffect(() => {
    setEditor(wantsNew ? blank() : null);
  }, [wantsNew, location.param, view]);
  function closeEditor() {
    setEditor(null);
    if (wantsNew) setView(view, location.param ?? undefined);
  }
  async function saved(task: Task) {
    const isNew = !editor?.id;
    setEditor(null);
    if (isNew) setView('schedule');
    if (!matches(task, filter)) setQuery('');
    await refreshTasks();
    if (boardSource.getSnapshot().error) {
      pushToast('info', 'Saved. Refresh to see the update.');
      return;
    }
    if (task.id && (isNew || !currentTask)) setReveal({ id: task.id, view: isNew ? 'schedule' : view });
    pushToast('success', isNew ? (task.enabled ? 'Task scheduled' : 'Saved paused') : 'Changes saved', task.title);
  }
  useEffect(() => {
    if (!reveal || reveal.view !== view || currentTask || editor || confirmation) return;
    const index = visible.findIndex(t => t.id === reveal.id);
    if (index >= list.end) {
      list.reveal(index);
      return;
    }
    const frame = requestAnimationFrame(() => {
      const row = list.root.current?.querySelector<HTMLElement>(
        '[data-task-id="' + CSS.escape(reveal.id) + '"],[data-board-id="' + CSS.escape(reveal.id) + '"]',
      );
      const focus =
        row?.querySelector<HTMLElement>('button:enabled') ??
        list.root.current?.querySelector<HTMLElement>(':is(.board-empty,.tasks-empty) .st-btn--primary') ??
        search.current;
      focus?.focus({ preventScroll: true });
      (row ?? focus)?.scrollIntoView({ block: 'nearest' });
      setReveal(undefined);
    });
    return () => cancelAnimationFrame(frame);
  }, [reveal, view, editor, currentTask, confirmation, list.end, tasks]);
  function openChat(id: string) {
    returnToBoard = { id, query, scroll: list.root.current?.closest('.main__body')?.scrollTop ?? 0 };
    selectSession(id);
    go('chat', id);
  }
  useEffect(() => {
    const back = returnToBoard;
    if (!back || !ready || view !== 'board' || (!approvals && !approvalError)) return;
    returnToBoard = undefined;
    const body = list.root.current?.closest('.main__body');
    if (body) body.scrollTop = back.scroll;
    list.root.current
      ?.querySelector<HTMLElement>('[data-board-id="' + CSS.escape(back.id) + '"] button:enabled')
      ?.focus({ preventScroll: true });
  }, [ready, approvals, approvalError, view]);

  function manage(task: Task, anchor: HTMLElement) {
    if (task.id) setMenu(menu?.anchor === anchor ? null : { id: task.id, anchor });
  }
  function more(task: Task) {
    return (
      <button
        type="button"
        className="task-more"
        aria-haspopup="menu"
        aria-label={moreLabel(task)}
        aria-expanded={menu?.id === task.id}
        onClick={e => manage(task, e.currentTarget)}
      >
        <Icon name="ellipsis" size={19} />
      </button>
    );
  }
  async function handover(id: string) {
    const chat = await ensureFullChat(id);
    if (chat) {
      const message = chatHandoverMessage(chat);
      setConfirmation({ kind: 'chat', message, send: () => continueChatInNewChat(id, message) });
    }
  }
  function continueTask(task: Task) {
    const message = taskHandoverMessage(task);
    setConfirmation({ kind: 'chat', message, send: () => continueTaskInNewChat(task, message) });
  }
  function ask(task: Task, kind: 'remove' | 'resume' | 'run') {
    setFailure(null);
    setConfirmation({ kind, task });
  }
  function run(task: Task) {
    if (task.status === 'running') return void act(task, 'stop');
    if (!canRun) return go('models');
    if (task.mode === 'bypass') return ask(task, 'run');
    void act(task, 'run');
  }
  function toggle(task: Task) {
    if (!task.enabled && task.mode === 'bypass') return ask(task, 'resume');
    void act(task, task.enabled ? 'pause' : 'resume');
  }
  async function act(task: Task, operation: Operation) {
    const { id } = task;
    if (!id || inflight.current.has(id)) return;
    if (target?.id === id) {
      // The board can receive a new poll before React commits it.
      const current = boardSource.getSnapshot();
      if (current.error || !taskReviewCurrent(target, current.tasks.find(t => t.id === id))) return;
    }
    inflight.current.set(id, operation);
    setOperations(new Map(inflight.current));
    setFailure(prev => (prev?.id === id ? null : prev));
    const path = taskPath(task, operation === 'stop' || operation === 'run' ? operation : 'update');
    try {
      if (operation === 'remove') await api.del(path);
      else if (operation === 'stop' || operation === 'run') await api.post(path);
      else
        await api.patch(
          path,
          operation === 'dismiss' ? { ackedAt: new Date().toISOString() } : { enabled: operation === 'resume' },
        );
      setConfirmation(prev => (prev && prev.kind !== 'chat' && prev.task.id === id ? null : prev));
      if (operation === 'remove') {
        if (location.param === id) setView(view);
        const index = visible.findIndex(t => t.id === id);
        setReveal({ id: (visible[index + 1] ?? visible[index - 1])?.id ?? 'removed', view });
        pushToast('success', 'Task removed', task.title);
      } else if (operation === 'dismiss') {
        pushToast('success', 'Result dismissed', task.title);
      } else if (operation === 'pause' || operation === 'resume') {
        pushToast('success', operation === 'pause' ? 'Schedule paused' : 'Schedule resumed', task.title);
      } else if (operation === 'run' && !task.enabled) {
        pushToast('info', 'Running once. The schedule stays paused.', task.title);
      }
      await refreshTasks();
      // Stop signals the host, but the runner can take time to settle.
      if (
        operation === 'stop' &&
        boardSource.getSnapshot().tasks.some(t => t.id === id && t.status === 'running' && t.lastRunAt === task.lastRunAt)
      ) {
        stopping.current.set(id, task.lastRunAt);
      }
    } catch (error) {
      setFailure({ id, operation, message: error instanceof Error ? error.message : String(error) });
      void refreshTasks();
    } finally {
      if (!stopping.current.has(id)) inflight.current.delete(id);
      setOperations(new Map(inflight.current));
    }
  }
  function notice(task?: Task) {
    if (!failure || (task && task.id !== failure.id)) return null;
    const row = tasks.find(t => t.id === failure.id);
    const repeat =
      row && (failure.operation === 'pause' ? row.enabled : failure.operation === 'resume' ? !row.enabled : false);
    return (
      <ErrorNotice
        message={failure.message}
        onRetry={repeat ? () => toggle(row) : undefined}
        onDismiss={() => setFailure(null)}
      />
    );
  }
  function menuItems(task: Task) {
    const locked = task.status === 'running' || pending.has(task.id!) || !!task.archived;
    const item = (icon: IconName, label: string, choose: () => void, disabled = false) => (
      <button
        type="button"
        role="menuitem"
        className="menu__item"
        data-remove={icon === 'trash' || undefined}
        disabled={disabled}
        onClick={() => {
          setMenu(null);
          choose();
        }}
      >
        <Icon name={icon} size={17} />
        {label}
      </button>
    );
    return (
      <>
        {!currentTask && item('file', tr('View task'), () => detail(task.id!))}
        {item('pencil', tr('Edit'), () => open(task), locked)}
        {item(
          task.enabled ? 'pause' : 'play',
          task.enabled ? tr('Pause schedule') : tr('Resume schedule'),
          () => toggle(task),
          locked,
        )}
        {task.lastRunAt && !locked && (
          <>
            {!currentTask && item('chat', tr('Continue in a new chat'), () => continueTask(task))}
            {!task.ackedAt && item('check', tr('Dismiss this result'), () => void act(task, 'dismiss'))}
          </>
        )}
        {item('trash', tr('Remove task'), () => ask(task, 'remove'), locked)}
      </>
    );
  }
  const scheduleInfoText = `${library?.mode === 'simulated' && !nativeReady ? tr('Example model · sample answers. ') : ''}${tr('Runs while Strata’s host is open. Runs saved instructions using the loaded model.')}`;
  const remove = confirmation?.kind === 'remove';
  const resume = confirmation?.kind === 'resume';
  return (
    <Screen
      width="full"
      title="Tasks"
      titleDetail={
        view === 'board' ? (
          <TasksInfoPopover
            label={tr('How the board works')}
            text={tr('Review requests from chats and check recent runs. Dismissing a result keeps the task in Schedule.')}
          />
        ) : (
          <TasksInfoPopover label={tr('How scheduled tasks work')} text={scheduleInfoText} />
        )
      }
      actions={
        <div className="tasks-actions">
          <Seg
            ariaLabel="View"
            value={view}
            onChange={setView}
            options={[
              { value: 'board', label: 'Board', icon: 'panel' },
              { value: 'schedule', label: 'Schedule', icon: 'clock' },
            ]}
          />
          <SearchField
            className="tasks-search"
            inputRef={search}
            label={tr('Search tasks')}
            placeholder={tr('Search tasks…')}
            value={query}
            onChange={setQuery}
          />
          <Btn size="sm" variant="primary" icon="plus" onClick={create}>
            {tr('New task')}
          </Btn>
        </div>
      }
    >
      <div className="tasks-page" ref={list.root}>
        {loadError && <ErrorNotice message={loadError} onRetry={refreshTasks} />}
        {failure &&
          !currentTask &&
          !target &&
          (view === 'board' || !visible.slice(0, list.end).some(t => t.id === failure.id)) &&
          notice()}
        {view === 'board' ? (
          <TaskBoard
            query={query}
            canRun={canRun}
            onClear={clear}
            onExample={openExample}
            onCreate={create}
            onSchedule={() => setView('schedule')}
            onOpen={detail}
            onEdit={open}
            onManage={manage}
            onRun={run}
            pending={pending}
            operations={operations}
            onContinueChat={handover}
            onOpenChat={openChat}
          />
        ) : !ready ? (
          !loadError && <ListLoading label={tr('Loading tasks…')} />
        ) : !visible.length ? (
          !loadError && (
            <div className="tasks-empty">
              <StateMark icons={filter ? ['file', 'search', 'clock'] : ['check', 'clock', 'bolt']} />
              <h2>{filter ? tr('No matching tasks') : tr('Create your first task')}</h2>
              <p>
                {filter
                  ? tr('Search by name or instructions.')
                  : tr('Save instructions to run once or repeat on a schedule.')}
              </p>
              {filter ? (
                <Btn onClick={clear}>{tr('Clear search')}</Btn>
              ) : (
                <div>
                  <Btn icon="plus" variant="primary" onClick={create}>
                    {tr('New task')}
                  </Btn>
                  <Btn icon="file" onClick={openExample}>
                    {tr('Try weekly summary')}
                  </Btn>
                </div>
              )}
            </div>
          )
        ) : (
          <>
            <div className="tasks-sort">
              <h2>
                <Icon name="clock" size={20} />
                {tr('Saved tasks')}
                <span>{visible.length}</span>
              </h2>
              <Select
                ariaLabel={tr('Sort tasks')}
                value={sort}
                options={[
                  { value: 'next', label: 'Next run' },
                  { value: 'name', label: 'Name' },
                ]}
                onChange={setSort}
              />
            </div>
            <div className="task-list">
              <div className="task-cols" aria-hidden="true">
                <span>{tr('Task & schedule')}</span>
                <span>{tr('Next run')}</span>
                <span>{tr('Last run')}</span>
                <span>{tr('Repeat')}</span>
              </div>
              {visible.slice(0, list.end).map(task => {
                const id = task.id!,
                  running = task.status === 'running',
                  operation = operations.get(id);
                const next = when(task.nextRunAt, task.timeZone);
                return (
                  <article className="task-row" data-list-item data-task-id={id} key={id}>
                    <button type="button" className="task-row__title-btn" onClick={() => detail(id)}>
                      <span className="task-symbol" data-running={running || undefined}>
                        <Icon name={running ? 'activity' : 'clock'} size={20} />
                      </span>
                      <span>
                        <strong>{task.title}</strong>
                        <small className="task-cadence-badge">{scheduleText(task)}</small>
                        {task.nextTaskId && (() => {
                          const targetTask = tasks.find(t => t.id === task.nextTaskId && !t.archived);
                          return targetTask ? <small className="task-cadence-badge"> · → {targetTask.title}</small> : null;
                        })()}
                        {task.modelProfileId && <small className="task-cadence-badge"> · {tr('Model')}: {task.modelProfileId}</small>}
                        {task.catchUpMissed && <small className="task-cadence-badge"> · {tr('Catch-up')}</small>}
                      </span>
                    </button>
                    <div className="task-next" aria-live="polite">
                      <span>
                        {operation === 'pause' || operation === 'resume'
                          ? tr('Saving…')
                          : !task.enabled
                            ? tr('Paused')
                            : next || tr('Not scheduled')}
                      </span>
                      <small>{task.timeZone}</small>
                    </div>
                    <LastAttempt task={task} open={() => detail(id)} />
                    <label className="task-repeat">
                      <button
                        type="button"
                        className="st-toggle"
                        role="switch"
                        aria-checked={task.enabled}
                        aria-label={tr('Repeat {0}', [task.title])}
                        disabled={!!operation || running}
                        onClick={() => toggle(task)}
                      />
                      <span>{tr('Repeat')}</span>
                    </label>
                    <div className="task-controls">
                      <RunAction task={task} operation={operation} canRun={canRun} onRun={run} />
                      {more(task)}
                    </div>
                    {!target && !currentTask && failure?.id === id && <div className="task-row-error">{notice(task)}</div>}
                  </article>
                );
              })}
            </div>
            {list.more(visible.length)}
          </>
        )}
      </div>
      {location.param && ready && !currentTask && !loadError && !pending.has(location.param) && (
        <Dialog
          open
          compact
          title={tr('Task unavailable')}
          onClose={() => setView(view)}
          actions={<Btn onClick={() => setView(view)}>{tr('All tasks')}</Btn>}
        >
          <p>{tr('This task could not be found.')}</p>
        </Dialog>
      )}
      {currentTask && (
        <Dialog
          open
          className="task-sheet"
          title={<span>{currentTask.title}</span>}
          onClose={() => setView(view)}
          actions={
            <>
              {more(currentTask)}
              <Btn
                icon="pencil"
                disabled={!!currentTask.archived || pending.has(currentTask.id!) || currentTask.status === 'running'}
                onClick={() => open(currentTask)}
              >
                {tr('Edit')}
              </Btn>
              {currentTask.lastRunAt && currentTask.status !== 'running' && (
                <Btn icon="chat" onClick={() => continueTask(currentTask)}>
                  {tr('Continue in a new chat')}
                </Btn>
              )}
              <RunAction
                primary
                task={currentTask}
                operation={operations.get(currentTask.id!)}
                canRun={canRun}
                onRun={run}
              />
            </>
          }
        >
          {!target && notice(currentTask)}
          <TaskDetail task={currentTask} />
        </Dialog>
      )}
      {menu && managed && (
        <FloatingMenu anchor={menu.anchor} title={moreLabel(managed)} width={258} onClose={() => setMenu(null)}>
          {menuItems(managed)}
        </FloatingMenu>
      )}
      {editor && <SettingsDraftBoundary guardHistory="tasks">
        <TaskEditor task={editor} onClose={closeEditor} onSaved={saved} canRun={canRun} />
      </SettingsDraftBoundary>}
      {confirmation?.kind === 'chat' && (
        <Dialog
          open
          className="task-sheet task-forward"
          title={tr('Continue in a new chat')}
          onClose={() => setConfirmation(null)}
          actions={
            <>
              <Btn data-initial-focus onClick={() => setConfirmation(null)}>
                {tr('Cancel')}
              </Btn>
              <Btn variant="primary" icon="chat" onClick={confirmation.send}>
                {tr('Start new chat')}
              </Btn>
            </>
          }
        >
          <p>{tr('Strata will send this message to the new chat.')}</p>
          <pre tabIndex={0}>{confirmation.message}</pre>
        </Dialog>
      )}
      {target && (
        <Dialog
          open
          compact
          className="task-confirm"
          title={staleReview ? tr('Task unavailable') : remove ? tr('Remove this task?') : tr('Allow automatic changes?')}
          onClose={() => {
            if (!busy) setConfirmation(null);
          }}
          actions={
            <>
              <Btn data-initial-focus disabled={busy} onClick={() => setConfirmation(null)}>
                {remove ? tr('Keep task') : tr('Cancel')}
              </Btn>
              {!staleReview && <Btn
                disabled={busy || target.status === 'running'}
                variant={remove ? 'danger' : 'primary'}
                icon={remove ? 'trash' : 'shield'}
                onClick={() => void act(target, remove ? 'remove' : resume ? 'resume' : 'run')}
              >
                {busy
                  ? remove
                    ? tr('Removing…')
                    : tr('Working…')
                  : remove
                    ? tr('Remove task')
                    : resume
                      ? tr('Resume schedule')
                      : tr('Run once')}
              </Btn>}
            </>
          }
        >
          <strong>{target.title}</strong>
          {staleReview ? <p role="alert">{loadError || tr('This task changed. Check the latest details and try again.')}</p> : <p>
            {remove
              ? tr('This permanently deletes the saved task and its last result. Changes to files remain.')
              : resume
                ? tr('Each scheduled run can use tools and change files without asking.')
                : tr('This run can use tools and change files without asking. The schedule stays as it is.')}
          </p>}
          {!staleReview && remove && target.enabled && (
            <Btn variant="ghost" icon="pause" disabled={busy} onClick={() => void act(target, 'pause')}>
              {tr('Pause schedule instead')}
            </Btn>
          )}
          {!staleReview && notice(target)}
        </Dialog>
      )}
    </Screen>
  );
}
