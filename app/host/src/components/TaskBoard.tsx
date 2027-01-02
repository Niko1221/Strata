import { Fragment, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { tr, localeTag } from '../lib/i18n';
import { dismissChat, stopChat, stopLoop } from '../lib/store';
import { askQuestion } from '../lib/ask';
import { LOOP_MAX_FAILURES, loopEvery } from '../lib/loop';
import { plainFailure } from '../lib/plain-errors';
import { folderName, sameRequest, type BoardCard } from '../lib/board';
import { answerBoardRequest, useBoard } from '../lib/use-board';
import { boardSource, refreshApprovals } from '../lib/board-source';
import type { Task } from '../lib/tasks';
import { outcomeLabel, when } from '../lib/task-outcome';
import { ListLoading } from './ListTools';
import { Btn, Dialog, Icon, IconBtn, StateMark, type IconName } from './ui';
import { FloatingMenu } from './FloatingMenu';

interface BoardProps {
  query: string;
  canRun: boolean;
  onClear: () => void;
  onExample: () => void;
  onCreate: () => void;
  onSchedule: () => void;
  onOpen: (id: string) => void;
  onEdit: (task: Task) => void;
  onManage: (task: Task, anchor: HTMLElement) => void;
  onRun: (task: Task) => void;
  pending: ReadonlySet<string>;
  operations?: ReadonlyMap<string, string>;
  onContinueChat: (id: string) => void;
  onOpenChat: (id: string) => void;
}

function span(ms: number) {
  const min = Math.floor(ms / 60_000);
  if (min < 1) return tr('under 1 min');
  if (min < 60) return tr('{0} min', [min]);
  if (min < 48 * 60) return tr('{0} h', [Math.floor(min / 60)]);
  return tr('{0} d', [Math.floor(min / 1440)]);
}

export function cardTime(card: Pick<BoardCard, 'timeKind' | 'nextAt' | 'at'>, now: number): string {
  const elapsed = now - card.at;
  if (card.timeKind === 'next') return card.nextAt && card.nextAt > now ? tr('next in {0}', [span(card.nextAt - now)]) : tr('answering now');
  if (!card.at) return '';
  if (card.timeKind === 'waiting') return tr('Waiting {0}', [span(elapsed)]);
  if (card.timeKind === 'started') return span(elapsed);
  if (elapsed < 60_000) return tr('just now');
  if (elapsed < 7 * 86_400_000) return tr('{0} ago', [span(elapsed)]);
  return new Date(card.at).toLocaleDateString(localeTag(), { dateStyle: 'medium' });
}

function origin(card: BoardCard) {
  if (card.source === 'task') return tr('Scheduled task');
  const ms = card.everyMs ?? 0;
  const kind = card.source === 'chat' ? tr('Chat') : tr('Loop · {0}', [ms % 3_600_000 === 0 || ms < 60_000 ? loopEvery(ms) : tr('every {0} min', [Math.round(ms / 60_000)])]);
  return [kind, card.folder, card.meta && tr(card.meta.text, card.meta.params)].filter(Boolean).join(' · ');
}

function Face({ name, tone = 'plain' }: { name: IconName; tone?: string }) {
  return <span className="board-face" data-tone={tone}><Icon name={name} size={21}/></span>;
}

function Group<T extends { id?: string; key?: string }>({ title, icon, items, render, extra, batch = 5, count = true, onInspect }: {
  title: string; icon: IconName; items: T[]; render: (item: T) => ReactNode; extra?: ReactNode; batch?: number; count?: boolean; onInspect?: () => void;
}) {
  const heading = useId();
  const [end, setEnd] = useState(batch);
  const panel = useRef<HTMLDivElement>(null);
  const firstNew = useRef<number | null>(null);
  useLayoutEffect(() => {
    if (firstNew.current !== null) {
      panel.current?.children[firstNew.current]?.querySelector<HTMLElement>('button:enabled, summary')?.focus();
      firstNew.current = null;
    }
  }, [end]);
  if (!items.length) return null;
  return <section className="board-group" aria-labelledby={heading}>
    <div className="board-head">
      <Icon name={icon} size={19}/><h2 id={heading} tabIndex={-1}>{title}</h2>
      {count && <span className="board-count">{items.length}</span>}
      {extra && <div className="board-extra">{extra}</div>}
    </div>
    <div ref={panel} className="board-panel" onFocus={onInspect} onPointerEnter={onInspect}>
      {items.slice(0, end).map(item => <Fragment key={item.key ?? item.id}>{render(item)}</Fragment>)}
      {items.length > end && <div className="board-more"><Btn size="sm" variant="ghost" onClick={() => {
        firstNew.current = end;
        setEnd(end + batch);
      }}>{tr('Show {0} more', [Math.min(batch, items.length - end)])}</Btn></div>}
    </div>
  </section>;
}

function requestQuestion(card: BoardCard) {
  const { tool, relative } = card.request!;
  const name = folderName(relative || tool.target);
  if (name && tool.scope === 'write' && ['write', 'write_file'].includes(tool.name)) return tr('Write to {0}?', [name]);
  if (name && tool.scope === 'read' && ['read', 'read_image', 'read_file'].includes(tool.name)) return tr('Read {0}?', [name]);
  if (tool.scope === 'shell') return tr('Run a command?');
  return tool.ask ? askQuestion(tool.ask) : tr(tool.effect || tool.name);
}

function RequestPath({ card }: { card: BoardCard }) {
  const { tool, workspace, relative } = card.request!;
  const file = tool.scope === 'write' || tool.scope === 'read';
  const destination = file ? relative ?? tool.target : '';
  return <div className="board-path"><Icon name="folder" size={17}/>
    <span><bdi dir="ltr">{workspace || tr('Unknown workspace')}</bdi>
      {destination && <>{relative ? ' / ' : ' · '}<bdi dir="ltr">{destination}</bdi></>}
    </span>
  </div>;
}

function RequestOrigin({ card }: { card: BoardCard }) {
  return <div className="board-meta"><Icon name="chat" size={15}/><bdi>{card.title}</bdi>
    <span className="board-source">· {tr('Chat')}</span><span className="board-time">{cardTime(card, Date.now())}</span>
  </div>;
}

function RequestRow({ card, expanded, verified, sending, disabled, onReview, onExpand, onAnswer, onChat }: {
  card: BoardCard; expanded: boolean; verified: boolean; sending: boolean; disabled: boolean;
  onReview: () => void; onExpand: () => void; onAnswer: (approved: boolean) => void; onChat: () => void;
}) {
  const { tool } = card.request!;
  const write = tool.scope === 'write';
  const question = requestQuestion(card);
  const open = <Btn variant={expanded ? 'primary' : 'secondary'} icon="chat" size="sm" onClick={onChat}>{tr('Review in chat')}</Btn>;
  const unverified = <span className="board-unverified">{tr('Unverified')}</span>;
  if (!expanded) return <article className="board-item" data-board-id={card.id}>
    <Face name={tool.scope === 'shell' || tool.scope === 'connected' ? 'tool' : 'file'} tone="ask"/>
    <div className="board-copy">
      <RequestOrigin card={card}/><h3>{question}</h3>
      <RequestPath card={card}/>
    </div>
    <div className="board-actions">{!verified ? unverified : card.approve
      ? <Btn size="sm" icon="shield" onClick={onExpand} disabled={disabled}>{tr('Review request')}</Btn>
      : open}</div>
  </article>;

  return <article className="board-lead" data-board-id={card.id} aria-busy={sending}>
    <RequestOrigin card={card}/>
    <h3 tabIndex={-1}>{question}</h3>
    <RequestPath card={card}/>
    {write && ['write', 'write_file', 'edit'].includes(tool.name) && <p>{tool.name === 'edit' ? tr('This changes the existing file.') : tr('This replaces the file if it already exists.')}</p>}
    {write && !card.approve && verified && <p>{tr('The complete change isn’t verified here. Check the original request in chat.')}</p>}
    {card.approve?.kind === 'read' && <details><summary>{tr('Details')}</summary><pre dir="ltr">{JSON.stringify(tool.args, null, 2)}</pre></details>}
    <div className="board-actions">
      {sending ? <span role="status">{tr('Sending…')}</span> : !verified ? unverified : !card.approve ? open : <>
        {write
          ? <Btn variant="primary" icon="file" onClick={onReview} disabled={disabled}>{tr('Review change')}</Btn>
          : <Btn variant="primary" icon="check" onClick={() => onAnswer(true)} disabled={disabled}>{tr('Allow once')}</Btn>}
        <Btn onClick={() => onAnswer(false)} disabled={disabled}>{tr('Deny')}</Btn>
      </>}
      {(card.approve || !verified) && <Btn variant="ghost" icon="chat" onClick={onChat} disabled={sending}>{tr('Open chat')}</Btn>}
    </div>
  </article>;
}

function reasonText(card: BoardCard) {
  const reason = card.reason!;
  switch (reason.kind) {
    case 'task-stopped': return tr('This run stopped before it finished.');
    case 'task-closed': return tr('Strata closed while this was running, so it did not finish.');
    case 'task-needs-yes': return card.line || reason.detail || tr('A requested change was blocked.');
    case 'goal-paused': return tr('The goal is paused. Type /goal resume to go on.');
    case 'goal-missed': return tr('The goal was not reached.');
    case 'loop-failed': return tr('Stopped: {0} runs in a row did not work.', [LOOP_MAX_FAILURES]);
    default: return tr(plainFailure(reason.detail).message || 'It did not finish.');
  }
}

function ActivityRow({ card, task, actions }: { card: BoardCard; task?: Task; actions: BoardProps }) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const [stopping, setStopping] = useState(false);
  useEffect(() => { if (card.elsewhere && !card.busy) setStopping(false); }, [card.elsewhere, card.busy]);   // the next answer of that loop can be stopped again
  const busy = actions.pending.has(card.id) && !!task;
  const operation = task && actions.operations?.get(card.id);
  const title = <h3><button type="button" className="board-link" onClick={() => task ? actions.onOpen(card.id) : actions.onOpenChat(card.id)}>{card.title}</button></h3>;
  const more = <button type="button" className="st-btn st-btn--icon" aria-label={tr('More actions for {0}', [card.title])} title={tr('More actions')}
    disabled={busy} aria-haspopup="menu" onClick={e => task ? actions.onManage(task, e.currentTarget) : setAnchor(e.currentTarget)}>
    <Icon name="ellipsis" size={18}/>
  </button>;
  const menu = anchor && <FloatingMenu anchor={anchor} title={tr('More actions for {0}', [card.title])} onClose={() => setAnchor(null)}>
    {card.column === 'attention' && <button type="button" role="menuitem" className="menu__item" onClick={() => { setAnchor(null); actions.onContinueChat(card.id); }}>
      <Icon name="chat"/>{tr('Continue in a new chat')}</button>}
    <button type="button" role="menuitem" className="menu__item" onClick={() => { setAnchor(null); dismissChat(card.id); }}>
      <Icon name="x"/>{tr('Dismiss this result')}</button>
  </FloatingMenu>;
  const time = cardTime(card, Date.now());

  if (card.column === 'running') {
    const stop = task ? tr('Stop') : card.source === 'loop' && !card.elsewhere ? tr('Stop loop') : tr('Stop chat');
    return <article className="board-running" data-board-id={card.id}>
      <div className="board-item">
        <Face name="activity" tone="good"/>
        <div className="board-copy">{title}<div className="board-sub">{origin(card)}</div>
          {card.line && <div className="board-summary">{card.line}</div>}
        </div>
      </div>
      <div className="board-runline">
        <span>{[card.elsewhere ? tr('Running in another window') : tr('Running'), time].filter(Boolean).join(' · ')}</span>
        {(!card.elsewhere || card.busy) && <Btn size="sm" icon="stop" disabled={busy || stopping} title={tr('Stop {0}', [card.title])} onClick={() => {
          if (task) return actions.onRun(task);
          setStopping(true);
          if (card.source === 'loop' && !card.elsewhere) stopLoop(card.id);
          else stopChat(card.id);
        }}>{operation === 'stop' || stopping ? tr('Stopping…') : stop}</Btn>}
      </div>
    </article>;
  }

  if (card.column === 'done') {
    const stopped = card.chip?.tone === 'plain';
    return <article className="board-item" data-board-id={card.id}>
      <Face name={stopped ? 'stop' : 'check'} tone={stopped ? 'plain' : 'good'}/>
      <div className="board-copy">{title}
        <div className="board-sub">{[!task && origin(card), stopped && tr(card.chip?.text), time].filter(Boolean).join(' · ')}</div>
      </div>
      {more}{menu}
    </article>;
  }

  const reason = card.reason!;
  const label = task ? outcomeLabel(task) : origin(card);
  const run = !actions.canRun ? tr('Load model') : !task?.enabled ? tr('Run once') : reason.kind === 'task-failed' ? tr('Retry') : tr('Run now');
  return <article className="board-item" data-board-id={card.id}>
    <Face name={reason.tone === 'plain' ? 'stop' : reason.tone === 'warn' ? 'shield' : 'error'} tone={reason.tone}/>
    <div className="board-copy">{title}
      <p className="board-summary">{reasonText(card)}</p>
      <div className="board-meta">{[label, time].filter(Boolean).join(' · ')}</div>
      {!task && reason.detail && <details><summary>{tr('Details')}</summary><pre>{reason.detail}</pre></details>}
    </div>
    <div className="board-actions">{!task
      ? <Btn size="sm" icon="chat" onClick={() => actions.onOpenChat(card.id)}>{tr('Open chat')}</Btn>
      : card.primary === 'view-result'
        ? <Btn size="sm" onClick={() => actions.onOpen(card.id)}>{tr('View result')}</Btn>
        : <Btn size="sm" disabled={busy} icon={!actions.canRun ? 'models' : reason.kind === 'task-failed' ? 'refresh' : 'bolt'}
            onClick={() => actions.onRun(task)}>{operation === 'run' ? tr('Starting…') : run}</Btn>}
      {more}{menu}
    </div>
  </article>;
}

function Upcoming({ task, actions }: { task: Task; actions: BoardProps }) {
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  return <article className="board-item" data-board-id={task.id}>
    <div className="board-copy"><h3><button type="button" className="board-link" onClick={() => actions.onOpen(task.id!)}>{task.title}</button></h3>
      <div className="board-sub">{when(task.nextRunAt, zone)} · {zone}</div>
    </div>
    <IconBtn name="pencil" title={tr('Edit {0}', [task.title])} disabled={actions.pending.has(task.id!)} onClick={() => actions.onEdit(task)}/>
  </article>;
}

function EmptyBoard({ tasks, next, actions }: { tasks: Task[]; next?: Task; actions: BoardProps }) {
  const search = !!actions.query.trim();
  const first = !search && !tasks.length;
  const paused = tasks.every(task => !task.enabled);
  const count = tasks.length === 1 ? tr('1 saved task') : tr('{0} saved tasks', [tasks.length]);
  return <div className="board-empty" data-first={first || undefined}>
    <StateMark icons={['file', search ? 'search' : first ? 'clock' : paused ? 'pause' : 'check', 'check']}/>
    <h2 role="status" tabIndex={-1}>{search ? tr('No matching activity') : first ? tr('Create your first task') : paused ? tr('All schedules paused') : tr('You’re caught up')}</h2>
    <p>{search ? tr('Try another name or clear the search. Check the other view for more results.')
      : first ? tr('Give Strata a job to repeat, or try a weekly summary using sample notes.')
      : paused ? <>{count} · {tr('Running a task once leaves its schedule paused.')}</>
      : next ? tr('Your next scheduled task is below.') : count}</p>
    <div className="board-actions">{search ? <Btn onClick={actions.onClear}>{tr('Clear search')}</Btn>
      : first ? <><Btn variant="primary" icon="plus" onClick={actions.onCreate}>{tr('New task')}</Btn>
          <Btn icon="file" onClick={actions.onExample}>{tr('Try weekly summary')}</Btn></>
      : <Btn variant="primary" icon="clock" onClick={actions.onSchedule}>{tr('View schedule')}</Btn>}</div>
    {!search && next && <div className="board-panel"><Upcoming task={next} actions={actions}/></div>}
  </div>;
}

export function TaskBoard(actions: BoardProps) {
  const { board, ready, tasks, pending, error, approvalError } = useBoard();
  const [review, setReview] = useState<BoardCard | null>(null);
  const [sending, setSending] = useState<BoardCard | null>(null);
  const [sendFailed, setSendFailed] = useState(false);
  const [notice, setNotice] = useState('');
  const [checking, setChecking] = useState(false);
  const [lead, setLead] = useState('');
  const [lock, setLock] = useState<{ query: string; keys: string[] } | null>(null);
  const guard = useRef(false);
  const root = useRef<HTMLDivElement>(null);
  const query = actions.query.trim().toLowerCase();
  const saved = tasks.filter(task => task.id && !task.archived);
  const byId = new Map(saved.map(task => [task.id, task]));
  const matches = (card: BoardCard) => !query || [card.title, card.line, card.folder, card.reason?.detail, card.request?.tool.target,
    card.request?.workspace, card.request && requestQuestion(card)].some(text => text?.toLowerCase().includes(query));

  const { columns } = board;
  const running = columns.running.filter(matches);
  const attention = columns.attention.filter(matches);
  const done = columns.done.filter(matches);
  const upcoming = board.upcoming.filter(item => !query || item.title.toLowerCase().includes(query));
  const requests = columns.waiting.filter(matches);

  // Only hold back arrivals while someone is inspecting the queue. Keep the
  // exact displayed row in place until the answer is acknowledged.
  const pinned = lock?.query === query ? lock.keys : [];
  const cards = new Map(requests.map(card => [card.key, card]));
  if (sending) cards.set(sending.key, sending);
  const existing = pinned.flatMap(key => cards.get(key) ?? []);
  const waiting = existing.length ? existing : [...cards.values()];
  const arrivals = cards.size - waiting.length;
  const expanded = sending?.key ?? waiting.find(card => card.key === lead)?.key ?? waiting[0]?.key;
  const inspect = () => {
    if (!existing.length) setLock({ query, keys: requests.map(card => card.key) });
  };
  const failed = !!approvalError || sendFailed;
  const checkingFirst = pending === null && !approvalError;
  const missing = !!pending && pending.reduce((total, chat) => total + chat.callIds.length, 0) > columns.waiting.length;
  const loading = !ready || checkingFirst;
  const empty = !waiting.length && !running.length && !attention.length && !done.length && (!query || !upcoming.length);
  const quiet = empty && !loading && !failed && !error && !missing;
  const expired = tr('Request expired. No answer was sent.');
  const changed = review && pending && !sameRequest(review, columns.waiting.find(card => card.key === review.key));
  const canDecide = !!pending && !failed && !checking;

  async function checkAgain() {
    if (checking) return;
    setChecking(true);
    await refreshApprovals();
    if (boardSource.getSnapshot().pending) setSendFailed(false);
    setChecking(false);
  }

  async function answer(card: BoardCard, yes: boolean) {
    if (!canDecide || guard.current || !card.approve) return;
    if (yes && card.approve.kind === 'write' && card !== review) return;
    guard.current = true;
    setSending(card);
    setNotice('');
    try {
      const result = await answerBoardRequest(card, yes, () => !!root.current);
      if (result === 'unverified') return;
      setReview(null);
      setNotice(result === 'expired' ? expired : yes ? tr('Allowed once.') : tr('Request denied.'));
      requestAnimationFrame(() => root.current?.querySelector<HTMLElement>('.board-lead h3, .board-head h2, .board-empty h2')?.focus({ preventScroll: true }));
    } catch {
      // Delivery is uncertain. Require a new read and another deliberate click.
      setSendFailed(true);
      setReview(null);
    } finally {
      guard.current = false;
      setSending(null);
    }
  }

  const retry = <Btn size="sm" icon="refresh" disabled={checking} onClick={checkAgain}>{checking ? tr('Checking…') : tr('Check again')}</Btn>;
  const activity = (card: BoardCard) => <ActivityRow card={card} task={card.source === 'task' ? byId.get(card.id) : undefined} actions={actions}/>;
  const requestsVisible = failed || missing || checkingFirst || waiting.length > 0;
  const showSide = !!(running.length || upcoming.length || done.length);
  const showMain = requestsVisible || !ready || !!attention.length || (!error && !query);

  return <div className="board-wrap" ref={root}>
    <div role="status" className={notice ? 'board-notice' : 'sr-only'}>
      {notice || (board.need ? tr('{0} need your attention', [board.need]) : '')}
      {notice && <IconBtn name="x" title={tr('Dismiss')} onClick={() => setNotice('')}/>}
    </div>
    {quiet ? <EmptyBoard tasks={saved} next={byId.get(upcoming[0]?.id)} actions={actions}/>
      : empty && loading && !failed && !error && !missing ? <ListLoading label={ready ? tr('Checking approvals…') : tr('Loading tasks…')}/>
      : <div className={'board-grid' + (showSide && showMain ? '' : ' board-grid--single')}>
        {showMain && <div className="board-stack">
          {requestsVisible && <div className="board-decisions">
            {failed || missing ? <div className="board-panel board-item" role="status">
              <Face name="warning" tone="warn"/>
              <div className="board-copy">
                <h3>{sendFailed ? tr('Couldn’t confirm your answer') : tr('Can’t verify approvals')}</h3>
                <div className="board-sub">{failed ? tr('Decisions are paused. Check again to see what’s still waiting.')
                  : tr('A pending request is missing from your chats. Check again to refresh it.')}</div>
              </div>
              {retry}
            </div> : checkingFirst && <ListLoading label={tr('Checking approvals…')}/>}
            <Group key={query} title={tr('Waiting for you')} icon="shield" items={waiting} onInspect={inspect}
              extra={arrivals > 0 && <Btn size="sm" variant="ghost" disabled={!!sending} onClick={() => {
                setLead('');
                setLock({ query, keys: requests.map(card => card.key) });
                requestAnimationFrame(() => root.current?.querySelector<HTMLElement>('.board-lead h3')?.focus());
              }}>{arrivals === 1 ? tr('1 new request') : tr('{0} new requests', [arrivals])}</Btn>}
              render={card => <RequestRow card={card} expanded={card.key === expanded}
                verified={canDecide} sending={card.key === sending?.key} disabled={!!sending}
                onChat={() => actions.onOpenChat(card.id)} onReview={() => setReview(card)}
                onAnswer={yes => void answer(card, yes)} onExpand={() => {
                  setLead(card.key);
                  requestAnimationFrame(() => root.current?.querySelector<HTMLElement>('.board-lead h3')?.focus());
                }}/>}/>
          </div>}
          {!ready && <ListLoading label={tr('Loading tasks…')}/>}
          {!requestsVisible && !attention.length && ready && !error && !query && <div className="board-panel board-item board-clear">
            <Face name="check" tone="good"/><h3>{tr('Nothing needs your attention')}</h3>
          </div>}
          {!!attention.length && <div className="board-attention"><Group key={query} title={tr('Needs attention')} icon="warning" items={attention} render={activity}/></div>}
        </div>}
        {showSide && <div className="board-stack board-side">
          {!!running.length && <div className="board-live"><Group key={query} title={tr('Running')} icon="activity" items={running} render={activity}/></div>}
          {!!upcoming.length && <Group key={'up-' + query} title={tr('Up next')} icon="clock" count={false} items={upcoming.slice(0, 3)}
            extra={<Btn size="sm" variant="ghost" iconRight="chevron" onClick={actions.onSchedule}>{tr('Schedule')}</Btn>}
            render={item => <Upcoming task={byId.get(item.id)!} actions={actions}/>}/>}
          {!!done.length && <Group key={'done-' + query} title={tr('Completed')} icon="check" items={done} extra={tr('Last 7 days')} render={activity}/>}
        </div>}
      </div>}

    {review && <Dialog open title={tr('Review file change')} className="board-review" onClose={() => setReview(null)}
      actions={<>
        <Btn onClick={() => setReview(null)}>{tr('Back')}</Btn>
        {sending ? <span role="status">{tr('Sending…')}</span> : changed ? <span role="status">{expired}</span> : !canDecide ? <>
          <span role="status">{tr('Unverified')}</span>{retry}
        </> : <>
          <Btn onClick={() => void answer(review, false)}>{tr('Deny')}</Btn>
          <Btn variant="primary" icon="check" onClick={() => void answer(review, true)}>{tr('Approve once')}</Btn>
        </>}
      </>}>
      <RequestOrigin card={review}/>
      <h3>{requestQuestion(review)}</h3>
      <RequestPath card={review}/>
      <p className="board-consequence">{tr('This replaces the file if it already exists.')}</p>
      <h3>{tr('Proposed replacement')}</h3>
      <pre dir="ltr" tabIndex={0}>{review.approve?.content}</pre>
      <p className="board-sub">{tr('Check the destination and the full replacement before deciding.')}</p>
    </Dialog>}
  </div>;
}
