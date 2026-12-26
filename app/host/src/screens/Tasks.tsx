import '../styles/board.css';
import {localeTag} from '../lib/i18n';
import { tr } from '../lib/i18n';
import { useLocation, navigate } from '../lib/router';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Btn, Dialog, Icon, IconBtn, Select, Seg, ErrorNotice } from '../components/ui';
import { TaskBoard } from '../components/TaskBoard';
import { nativeState, useNative } from '../lib/native';
import { Markdown } from '../components/Markdown';
import { Screen } from '../components/layout';
import { api } from '../lib/client';
import { continueTaskInNewChat, pushToast, useStore } from '../lib/store';
import { blankTask as blank, type Task } from '../lib/tasks';
import { TaskEditor } from '../components/TaskEditor';
import { scheduleText, TaskDetail } from '../components/TaskDetail';
function TasksInfoPopover({ label, text }: { label: string; text: string }) {
    const btnRef = useRef<HTMLButtonElement>(null);
    const [open, setOpen] = useState(false);
    const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
    const show = () => {
        const r = btnRef.current?.getBoundingClientRect();
        if (r) {
            const left = Math.max(12, Math.min(r.left, window.innerWidth - 332));
            setPos({ top: r.bottom + 8, left });
        }
        setOpen(true);
    };
    return <span className="tasks-board-info" onMouseEnter={show} onMouseLeave={() => setOpen(false)}>
      <button
        ref={btnRef}
        type="button"
        className="tasks-board-info__btn"
        aria-label={label}
        aria-expanded={open}
        onFocus={show}
        onBlur={() => setOpen(false)}
        onClick={() => (open ? setOpen(false) : show())}
      >
        <Icon name="info" size={15}/>
      </button>
      {open && typeof document !== 'undefined' ? createPortal(
        <div role="tooltip" className="telepop tasks-board-pop" style={{ position: 'fixed', top: pos.top, left: pos.left }}>
          {text}
        </div>,
        document.body,
      ) : null}
    </span>;
}

export function TasksScreen() {
    const location = useLocation();
    const library = useStore(s => s.library);
    const nativeReady = useNative(n => !!n?.instances.some(i => i.status === 'ready'));
    const native = nativeReady ? nativeState() : null;
    const loaded = library?.variants.find(v => v.id === library.loaded);
    // #5383: a model is ready in the native app (its instances), or in the older runtime (library.loaded): Run now needs one of them
    const canRun = !!loaded || !!native?.instances.some(i => i.status === 'ready');
    const [tasks, setTasks] = useState<Task[]>([]), [query, setQuery] = useState(''), [sort, setSort] = useState('next'), archived = false;
    const [editor, setEditor] = useState<Task | null>(null), [assistant, setAssistant] = useState(false), [pending, setPending] = useState(false), [error, setError] = useState(''), [ready, setReady] = useState(false), [result, setResult] = useState<string | null>(null), [deletingTask, setDeletingTask] = useState<Task | null>(null);
    async function refresh() {
        const data = await api.get<{
            tasks: Task[];
        }>('/api/tasks');
        setTasks(data.tasks);
        setReady(true);
    }
    useEffect(() => {
        let alive = true;
        let timer: ReturnType<typeof setInterval> | null = null;
        const isHidden = () => typeof document !== 'undefined' && (document.hidden === true || document.visibilityState === 'hidden');
        const load = () => {
            if (!alive || isHidden())
                return;
            void refresh().catch(e => {
                if (alive) {
                    setError(e.message);
                    setReady(true);
                }
            });
        };
        const start = () => { if (timer === null && !isHidden()) timer = setInterval(load, 3000); };
        const stop = () => { if (timer !== null) { clearInterval(timer); timer = null; } };
        const onVisible = () => {
            if (isHidden()) stop();
            else { load(); start(); }
        };
        if (!isHidden()) { load(); start(); }
        window.addEventListener('strata:tasks', load);
        window.addEventListener('focus', onVisible);
        document.addEventListener('visibilitychange', onVisible);
        return () => { alive = false; stop(); window.removeEventListener('strata:tasks', load); window.removeEventListener('focus', onVisible); document.removeEventListener('visibilitychange', onVisible); };
    }, []);
    async function action(fn: () => Promise<unknown>) {
        setPending(true);
        setError('');
        try {
            await fn();
            await refresh();
            window.dispatchEvent(new Event('strata:tasks'));
        }
        catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setPending(false);
        }
    }
    function open(task: Task, assist = false) { setEditor({ ...task }); setAssistant(assist); setError(''); }
    useEffect(() => {
        if (location.query.has('new'))
            open(blank());
    }, [location.query.get('new')]);
    function closeEditor() {
        setEditor(null);
        if (location.query.has('new'))
            navigate('tasks', location.param ?? undefined);
    }
    const currentTask = tasks.find(t => t.id === location.param);
    // Board | Schedule: clicking Tasks in the sidebar lands directly on the Board (#/tasks); Schedule is #/tasks?view=schedule.
    const view: 'schedule' | 'board' = location.query.get('view') === 'schedule' && !location.param ? 'schedule' : 'board';
    const setView = (next: 'schedule' | 'board') => navigate('tasks', undefined, next === 'schedule' ? { view: 'schedule' } : undefined);
    const visible = tasks.filter(t => (!location.param || t.id === location.param) && !!t.archived === archived && `${t.title} ${t.prompt}`.toLowerCase().includes(query.toLowerCase())).sort((a, b) => sort === 'name' ? a.title.localeCompare(b.title) : (a.nextRunAt ?? 'z').localeCompare(b.nextRunAt ?? 'z'));
    const selected = tasks.find(t => t.id === result);
    const taskHeader = currentTask ? <div className="task-header-actions">
      <Btn size="sm" variant="ghost" icon="chevron" className="task-back-btn" onClick={() => navigate('tasks', undefined, { view: 'schedule' })}>{tr("All tasks")}</Btn>
      <IconBtn name={currentTask.enabled ? 'pause' : 'play'} title={tr(currentTask.enabled ? "Pause {0}" : "Resume {0}", [currentTask.title])} disabled={pending || currentTask.status === 'running' || !!currentTask.archived} onClick={() => void action(() => api.patch(`/api/tasks/${currentTask.id}`, { enabled: !currentTask.enabled }))}/>
      <IconBtn name="trash" title={tr("Delete {0}", [currentTask.title])} disabled={pending || currentTask.status === 'running' || !!currentTask.archived} onClick={() => setDeletingTask(currentTask)}/>
      <Btn icon="pencil" disabled={pending || currentTask.status === 'running'} onClick={() => open(currentTask)}>{tr("Edit")}</Btn>
      {tr(currentTask.lastRunAt || currentTask.output || currentTask.error ? <Btn icon="chat" disabled={pending || currentTask.status === 'running'} onClick={() => continueTaskInNewChat(currentTask)}>{tr("Continue in a new chat")}</Btn> : null)}
      <Btn variant="primary" icon={currentTask.status === 'running' ? 'stop' : 'bolt'} disabled={pending || !canRun && currentTask.status !== 'running'} onClick={() => void action(() => api.post(`/api/tasks/${currentTask.id}/${currentTask.status === 'running' ? 'stop' : 'run'}`))}>{tr(currentTask.status === 'running' ? 'Stop' : 'Run now')}</Btn>
    </div> : null;
    const scheduleInfoText = `${library?.mode === 'simulated' && !nativeReady ? tr('Example model · sample answers. ') : ''}${tr("Runs while Strata’s host is open. Runs saved instructions using the loaded model.")}`;
    return <Screen width={view === 'board' && !currentTask ? 'full' : 'normal'} title={currentTask ? <span className="sr-only">{currentTask.title}</span> : "Tasks"} titleDetail={currentTask ? undefined : view === 'board' ? <TasksInfoPopover label={tr("How the board works")} text={tr('Cards move on their own as things happen. A card in Needs attention stays there until you deal with it or dismiss it.')}/> : <TasksInfoPopover label={tr("How scheduled tasks work")} text={scheduleInfoText}/>} actions={currentTask ? taskHeader : <div className="tasks-actions"><Seg ariaLabel="View" value={view} onChange={setView} options={[{ value: 'board', label: 'Board', icon: 'panel' }, { value: 'schedule', label: 'Schedule', icon: 'clock' }]}/><input className="st-input tasks-search" type="search" aria-label={tr("Search tasks")} placeholder={tr("Search tasks…")} value={query} onChange={e => setQuery(e.target.value)}/>{tr(view === 'board' ? null : <Select ariaLabel={tr("Sort tasks")} value={sort} options={[{ value: 'next', label: 'Next run' }, { value: 'name', label: 'Name' }]} onChange={setSort}/>)}<Btn size="sm" variant="primary" icon="plus" onClick={() => open(blank())}>{tr("New task")}</Btn></div>}>
    <div className="tasks-page">
    
    {tr(error && !editor ? <ErrorNotice message={error} onRetry={() => void refresh()}/> : null)}
    {tr(currentTask || view === 'board' ? null : !ready ? <p className="muted">{tr("Loading tasks\u2026")}</p> : !visible.length ? <div className="tasks-empty"><span className="tasks-empty__art"><Icon name="clock" size={30}/></span><h2 className="h3">{tr(query ? 'No matching tasks' : 'No scheduled tasks yet')}</h2>{tr(query ? <p className="muted">{tr('Try another search.')}</p> : <Btn variant="primary" icon="plus" onClick={() => open(blank())}>{tr("New task")}</Btn>)}</div> : <div className="task-list">{tr(visible.map(t => <article key={t.id} className="task-row"><span className="task-icon" data-state={t.status === 'running' ? 'running' : t.enabled ? 'active' : 'paused'}><Icon name="clock" size={20}/></span><div className="task-copy"><div className="task-row__head"><h2 className="h4"><button type="button" className="task-row__title-btn" onClick={() => navigate('tasks', t.id)}>{t.title}</button></h2><span className="task-cadence-badge">{scheduleText(t)}</span></div><p className="small muted">{tr(t.status === 'running' ? 'Running…' : t.enabled ? (t.nextRunAt ? `Next: ${new Date(t.nextRunAt).toLocaleString(localeTag(), { dateStyle: 'medium', timeStyle: 'short' })}` : 'Scheduled · calculating next run') : 'Paused')} · {tr(t.timeZone)}</p>{tr(t.error ? <button className="task-failed text-action" onClick={() => setResult(t.id!)}>{tr("Last run failed \u00B7 View")}</button> : null)}{tr(t.output ? <button className="text-action" onClick={() => setResult(t.id!)}>{tr("View last result")}{tr(t.demo ? ' · Example' : '')}</button> : null)}</div><div className="row task-row__controls"><><IconBtn name="pencil" title={tr("Edit {0}", [t.title])} disabled={pending || t.status === 'running'} onClick={() => open(t)}/><IconBtn name="trash" title={tr("Delete {0}", [t.title])} disabled={pending || t.status === 'running'} onClick={() => setDeletingTask(t)}/><Btn size="sm" icon={t.status === 'running' ? 'stop' : 'bolt'} title={tr(t.status === 'running' ? `Stop ${t.title}` : `Run ${t.title} now`)} disabled={pending || !canRun && t.status !== 'running'} onClick={() => void action(() => api.post(`/api/tasks/${t.id}/${t.status === 'running' ? 'stop' : 'run'}`))}>{tr(t.status === 'running' ? 'Stop' : 'Run now')}</Btn><label className="row small task-row__switch"><span>{tr("On schedule")}</span><button className="st-toggle" role="switch" aria-label={tr("Schedule {0}", [t.title])} aria-checked={t.enabled} disabled={pending || t.status === 'running'} onClick={() => void action(() => api.patch(`/api/tasks/${t.id}`, { enabled: !t.enabled }))}/></label></></div></article>))}</div>)}
    {tr(!currentTask && view === 'board' ? <TaskBoard query={query} canRun={canRun} onViewResult={setResult} onDeleteTask={id => { const found = tasks.find(t => t.id === id); if (found) setDeletingTask(found); }}/> : null)}
    {tr(currentTask ? <TaskDetail task={currentTask}/> : null)}
    </div>
    {tr(editor ? <TaskEditor task={editor} assistant={assistant} onClose={closeEditor}/> : null)}
    <Dialog open={!!result} title={selected ? <span>{selected.title}</span> : tr('Task result')} onClose={() => setResult(null)} sheet>{tr(selected ? <><p className="small muted">{tr(selected.lastRunAt ? new Date(selected.lastRunAt).toLocaleString(localeTag()) : '')}{tr(selected.demo ? ' · Example result' : '')}</p><div className="document-markdown">{tr(selected.error ? <ErrorNotice message={selected.error} next={tr("Try running this task again.")}/> : <Markdown text={selected.output ?? tr('No result yet.')}/>)}</div></> : null)}</Dialog>
    <Dialog open={!!deletingTask} compact title={tr("Remove this task?")} onClose={() => !pending && setDeletingTask(null)} actions={<><Btn disabled={pending} onClick={() => setDeletingTask(null)}>{tr("Keep task")}</Btn><Btn variant="danger" disabled={pending} onClick={() => { const target = deletingTask; if (!target?.id) return; const wasDetail = currentTask?.id === target.id; void action(() => api.del(`/api/tasks/${target.id}`)).then(() => { setDeletingTask(null); pushToast('success', 'Task removed'); if (wasDetail) navigate('tasks', undefined, { view: 'schedule' }); }); }}>{tr(pending ? 'Removing…' : 'Remove task')}</Btn></>}><div className="stack stack--sm"><p><strong>“{deletingTask?.title}”</strong>{tr(" will stop running and be removed.")}</p></div></Dialog>
  </Screen>;
}
