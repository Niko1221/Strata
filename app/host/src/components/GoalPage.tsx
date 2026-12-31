import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { sayLines, type AppLine } from '../lib/app-lines';
import { api } from '../lib/client';
import { WORDS, closeGoals, endsText, goalLine, goalOf, openGoals, useGoal, type Goal, type GoalDraft } from '../lib/goal';
import { localeTag, tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { workspaceIdForSession } from '../lib/session-workspace';
import { errorText, getState, plainError, pushToast, useStore } from '../lib/store';
import { GoalAskCard, RIGHT } from './ApprovalCard';
import { goalStatusText } from './GoalBar';
import { Btn, Dialog } from './ui';
import '../styles/goals.css';

/** GET /api/goal/versions (server/agent/goal-points.mjs). */
interface Ended { seq: number; by: string; of?: number; text: string; word: string; label: string | null; why: string | null; said: AppLine[]; note: string; keys?: string[]; gone: boolean; n: number | null; back: boolean; retry: boolean; files: string[]; unrun: string[]; at: number }
interface Taken { id: number; path: string; at: number; maybe: boolean }
/** at = the version whose files lie in the folder. closed = why the folder cannot be moved now. */
interface Versions { at: number | null; start: number | null; undo: boolean; take: { n: number; to: number } | null; closed: string | null; held: string[] | null; kept: { path?: string; why: string; more?: number; trial?: boolean }[]; keys?: string[]; left: { files: { path: string; why: string }[]; more: number } | null; replaced: Taken[]; more?: number; older?: number; goals: Ended[] }
type Act = (what: 'back' | 'bring' | 'again', body: object) => void;
type Ask = Record<string, string>;
/** The folder of a new chat is known to the page only. */
const useAsk = (chatId: string): Ask => {
  const workspaceId = useStore(s => workspaceIdForSession(s.workspaces, s.sessions.find(c => c.id === chatId)) ?? s.activeWorkspace);
  return { chatId, ...(workspaceId ? { workspaceId } : {}) };
};

const time = (at: number) => new Date(at).toLocaleString(localeTag(), { weekday: 'short', hour: '2-digit', minute: '2-digit' });
const names = (files: string[], more = 0) => files.slice(0, 6).join(', ') + (files.length + more > 6 ? ' ' + tr('+{0} more', [files.length + more - 6]) : '');
/** Why no version holds it (missing() of project-saves.mjs). */
const LEFT: Record<string, string> = { folder: 'over 100 MB or 20,000 files', big: 'over 20 MB', many: 'no room yet', locked: 'another program holds it', name: 'its name cannot be read', link: 'a link', secret: 'a key file' };

/** The saved change, read only when somebody wants to see it. It is text of files and stays text here. */
function useText(ask: Ask) {
  const [text, setText] = useState<string | null>(null);
  const show = async () => {
    if (text !== null) return setText(null);
    try { setText((await api.get<{ text: string | null }>('/api/goal/versions?' + new URLSearchParams(ask))).text || tr('Nothing to show.')); }
    catch (e) { setText(plainError(e)); }
  };
  return { button: <Btn size="sm" onClick={() => void show()} aria-expanded={text !== null}>{tr(text === null ? 'Show' : 'Hide')}</Btn>,
    lines: text !== null && <pre className="goalpage__text" dir="ltr" tabIndex={0}>{text.split('\n').slice(0, 3000).map((l, i) => <span key={i} data-kind={l.startsWith('=== ') ? 'file' : l.startsWith('@@') ? 'place' : l[0] === '+' ? 'add' : l[0] === '-' ? 'del' : undefined}>{l.replace(/^=== /, '').replace(/^@@ line (\d+) @@$/, '$1') || ' '}</span>)}</pre> };
}

function Row({ ask, g, list, act, busy }: { ask: Ask; g: Ended; list: Versions; act: Act; busy: boolean }) {
  const { button, lines } = useText({ ...ask, goal: String(g.seq) }), still = !!list.closed, take = !still && !g.gone && list.take?.n === g.n && list.take;
  const word = tr(WORDS[g.word === 'reached' ? g.label ?? '' : g.word] ?? g.word);
  return <li className="goalpage__row" data-word={g.gone ? 'gone' : g.word}>
    <div className="goalpage__line"><strong>{tr(g.n ? 'Version' : 'Goal')} {g.n ?? g.seq}</strong><span className="goalpage__goal" dir="auto">{g.text}</span><time>{time(g.at)}</time></div>
    {g.by === 'look' && <p className="muted">{g.of ? tr('Found by the app, for goal {0}', [g.of]) : tr('Found by the app')}</p>}
    <p><b className="goalpage__word">{word}</b>{g.why ? ': ' + sayLines(g.why, g.said) : ''}</p>
    {!!g.keys?.length && <p>{tr('Changed while the app was at work on its own: {0}. The text from before is back. If you saved it in these minutes, save it once more.', [names(g.keys)])}</p>}
    {g.note && !g.why?.includes(g.note) && <p className="muted"><span>{tr('The model says:')}</span> <span dir="auto">{g.note}</span></p>}
    {g.files.length > 0 && <p className="muted" title={g.files.join('\n')}>{tr('Files')}: <bdi>{names(g.files)}</bdi></p>}
    {g.unrun.length > 0 && <p className="muted">{tr('Earlier checks that were not run for this goal, because together they take too long: {0}', [names(g.unrun)])}</p>}
    <div className="goalpage__acts">
      {g.files.length > 0 && button}
      {take ? <Btn size="sm" disabled={busy} onClick={() => act('back', { n: take.to })}>{tr('Take it back')}</Btn>
        : g.back && !still && !g.gone && g.n !== list.at && <Btn size="sm" disabled={busy} onClick={() => act('back', { n: g.n })}>{tr('Go back to this')}</Btn>}
      {g.retry && <Btn size="sm" disabled={busy} onClick={() => act('again', { goal: g.seq })}>{tr('Try again')}</Btn>}
    </div>
    {lines}
  </li>;
}

function TakenText({ ask, r, act, busy }: { ask: Ask; r: Taken; act: Act; busy: boolean }) {
  const { button, lines } = useText({ ...ask, text: String(r.id) });
  return <li className="goalpage__row"><div className="goalpage__line"><bdi className="goalpage__goal">{r.path}</bdi><time>{time(r.at)}</time>{button}<Btn size="sm" disabled={busy} onClick={() => act('bring', { text: r.id })}>{tr('Bring back')}</Btn></div>{lines}</li>;
}

/** Newest first, what needs the person on top. Without a run (it was cleared, or a plan has the bar) the versions of the folder are still there. */
function GoalEnds({ chatId, goal }: { chatId: string; goal: Goal | null }) {
  const run = goal?.run, open = goal?.can?.pause || goal?.can?.resume, ask = useAsk(chatId), asked = useRef(0);
  const [list, setList] = useState<Versions>(), [problem, setProblem] = useState(''), [busy, setBusy] = useState(false), [whole, setWhole] = useState(false);
  const load = useCallback(async () => {
    const mine = ++asked.current;
    try {
      const v = await api.get<Versions>('/api/goal/versions?' + new URLSearchParams({ ...ask, ...(whole && { whole: '1' }) }));
      if (mine === asked.current) { setList(v); setProblem(''); }
    }
    catch (e) { if (mine === asked.current) { setProblem(errorText(e)); if (!run) setList(undefined); } }
  }, [chatId, ask.workspaceId, !run, whole]);
  useEffect(() => { void load(); }, [load, run?.rev]);
  const act: Act = async (what, body) => {
    setBusy(true);
    try {
      const { said } = await api.post<{ said?: AppLine[] }>(`/api/goal/${what}`, { ...ask, ...(what !== 'again' && { click: crypto.randomUUID() }), ...(what === 'back' && { at: list?.at }), ...body });
      if (said?.length) pushToast('info', tr('Goals'), sayLines(said.map(l => l.text).join(' '), said));
    } catch (e) { pushToast('error', tr('Nothing was changed'), plainError(e)); }
    await load(); setBusy(false);
  };
  const rows = [...list?.goals ?? []].reverse().sort((a, b) => (b.n ?? Infinity) - (a.n ?? Infinity) || 0), needs = rows.filter(g => g.word === 'needs you'), missed = rows.filter(g => !g.n && g.word === 'not reached'), all = { ask, act, busy }, stay = list?.kept.filter(k => k.path) ?? [];
  const mine = list?.replaced.filter(r => r.maybe) ?? [], trials = stay.filter(k => k.trial), yours = stay.filter(k => k.why === 'yours' && !k.trial), other = stay.filter(k => k.why !== 'yours'), keys = list?.keys ?? [];
  return <Dialog open sheet title={tr('Goals')} onClose={closeGoals} actions={<Btn icon="plus" onClick={() => openGoals(chatId, true)}>{tr('Add a goal')}</Btn>}>
    <div className="goalpage" aria-busy={busy}>
      {run && <p role="status"><strong>{goalStatusText(goal)}</strong>{open && <><br/><span dir="auto">{goal.objective.length > 200 ? goal.objective.slice(0, 200) + ' …' : goal.objective}</span></>}{open && endsText(run.ends) && <><br/>{endsText(run.ends)}</>}</p>}
      {problem && <p role="alert">{plainError(problem)} <Btn size="sm" onClick={() => void load()}>{tr('Try again')}</Btn></p>}
      {!list && !problem && <p>{tr('Loading…')}</p>}
      {run?.unsaved && <p>{tr('No version of this folder is saved: {0}', [tr(run.unsaved)])}</p>}
      {list?.closed && <p role="alert">{plainError(list.closed)}</p>}
      {list?.held && <p role="alert">{tr('Another program holds {0}: the last going back is not finished.', [names(list.held)])}</p>}
      {list && (list.undo || other.length > 0 || trials.length > 0 || keys.length > 0) && <div className="goalpage__undo"><span>{[list.undo && tr('What the last going back changed is still saved.'), list.undo && yours.length > 0 && tr('Files that you changed stay: {0}.', [names(yours.map(k => k.path!))]), other.length > 0 && tr('These files could not go back: {0}.', [names(other.map(k => k.path!), list.kept.at(-1)?.more)]), trials.length > 0 && tr('Your text stands in these files on top of something that the app had only tried out. Look through them: {0}.', [names(trials.map(k => k.path!))]), keys.length > 0 && tr('Changed while the app was at work on its own: {0}. The text from before is back. If you saved it in these minutes, save it once more.', [names(keys)])].filter(Boolean).join(' ')}</span>
        {list.undo && !list.closed && <Btn size="sm" disabled={busy} onClick={() => act('back', { n: -1 })}>{tr('Undo')}</Btn>}</div>}
      {list && needs.length > 0 && <><h3>{tr('Needs you')}</h3>{goal?.asks?.map(a => <GoalAskCard key={a.id} chatId={chatId} ask={a}/>)}<ul>{needs.map(g => <Row key={g.seq} g={g} list={list} {...all}/>)}</ul></>}
      {list && missed.length > 0 && <><h3>{tr('Not reached')}</h3><ul>{missed.map(g => <Row key={g.seq} g={g} list={list} {...all}/>)}</ul></>}
      {list && needs.length + missed.length > 0 && <h3>{tr(list.start === null ? 'Goals' : 'Saved versions of this folder')}</h3>}
      {list && <ul>
        {rows.filter(g => !needs.includes(g) && !missed.includes(g)).map(g => <Row key={g.seq} g={g} list={list} {...all}/>)}
        {list.start !== null && <li className="goalpage__row"><div className="goalpage__line"><strong className="goalpage__goal">{tr('Before the start')}</strong>
          {list.at !== list.start && !list.closed && <Btn size="sm" disabled={busy} onClick={() => act('back', { n: list.start })}>{tr('Go back to this')}</Btn>}</div></li>}
      </ul>}
      {!!list?.older && <Btn size="sm" onClick={() => setWhole(true)}>{tr('Show {0} more', [list.older])}</Btn>}
      {!!run?.next.length && <><h3>{tr('Next')}</h3><ol>{run.next.map(x => <li key={x.seq} value={x.seq} dir="auto">{x.text}</li>)}</ol></>}
      {mine.length > 0 && <><h3>{tr('Texts of yours that went back')}</h3><ul>{mine.map(r => <TakenText key={r.id} r={r} {...all}/>)}</ul>{!!list?.more && <Btn size="sm" onClick={() => setWhole(true)}>{tr('Show {0} more', [list.more])}</Btn>}</>}
      {list && !run?.unsaved && <NotSaved left={list.left}/>}
    </div>
  </Dialog>;
}

const NotSaved = ({ left }: { left: Versions['left'] | undefined }) => <p className="small muted">{tr('No going back covers .git, installed packages, key files such as .env, files over 20 MB, folders with more than 100 MB or 20,000 new files, and what lies outside the folder.')}{left?.files.length ? <> <bdi>{names(left.files.map(f => `${f.path} (${tr(LEFT[f.why] ?? f.why)})`), left.more)}</bdi></> : null}</p>;

/** GET /api/goal/card. check: the command that tests this project. no: why no goal can start now. unsaved: why the folder cannot be saved (null = it can, undefined = not known). versions: there are some that no bar leads to. */
interface Card { folder: string; check: string; left: Versions['left']; no: string | null; open: boolean; looks?: boolean; unsaved?: string | null; versions?: boolean }
const THEN = { stop: 'Stop', look: 'Look for the next improvement', better: 'Make it better until I stop it' };
/** Kept until the host has taken the goal, without the ticks. No check: the person has not touched that field, and the command of the project stands there. */
type Draft = Omit<GoalDraft, 'check'> & { check?: string };
const drafts = new Map<string, Draft>();

/** It makes the words that a person would type behind /goal: there is one way in. */
function StartGoal({ chatId, mode, start }: { chatId: string; mode: string; start: (line: string, accepted: () => void) => unknown }) {
  const [draft, setDraft] = useState<Draft>(drafts.get(chatId) ?? { wish: '', more: '', rules: '' }), [card, setCard] = useState<Card>(), [problem, setProblem] = useState(''), [busy, setBusy] = useState<'start' | 'try' | ''>('');
  const [tried, setTried] = useState<AppLine | null>(null), [may, setMay] = useState({ edits: false, check: false }), [then, setThen] = useState<keyof typeof THEN>(goalOf(chatId)?.run?.seek ?? 'stop'), [again, setAgain] = useState(goalOf(chatId)?.run?.again !== false), ime = useImeKeys();
  const chat = useAsk(chatId), ask = { ...chat, mode }, check = draft.check ?? card?.check ?? '', type = (x: Partial<GoalDraft>) => { const next = { ...draft, ...x }; drafts.set(chatId, next); setDraft(next); };
  useEffect(() => {
    let here = true;
    api.get<Card>('/api/goal/card?' + new URLSearchParams(ask)).then(c => { if (here) { setCard(c); setProblem(''); } }, e => { if (here) setProblem(errorText(e)); });
    return () => { here = false; };
  }, [chatId, mode, chat.workspaceId]);
  const ready = !!draft.wish.trim() && !busy && !card?.no;
  const go = async () => {
    if (!ready) return;
    setBusy('start');
    let taken = false;
    const mine = drafts.get(chatId), line = goalLine({ ...draft, check }), rights = { edits: may.edits, check: may.check && !!check.trim() };
    try {
      if (mode === 'manual' || card?.looks) await api.post('/api/goal/rights', { chatId, text: line.slice('/goal '.length), ...rights, ...(mode !== 'manual' && { seek: then, again }) });
      await start(line, () => { taken = true; closeGoals(); });
      if (taken && drafts.get(chatId) === mine && !getState().sessions.find(s => s.id === chatId)?.messages.at(-1)?.error) drafts.delete(chatId);
    } catch (e) { pushToast('error', tr('Nothing was changed'), plainError(e)); } finally { setBusy(''); }
  };
  const tryIt = async () => { setBusy('try'); setTried(null); try { setTried(await api.post<AppLine>('/api/goal/try', { ...ask, check })); } catch (e) { setTried({ text: plainError(e), key: '' }); } finally { setBusy(''); } };
  const keys = (sends: boolean) => (e: KeyboardEvent) => { if (!ime.owns(e) && e.key === 'Enter' && (e.ctrlKey || e.metaKey || (sends && !e.shiftKey))) { e.preventDefault(); void go(); } };
  const field = (name: 'wish' | 'more' | 'rules', label: string, rows: number, hint = '') => <label className="input-field"><span>{label}</span>
    <textarea className="st-input" dir="auto" rows={rows} value={draft[name]} readOnly={busy === 'start'} placeholder={hint} autoFocus={name === 'wish'} {...ime.events} onKeyDown={keys(name === 'wish')} onChange={e => type({ [name]: e.target.value })}/></label>;
  return <Dialog open sheet title={tr(card?.open ? 'Add a goal' : 'Start a goal')} onClose={closeGoals} actions={<><Btn onClick={closeGoals}>{tr('Cancel')}</Btn><Btn variant="primary" disabled={!ready} onClick={() => void go()}>{tr('Start')}</Btn></>}>
    <div className="goalpage goalpage--start">
      {(problem || card?.no) && <p role="alert">{problem ? plainError(problem) : tr(card!.no!)}</p>}
      {field('wish', tr('What should be reached?'), 2)}
      {field('more', tr('More goals, one in each line'), 2)}
      <label className="input-field"><span>{tr('Check: a command that passes when it is done')}</span>
        <span className="goalpage__check"><input className="st-input" dir="ltr" spellCheck={false} value={check} readOnly={busy === 'start'} {...ime.events} onKeyDown={keys(true)} onChange={e => { setTried(null); type({ check: e.target.value }); }}/>
          {!card?.open && mode === 'bypass' && <Btn disabled={!check.trim() || !!busy || !!card?.no} onClick={() => void tryIt()}>{tr(busy === 'try' ? 'Running…' : 'Try it')}</Btn>}</span></label>
      <p className="small muted" role="status">{tried ? sayLines(tried.text, [tried]) : check.trim() ? '' : tr('No check. The app then says "Please look" instead of "Reached".')}</p>
      {field('rules', tr('Rules for every goal, one in each line'), 2)}
      {mode === 'manual' && (['edits', 'check'] as const).map(k => <label key={k} className="goalpage__may small"><input type="checkbox" checked={may[k]} disabled={k === 'check' && !check.trim()} onChange={e => { setMay({ ...may, [k]: e.target.checked }); }}/><span>{tr(RIGHT[k])}</span></label>)}
      {card?.looks && !card.unsaved && <label className="goalpage__may small"><input type="checkbox" checked={again} onChange={e => { setAgain(e.target.checked); }}/><span>{tr('Go through each goal once more when it is done')}</span></label>}
      {card?.looks && !card.unsaved && <fieldset className="goalpage__then small"><legend>{tr('When the list is done')}</legend>{(Object.keys(THEN) as (keyof typeof THEN)[]).map(k => <label key={k} className="goalpage__may"><input type="radio" name="goal-then" checked={then === k} onChange={() => { setThen(k); }}/><span>{tr(THEN[k])}</span></label>)}{then !== 'stop' && <p className="muted">{tr('Each find is a goal with a saved version of its own. When nothing more is found, the app rests and costs nothing.')}</p>}</fieldset>}
      {card && <p className="small">{tr('The goals work in {0}.', [card.folder])}{card.unsaved === null && ' ' + tr('The folder is saved before the first one, so you can go back.')}{card.unsaved && ' ' + tr('No version of this folder is saved: {0}', [tr(card.unsaved)])}</p>}
      {!card?.unsaved && <NotSaved left={card?.left}/>}
      {card?.versions && <p><Btn size="sm" variant="ghost" onClick={() => openGoals(chatId, false)}>{tr('Saved versions of this folder')}</Btn></p>}
    </div>
  </Dialog>;
}

export function GoalPage({ chatId, card, mode, start }: { chatId: string; card: boolean; mode: string; start: (line: string, accepted: () => void) => unknown }) {
  const goal = useGoal(chatId, false);
  return !card ? <GoalEnds chatId={chatId} goal={goal}/> : <StartGoal chatId={chatId} mode={mode} start={start}/>;
}
