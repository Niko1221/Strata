import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { currentLanguage, tr } from '../lib/i18n';
import { deliveryFolder, dirOf, fileAction, fileParts, fileSize, fileTypeLabel, mainResult, previewOf, rawUrlOf, rootOf, type ActivityGroup, type Deliverable } from '../lib/deliverables';
import { useChatFolder } from '../lib/chat-folder';
import type { PreviewArtifact } from '../lib/artifacts';
import { browserTabId, useBrowserView } from '../lib/browser-view';
import { draftSize, groupFromDraft } from '../lib/draft-view';
import type { ToolDraft } from '../lib/types';
import { getState, pushToast } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { FloatingMenu } from './FloatingMenu';
import { CopyMenuItem } from './CopyBtn';
import { Icon } from './ui';
import { useSelectedPreviewId } from '../lib/code-preview';
import { SearchField, useListWindow } from './ListTools';
import { groupSentence } from '../lib/group-line';

const problem = (title: string, e: unknown) => pushToast('error', tr(title), plainFailureText(e instanceof Error ? e.message : String(e)).message);

/** A line's numbers ("+225 −0") shown as a pair of small figures; the sentence itself stays plain grey. */
export function Plusminus({ added, removed }: { added: number; removed: number }) {
  return <span className="pm" aria-label={tr('{0} lines added, {1} removed', [added, removed])}><span className="pm__a">+{added}</span><span className="pm__d">−{removed}</span></span>;
}

// Ignore late responses after another preview request or a change of conversation.
let lastPreview = 0;
const showOf = (file: { path: string; name: string }, sessionId: string, onPreview: (a: PreviewArtifact) => void, kind?: string) => {
  const request = ++lastPreview;
  const isCurrent = () => request === lastPreview && sessionId === getState().activeSession;
  return previewOf(sessionId, file).then(item => { if (isCurrent()) onPreview(item); }, e => {
    if (!isCurrent()) return;
    // A file with no preview opens in its own app instead.
    if (kind === 'other') return fileAction.open(sessionId, file.path, 'app').catch(err => problem('The file was not opened', err));
    return problem('The file has no preview', e);
  });
};

/** One file the assistant made or changed: its type, name and size, and Open (in the file's own app or the browser) with a menu for the other things to do with it, among them Open in sidebar. */
export function FileCard({ file, sessionId, onPreview }: { file: Deliverable; sessionId: string; onPreview: (a: PreviewArtifact) => void }) {
  const more = useRef<HTMLButtonElement>(null);
  const [menu, setMenu] = useState(false), [pending, setPending] = useState<'preview' | 'open' | null>(null);
  const selected = useSelectedPreviewId() === `file:${file.path}`;
  const run = async (fn: () => Promise<unknown>, failed: string, action: 'open' | 'preview' = 'open') => {
    if (pending) return;
    setMenu(false);
    setPending(action);
    try { await fn(); } catch (e) { problem(failed, e); } finally { setPending(null); }
  };
  const openInApp = () => void run(() => fileAction.open(sessionId, file.path, 'app'), 'The file was not opened');
  const dir = dirOf(file.path);
  if (file.status === 'deleted') return <div className="fcard" data-kind={file.kind}>
    <span className="fcard__type">{fileTypeLabel(file)}</span>
    <span className="fcard__name"><strong title={file.path}>{file.name}</strong><span>{dir ? <><em className="fcard__dir">{dir}</em> · </> : null}{tr('File deleted')}</span></span>
  </div>;
  return <div className="fcard" data-kind={file.kind} data-selected={selected || undefined} aria-busy={!!pending}>
    <span className="fcard__type">{fileTypeLabel(file)}</span>
    <span className="fcard__name"><button type="button" className="fcard__link" aria-disabled={!!pending} title={file.path} aria-label={tr("Open {0}", [file.name])} onClick={openInApp}><strong>{file.name}</strong></button><span>{dir ? <><em className="fcard__dir">{dir}</em> · </> : null}{fileSize(file.size)}{file.lines !== null && (file.added || file.removed) ? <> · <Plusminus added={file.added} removed={file.removed}/></> : null}</span></span>
    {file.kind !== 'other' && <button type="button" className="fcard__preview" aria-current={selected || undefined} aria-disabled={!!pending} aria-busy={pending === 'preview'}
      title={tr("Open in sidebar")} aria-label={tr("Open {0} in sidebar", [file.name])}
      onClick={() => void run(() => showOf(file, sessionId, onPreview, file.kind), 'The file has no preview', 'preview')}>
      <Icon name={pending === 'preview' ? 'refresh' : 'panel'} size={14}/><span>{tr("Preview")}</span>
    </button>}
    <span className="fcard__split">
      <button type="button" className="fcard__open" aria-disabled={!!pending} aria-busy={pending === 'open'} onClick={openInApp}>{tr("Open")}</button>
      <button ref={more} type="button" className="fcard__more" disabled={!!pending} aria-haspopup="menu" aria-expanded={menu} aria-label={tr("More ways to open {0}", [file.name])} onClick={() => setMenu(v => !v)}><Icon name="chevron" size={14} className="fcard__chev"/></button>
    </span>
    {tr(menu ? <FloatingMenu anchor={more.current} title={tr("File actions")} width={220} onClose={() => setMenu(false)}>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); void showOf(file, sessionId, onPreview, file.kind); }}><Icon name="panel"/>{tr("Open in sidebar")}</button>
      <button role="menuitem" className="menu__item" onClick={() => void run(() => fileAction.open(sessionId, file.path, 'folder'), 'The folder was not opened')}><Icon name="folder"/>{tr("Show in folder")}</button>
      <CopyMenuItem text={() => fileAction.fullPath(sessionId, file.path)} label="Path" onClose={() => setMenu(false)}>Copy path</CopyMenuItem>
      <button role="menuitem" className="menu__item" onClick={() => void run(async () => { await fileAction.attach(sessionId, file.path); pushToast('info', tr('Attached to your next message'), file.name); }, 'The file was not attached')}><Icon name="attach"/>{tr("Attach as context")}</button>
    </FloatingMenu> : null)}
  </div>;
}

/** "Edited N files": each with its lines added and removed, and the total under See all. */
export function EditedFiles({ files, sessionId, onPreview }: { files: Deliverable[]; sessionId: string; onPreview: (a: PreviewArtifact) => void }) {
  const [all, setAll] = useState(false);
  const textual = files.filter(f => f.lines !== null);
  if (textual.length < 2 || textual.every(f => f.added === 0 && f.removed === 0)) return null;
  const shown = all ? textual : textual.slice(0, 3);
  const added = textual.reduce((n, f) => n + f.added, 0), removed = textual.reduce((n, f) => n + f.removed, 0);
  return <div className="edited">
    <div className="edited__head"><b>{tr('Edited {0} files', [textual.length])}</b></div>
    {shown.map(f => { const dir = dirOf(f.path); return <button type="button" className="edited__row" key={f.path} title={f.path} onClick={() => void showOf(f, sessionId, onPreview, f.kind)}><Icon name="file" size={16}/><span className="edited__fname">{f.name}</span>{dir ? <span className="edited__fdir">{dir}</span> : null}<Plusminus added={f.added} removed={f.removed}/></button>; })}
    {textual.length > 3 || all ? <button type="button" className="edited__row edited__row--all" onClick={() => setAll(v => !v)}><span>{tr(all ? 'Show fewer' : 'See all')}</span><Plusminus added={added} removed={removed}/></button> : null}
  </div>;
}

/** The files under a finished answer. */
export function ResultFiles({ files, answer, sessionId, onPreview, incomplete = false }: { files: Deliverable[]; answer: string; sessionId: string; onPreview: (a: PreviewArtifact) => void; incomplete?: boolean }) {
  return <div className="deliverables">{fileParts(files).map(part => part.compact
    ? <FilesSummary key={part.files[0].status} files={part.files} answer={answer} sessionId={sessionId} onPreview={onPreview} incomplete={incomplete}/>
    : part.files.map(f => <FileCard key={f.path} file={f} sessionId={sessionId} onPreview={onPreview}/>))}</div>;
}

/**
 * A run that made many files (379 after one stopped agent run) as one compact block instead of a card per file: where the result was delivered, the folder the
 * chat works in, and the count ("379 files") that opens the full list. The list is closed by default, scrolls inside the block, and every row is a button.
 */
export function FilesSummary({ files, answer, sessionId, onPreview, incomplete = false }: { files: Deliverable[]; answer: string; sessionId: string; onPreview: (a: PreviewArtifact) => void; incomplete?: boolean }) {
  const [open, setOpen] = useState(false), id = useId(), folder = useChatFolder(sessionId);
  const [query, setQuery] = useState(''), [pending, setPending] = useState<string | null>(null);
  const term = query.trim().toLowerCase();
  const list = useListWindow(term);
  const words = term.split(/\s+/);
  const matches = !open || !term ? files : files.filter(f => {
    const full = f.path.toLowerCase();
    return words.every(word => full.includes(word));
  });
  const delivery = useMemo(() => deliveryFolder(files, answer), [files, answer]);
  const deleted = files[0]?.status === 'deleted';   // a list of deleted files was delivered nowhere
  const primary = useMemo(() => (!incomplete && !deleted ? mainResult(files, answer) : null), [files, answer, incomplete, deleted]);
  const rootPath = folder?.path ?? rootOf(files[0]), rootName = folder?.name ?? (rootPath.split(/[\\/]/).filter(Boolean).at(-1) ?? '');
  const added = files.reduce((n, f) => n + f.added, 0), removed = files.reduce((n, f) => n + f.removed, 0);
  const openFolder = (path: string) => void fileAction.open(sessionId, path, 'app').catch(err => problem('The folder was not opened', err));
  const places: { key: string; label: string; name: string; full: string; open: string }[] = [];
  const placeLabel = incomplete ? 'Saved in' : 'Delivered to';
  if (delivery) places.push({ key: 'delivered', label: placeLabel, name: delivery, full: rootPath ? `${rootPath}/${delivery}` : delivery, open: delivery });
  if (rootPath && !deleted) places.push({ key: 'working', label: delivery ? 'Working folder' : placeLabel, name: rootName, full: rootPath, open: rootPath });
  return <>{primary ? <FileCard file={primary} sessionId={sessionId} onPreview={onPreview}/> : null}<section ref={list.root} className="fsum" aria-label={tr("Files")}>
    {places.length ? <ul className="fsum__places">{places.map(p => <li key={p.key}>
      <Icon name="folder" size={16}/><span className="fsum__label">{tr(p.label)}</span><button type="button" className="fsum__name fsum__link" title={p.full} aria-label={tr("Open {0}", [p.name])} onClick={() => openFolder(p.open)}>{p.name}</button>
      <button type="button" className="fsum__open" aria-label={tr("Open {0}", [p.name])} onClick={() => openFolder(p.open)}>{tr("Open")}</button>
    </li>)}</ul> : null}
    <button type="button" className="fsum__toggle" aria-expanded={open} aria-controls={id} onClick={() => setOpen(v => !v)}>
      <Icon name="chevron" size={14} className="fsum__chev"/><span>{tr(deleted ? '{0} files deleted' : '{0} files', [files.length.toLocaleString()])}</span>{added || removed ? <Plusminus added={added} removed={removed}/> : null}
    </button>
    {open ? <ul className="fsum__list" id={id}>
      {files.length >= 8 && <li className="fsum__search">
        <SearchField className="file-search" label={tr("Search files")} placeholder={tr("Search files")} value={query} onChange={value => {
          setQuery(value);
          list.root.current?.querySelector('.fsum__list')?.scrollTo({ top: 0 });
        }}/>
        <span className="small muted" role="status">{matches.length} / {files.length}</span>
      </li>}
      {!matches.length && <li className="preview-state" role="status"><Icon name="search" size={22}/>{tr('No matching files')}</li>}
      {matches.slice(0, list.end).map(f => { const dir = dirOf(f.path); return <li key={f.path}>
        <button type="button" className="fsum__file" data-list-item title={f.path} disabled={f.status === 'deleted'} aria-busy={pending === f.path} onClick={() => {
          if (pending === f.path) return;
          setPending(f.path);
          void showOf(f, sessionId, onPreview, f.kind).finally(() => setPending(path => path === f.path ? null : path));
        }}>
          <span className="fsum__type">{pending === f.path ? <Icon name="refresh" size={14}/> : fileTypeLabel(f)}</span>
          <span className="fsum__fname">{f.name}</span>{dir ? <span className="fsum__dir">{dir}</span> : null}<span className="fsum__size">{f.status === 'deleted' ? tr('File deleted') : fileSize(f.size)}</span>
        </button>
      </li>; })}
      {matches.length > list.end && <li>{list.more(matches.length)}</li>}
    </ul> : null}
  </section></>;
}

/**
 * The saved skills an answer used, as one quiet line under the answer in the same style as the activity line ("Ran 2 commands, read a file"):
 * "Used 2 skills: Weekly report, Brand voice"; opened, each skill with its one-line description.
 */
export function SkillsUsed({ skills }: { skills: { name: string; description: string }[] }) {
  const [open, setOpen] = useState(false);
  if (!skills.length) return null;
  const names = skills.map(s => s.name).join(', ');
  return <div className="act" data-open={open || undefined}>
    <button type="button" className="act__line" aria-expanded={open} onClick={() => setOpen(v => !v)}>
      <Icon name="skills" size={15}/><span>{skills.length === 1 ? tr('Used 1 skill: {0}', [names]) : tr('Used {0} skills: {1}', [skills.length, names])}</span>
      <Icon name="chevron" size={14} className="act__chev"/>
    </button>
    {open ? <ul className="act__files">{skills.map(s => <li key={s.name}><span className="act__skill"><Icon name="skills" size={14}/>{s.name}{s.description ? <span className="small muted">{s.description}</span> : null}</span></li>)}</ul> : null}
  </div>;
}

export function polishEnglishActivity(text: string, uniqueFileCount = 0): string {
  if (currentLanguage() !== 'en' || !text) return text;
  let out = text
    .replace(/\bSearched a search\b/g, 'Searched files')
    .replace(/\bsearched a search\b/g, 'searched files')
    .replace(/\bSearched (\d+) searches\b/g, 'Ran $1 file searches')
    .replace(/\bsearched (\d+) searches\b/g, 'ran $1 file searches')
    .replace(/\bUsed the browser for a browser step\b/g, 'Checked in browser')
    .replace(/\bused the browser for a browser step\b/g, 'checked in browser')
    .replace(/\bUsed the browser for (\d+) browser steps\b/g, 'Checked in browser ($1 steps)')
    .replace(/\bused the browser for (\d+) browser steps\b/g, 'checked in browser ($1 steps)');
  if (uniqueFileCount === 1) {
    out = out
      .replace(/\bEdited (\d+) files\b/g, 'Made $1 edits')
      .replace(/\bedited (\d+) files\b/g, 'made $1 edits');
  }
  return out;
}

/** Compact live strip of files created or updated while a multi-step turn is still running, so the person can preview immediately. */
export function WorkingFiles({ files, sessionId, onPreview }: { files: Deliverable[]; sessionId: string; onPreview: (a: PreviewArtifact) => void }) {
  const recent = files.filter(f => f.status !== 'deleted').sort((a, b) => (b.order ?? 0) - (a.order ?? 0)).slice(0, 3);
  if (!recent.length) return null;
  return (
    <div className="working-files" role="region" aria-label={tr("Files")}>
      {recent.map(f => (
        <button
          key={f.path}
          type="button"
          className="working-file"
          title={f.path}
          onClick={() => void showOf(f, sessionId, onPreview, f.kind)}
        >
          <span className="working-file__type">{fileTypeLabel(f)}</span>
          <strong className="working-file__name">{f.name}</strong>
          <span className="working-file__size">{fileSize(f.size)}</span>
          {f.added || f.removed ? <Plusminus added={f.added} removed={f.removed}/> : null}
          {f.kind !== 'other' ? <span className="working-file__cta"><Icon name="panel" size={12}/>{tr("Preview")}</span> : null}
        </button>
      ))}
    </div>
  );
}

/** A run of tool use between two pieces of text, as one quiet line: "Ran 2 commands, read monitor.png", with a thumbnail when it touched a picture or browser. */
export function ActivityLine({ group, sessionId, onPreview }: { group: ActivityGroup; sessionId: string; onPreview: (a: PreviewArtifact) => void }) {
  const [open, setOpen] = useState(false);
  const picture = group.files.find(f => f.kind === 'image');
  const isBrowserGroup = /\bbrowser\b/i.test(group.line);
  const browserView = useBrowserView(isBrowserGroup && sessionId ? sessionId : undefined);
  const liveBrowserFrame = isBrowserGroup && browserView?.frame ? (browserView.frame.startsWith('data:') ? browserView.frame : `data:image/jpeg;base64,${browserView.frame}`) : null;
  const pinnedFrameRef = useRef<string | null>(null);
  if (liveBrowserFrame && (!group.closed || !pinnedFrameRef.current)) {
    pinnedFrameRef.current = liveBrowserFrame;
  }
  const browserFrame = isBrowserGroup ? (group.closed ? (pinnedFrameRef.current ?? liveBrowserFrame) : liveBrowserFrame) : null;
  // The host's sentence may end with the numbers ("… +225 −0"): they are drawn as figures instead.
  const sentence = polishEnglishActivity(groupSentence(group.line.replace(/\s*\+\d+\s*[−-]\s*\d+\s*$/, '')), group.files.length);
  // While the run is open this is the live step: the host's own words for it when it sends them, else the line it already had.
  const live = !group.closed;
  const singleFile = group.files.length === 1 ? group.files[0] : null;
  return <><div className="act" data-open={(open && !singleFile) || undefined} data-live={live || undefined}>
    <button
      type="button"
      className="act__line"
      aria-expanded={singleFile ? undefined : open}
      disabled={!group.files.length}
      onClick={() => {
        if (singleFile) void showOf(singleFile, sessionId, onPreview, singleFile.kind);
        else setOpen(v => !v);
      }}
    >
      <span>{live && group.live?.label ? group.live.label : sentence}</span>
      {singleFile ? (
        <span className="act__single-file" title={singleFile.path}>
          <Icon name="file" size={13}/>
          <span className="act__fname">{singleFile.name}</span>
        </span>
      ) : null}
      {live && group.live?.bytes ? <span className="act__meta">{draftSize(group.live.bytes)}{group.live.lines && group.live.lines > 1 ? <> {"\u00B7"} {tr("{0} lines", [group.live.lines])}</> : null}</span> : null}
      {group.added || group.removed ? <Plusminus added={group.added} removed={group.removed}/> : null}
      {group.files.length > 1 ? <Icon name="chevron" size={14} className="act__chev"/> : null}
      {!group.closed ? <span className="act__live" aria-hidden="true"/> : null}
    </button>
    {picture ? <button type="button" className="act__preview" aria-label={tr("Open {0} in sidebar", [picture.name])} onClick={() => void showOf(picture, sessionId, onPreview)}><img className="act__thumb" src={rawUrlOf(sessionId, picture.path)} alt="" loading="lazy"/></button> : null}
    {!picture && browserFrame ? <button type="button" className="act__preview" aria-label={tr("Open {0} in sidebar", [browserView?.title || tr('Live Browser')])} onClick={() => onPreview({ id: browserTabId(sessionId), kind: 'image', title: browserView?.title || tr('Live Browser'), url: browserFrame, at: Date.now() })}><img className="act__thumb" src={browserFrame} alt="" loading="lazy"/></button> : null}
    {open && !singleFile ? <ul className="act__files">{group.files.map(f => { const dir = dirOf(f.path); return <li key={f.path}><button type="button" title={f.path} onClick={() => void showOf(f, sessionId, onPreview, f.kind)}><Icon name="file" size={14}/><span className="act__fname">{f.name}</span>{dir ? <span className="act__fdir">{dir}</span> : null}{f.added || f.removed ? <Plusminus added={f.added} removed={f.removed}/> : null}</button></li>; })}</ul> : null}
  </div>
    {live && group.live?.output ? <p className="act__output" title={group.live.output}>{group.live.output}</p> : null}
    {live && group.live?.tail !== undefined ? <div className="act__tail" aria-hidden="true">{group.live.tail.split('\n').filter(Boolean).map((line, i) => <span key={i}>{line}</span>)}</div> : null}
  </>;
}

/** The value, at most every `ms` (a file arrives about five times a second; the eye needs two). A cleared value is shown at once. */
function useThrottled<T>(value: T, ms: number, cleared: (v: T) => boolean): T {
  const [shown, setShown] = useState(value), last = useRef(0), timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => {
    clearTimeout(timer.current);
    if (cleared(value)) { setShown(value); return; }
    const wait = Math.max(0, last.current + ms - Date.now());
    timer.current = setTimeout(() => { last.current = Date.now(); setShown(value); }, wait);
    return () => clearTimeout(timer.current);
  }, [value, ms]);
  return shown;
}

/**
 * The files (or commands) the model is writing right now, from `message.drafts`: each is one open activity line with the file's name, its growing size
 * and the last lines of its text. It draws nothing while there is nothing being written, and takes the place of the ordinary card when the call is whole.
 */
export function DraftLines({ drafts, sessionId, onPreview, compact = false }: { drafts: ToolDraft[] | undefined; sessionId: string; onPreview: (a: PreviewArtifact) => void; compact?: boolean }) {
  const shown = useThrottled(drafts, 350, v => !v?.length);
  if (!drafts?.length || !shown?.length) return null;
  return <>{shown.map(d => {
    const file = d.target ? d.target.split(/[\\/]/).filter(Boolean).at(-1) : '';
    const verb = tr(d.verb ?? (d.scope === 'shell' ? 'Running a command' : 'Writing a file'));
    const group = groupFromDraft(d, file ? `${verb} · ${file}` : verb);
    if (compact && group.live) group.live = { ...group.live, tail: undefined };
    return <ActivityLine key={d.id} group={group} sessionId={sessionId} onPreview={onPreview}/>;
  })}</>;
}
