import { tr } from '../lib/i18n';
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Empty, ErrorNotice, Icon, IconBtn, Seg } from './ui';
import { FileCollection, emptyView } from './FileCollection';
import { FILES_ID, type ChatFile } from '../lib/file-index';
import { CopyBtn, CopyMenuItem } from './CopyBtn';
import { PreviewMarkdown } from './PreviewMarkdown';
import { SyntaxCode } from './SyntaxCode';
import { TablePreview } from './TablePreview';
import { artifactFilename, safePreviewUrl, type PreviewArtifact } from '../lib/artifacts';
import { clampMenuPoint, revealArtifactTarget, revealLabel, revealTargetOf } from '../lib/artifact-reveal';
import { api } from '../lib/client';
import { codeLanguageLabel } from '../lib/code-language';
import { fileAction } from '../lib/deliverables';
import { measureFrame } from '../lib/overlay-place';
import { previewVersion } from '../lib/preview-merge';
import { plainError, pushToast } from '../lib/store';

const PdfPreview = lazy(() => import('./PdfPreview'));

function countLines(value: string): number {
    if (!value) return 0;
    let lines = value.endsWith('\n') ? 0 : 1;
    for (let n = value.indexOf('\n'); n !== -1; n = value.indexOf('\n', n + 1)) lines++;
    return lines;
}

function artifactBadgeLabel(item: PreviewArtifact, filename: string): string {
    if (item.kind === 'website') {
        return item.content !== undefined || item.url?.startsWith('/') ? 'HTML' : 'Website';
    }
    if (item.kind === 'markdown') return 'Markdown';
    if (item.kind === 'table') return 'Table';
    if (item.kind === 'image') return 'Image';
    if (item.kind === 'pdf') return 'PDF';
    if (item.kind === 'video') return 'Video';
    if (item.kind === 'audio') return 'Audio';
    const ext = filename.includes('.') ? filename.split('.').at(-1) ?? '' : '';
    const lang = ext ? codeLanguageLabel(ext) : '';
    return lang && lang !== ext ? lang : ext ? ext.toUpperCase() : 'Code';
}

function PreviewLoading({ label }: { label: string }) {
    return <div className="preview-state" role="status">
        <Icon name="file" size={24}/>{label}
        <div className="preview-lines" aria-hidden="true"><i/><i/><i/></div>
    </div>;
}

function ImagePreview({ title, url, actual, onRetry }: { title: string; url: string; actual: boolean; onRetry: () => void }) {
    const [state, setState] = useState<'loading' | 'loaded' | 'failed'>('loading');
    if (state === 'failed') return <div className="preview-state">
        <ErrorNotice message="Couldn’t load this image." action="Retry" onRetry={onRetry}/>
    </div>;
    return <div className="image-preview" data-size={actual ? 'actual' : 'fit'}>
        {state === 'loading' && <div className="preview-state" role="status"><Icon name="image" size={26}/>{tr('Loading…')}</div>}
        <img src={url} alt={title} hidden={state === 'loading'} onLoad={() => setState('loaded')} onError={() => setState('failed')}/>
    </div>;
}

function Player({ item, url }: { item: PreviewArtifact; url: string }) {
    const [error, setError] = useState(false);
    const poster = item.poster ? safePreviewUrl(item.poster) : null;
    return <div className="file-player">
        {error ? <ErrorNotice message="Could not play this file." next="Check the file and media format."
            action="Retry" onRetry={() => setError(false)}/> : item.kind === 'audio' ?
            <audio src={url} controls preload="none" aria-label={item.title} onError={() => setError(true)}/> :
            <video src={url} poster={poster ?? undefined} controls playsInline preload="none" aria-label={item.title} onError={() => setError(true)}/>}
    </div>;
}

export function ArtifactPanel({ items, selected, inline, files, sessionId, onPreview, onJump, onRemovePreview }: {
    files: ChatFile[];
    sessionId?: string;
    onPreview: (item: PreviewArtifact) => void;
    onJump: (messageId: string) => void;
    onRemovePreview?: (id: string) => void;
    items: PreviewArtifact[];
    selected: string | null;
    inline: boolean;
}) {
    const view = useMemo(emptyView, [sessionId]);
    const collection = selected === FILES_ID;
    const current = items.find(a => a.id === selected);
    // What the text loading depends on: the file's identity and its content version, not the object (the chat hands over new objects often).
    const version = useMemo(() => current ? previewVersion(current) : '', [current]);
    // Associate the response with its file, so a slow request can never put the previous file
    // under a new tab's title or leave its contents on the Copy button.
    const [result, setResult] = useState<{ key: string; text?: string; error?: string } | null>(null);
    const [mode, setMode] = useState<'preview' | 'source'>('preview');
    const [revision, setRevision] = useState(0);
    const [imageSize, setImageSize] = useState('fit');
    const [wrap, setWrap] = useState(false);
    const [ctxMenu, setCtxMenu] = useState<{ left: number; top: number; selection: string } | null>(null);
    const ctxMenuRef = useRef<HTMLDivElement>(null);
    const url = current?.url ? safePreviewUrl(current.url) : null;
    const key = useMemo(() => JSON.stringify([current?.id, version, revision]), [current?.id, version, revision]);
    const readText = current && ['markdown', 'code', 'table'].includes(current.kind);
    const needsText = current?.content === undefined && (readText || (current?.kind === 'website' && current.url?.startsWith('/')));

    // Updating a file in place preserves the selected view.
    useEffect(() => {
        setMode('preview');
        setImageSize('fit');
        setWrap(false);
        setCtxMenu(null);
    }, [current?.id]);

    useEffect(() => {
        if (!ctxMenu) return;
        ctxMenuRef.current?.querySelector<HTMLElement>('[role="menuitem"]:not(:disabled)')?.focus();
        const close = () => setCtxMenu(null);
        const onPointerDown = (e: PointerEvent) => {
            if (!ctxMenuRef.current?.contains(e.target as Node)) close();
        };
        const onKeyDown = (e: KeyboardEvent) => {
            if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
        };
        document.addEventListener('pointerdown', onPointerDown, true);
        window.addEventListener('keydown', onKeyDown, true);
        window.addEventListener('resize', close);
        window.addEventListener('scroll', close, true);
        return () => {
            document.removeEventListener('pointerdown', onPointerDown, true);
            window.removeEventListener('keydown', onKeyDown, true);
            window.removeEventListener('resize', close);
            window.removeEventListener('scroll', close, true);
        };
    }, [ctxMenu]);

    useEffect(() => {
        if (!needsText || !url) {
            setResult(null);
            return;
        }
        const abort = new AbortController();
        fetch(url, { signal: abort.signal, credentials: 'omit' }).then(r => {
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            return r.text();
        }).then(content => {
            if (abort.signal.aborted) return;
            setResult(content.length > 500000 ? { key, error: 'This text file is too large to preview.' } : { key, text: content });
        }).catch(e => {
            if (!abort.signal.aborted) setResult({ key, error: e.message });
        });
        return () => abort.abort();
    }, [current?.id, version, revision]);

    // A closed panel leaves with a short slide instead of vanishing (a bare shell; the page itself is already gone).
    const hadCurrent = useRef(false);
    const [leaving, setLeaving] = useState(false);
    useEffect(() => {
        if (current || collection) { hadCurrent.current = true; setLeaving(false); return; }
        if (!hadCurrent.current || !inline) return;
        hadCurrent.current = false;
        if (matchMedia('(prefers-reduced-motion: reduce)').matches || document.documentElement.dataset.motion === 'reduced') return;
        setLeaving(true);
        // The leaving shell takes the 460 ms step of the motion scale (liquid.css); it is removed just after.
        const timer = setTimeout(() => setLeaving(false), 520);
        return () => clearTimeout(timer);
    }, [!!current, inline, collection]);

    const response = result?.key === key ? result : null;
    const text = readText || current?.kind === 'website' ? current?.content ?? response?.text ?? '' : '';
    const canToggleHtmlSource = current?.kind === 'website' && text.length > 0;
    const canToggleMarkdownSource = current?.kind === 'markdown' && text.length > 0;
    const isCodeView = current?.kind === 'code' || ((canToggleHtmlSource || canToggleMarkdownSource) && mode === 'source');
    const lineCount = useMemo(() => isCodeView ? countLines(text) : 0, [isCodeView, text]);

    useEffect(() => {
        if (current && view.lastId === current.id) document.getElementById('artifact-content')?.focus({ preventScroll: true });
    }, [current?.id, view]);

    if (collection) return <FileCollection key={sessionId} sessionId={sessionId} files={files} onPreview={onPreview} onJump={onJump} onRemovePreview={onRemovePreview} view={view}/>;
    if (!current)
        return leaving ? <aside className="artifact-panel" data-leaving="true" aria-hidden="true"/> : null;

    const loading = needsText && url && !response;
    const error = needsText && response?.error;
    const source = files.find(f => f.id === selected);
    const revealTarget = revealTargetOf(current, source, sessionId);
    const revealActionLabel = revealLabel();
    const runReveal = () => {
        if (!revealTarget) return;
        void revealArtifactTarget(revealTarget, {
            openChatFolder: (sid, p) => fileAction.open(sid, p, 'folder'),
            revealExample: p => api.post('/api/artifacts/open', { action: 'reveal', path: p }),
        }).catch(e => {
            pushToast('error', tr('Couldn’t open folder'), plainError(e));
        });
    };
    const runOpenDefault = () => {
        if (revealTarget?.kind !== 'chat-file') return;
        void fileAction.open(revealTarget.sessionId, revealTarget.path, 'app').catch(e => {
            pushToast('error', tr('Couldn’t open folder'), plainError(e));
        });
    };
    const filename = artifactFilename(current);
    const kindBadge = artifactBadgeLabel(current, filename);
    const metaDetail = loading ? tr('Loading…') : lineCount > 1 ? tr('{0} lines', [lineCount]) : filename;
    const retry = () => setRevision(v => v + 1);

    const copyLabel = current.kind === 'markdown' ? 'Markdown' : current.kind === 'table' ? 'CSV' : 'Code';
    // The file service may supply only its first 500 rows. Only promise the
    // original when the GUI actually holds the whole document.
    const tableCopy = current.id.startsWith('file:') ? 'Copy preview CSV' : 'Copy original';
    const copyTitle = current.kind === 'markdown' ? 'Copy markdown' : current.kind === 'table' ? tableCopy : 'Copy code';

    return <aside className="artifact-panel" aria-label={tr("{0} preview", [current.kind])}>
        <div className="artifact-subbar" role="toolbar" aria-label={tr("Preview file actions")}>
            <div className="artifact-subbar__meta">
                <span className="artifact-kind-badge">{source?.origin === 'preview' ? tr('Preview only · Not sent') : tr(kindBadge)}</span>
                <span className="artifact-subbar__detail" title={filename}>{metaDetail}</span>
            </div>
            <div className="artifact-subbar__actions">
                {source?.messageId && <IconBtn name="chat" title={tr('Go to message')} size={15} onClick={() => onJump(source.messageId!)}/>}
                {tr(canToggleHtmlSource ? (
                    <Seg ariaLabel={tr("Preview")} value={mode} options={[{ value: 'preview', label: 'Preview' }, { value: 'source', label: 'Code' }]} onChange={setMode}/>
                ) : canToggleMarkdownSource ? (
                    <Seg ariaLabel={tr("Markdown view")} value={mode} options={[{ value: 'preview', label: 'Read' }, { value: 'source', label: 'Source' }]} onChange={setMode}/>
                ) : current.kind === 'image' ? (
                    <Seg ariaLabel={tr("Image")} value={imageSize} options={[{ value: 'fit', label: 'Fit' }, { value: '1', label: '100%' }]} onChange={setImageSize}/>
                ) : null)}
                {tr(isCodeView && text ? (
                    <button type="button" className={`st-btn st-btn--icon st-code__wrap${wrap ? ' is-on' : ''}`} data-open={wrap || undefined} aria-pressed={wrap} aria-label={tr(wrap ? 'Unwrap lines' : 'Wrap lines')} title={tr(wrap ? 'Unwrap lines' : 'Wrap lines')} onClick={() => setWrap(v => !v)}><Icon name="layers" size={15}/></button>
                ) : null)}
                {tr(text ? (
                    <CopyBtn key={key} text={text} label={copyLabel} title={copyTitle} size={14} showLabel buttonLabel={current.kind === 'table' ? tableCopy : 'Copy'} className="artifact-subbar__copy" disabled={!!loading || !!error}/>
                ) : null)}
                {tr(current.kind === 'website' && mode === 'preview' ? (
                    <IconBtn name="refresh" size={15} title={tr("Reload preview")} onClick={retry}/>
                ) : null)}
                {revealTarget ? (
                    <IconBtn name="folder" size={15} title={tr(revealActionLabel)} onClick={runReveal}/>
                ) : null}
                {tr(url && !url.startsWith('blob:') ? (
                    <a className="st-btn st-btn--icon" href={url} target="_blank" rel="noreferrer" aria-label={tr("Open outside preview")} title={tr("Open outside preview")}><Icon name="link" size={15}/></a>
                ) : null)}
            </div>
        </div>
        <div key={current.id} id="artifact-content" role="tabpanel" aria-labelledby="current-preview-tab" className="artifact-content" tabIndex={0}
            onContextMenu={e => {
                if (e.shiftKey || (!revealTarget && !text)) return;
                e.preventDefault();
                const sel = window.getSelection()?.toString() ?? '';
                const { scale, viewport } = measureFrame();
                const pos = clampMenuPoint(e.clientX / scale, e.clientY / scale, { width: viewport.width / scale, height: viewport.height / scale });
                setCtxMenu({ left: pos.left, top: pos.top, selection: sel });
            }}>
            {tr(!url && current.content === undefined ? (
                <div className="preview-state"><ErrorNotice message="This file cannot be opened."/></div>
            ) : current.kind === 'pdf' ? (
                url ? <Suspense fallback={<PreviewLoading label={tr("Opening PDF viewer…")}/>}>
                    <PdfPreview key={key} url={url} onRetry={retry}/>
                </Suspense> : <div className="preview-state"><ErrorNotice message="No PDF to display."/></div>
            ) : current.kind === 'image' ? (
                url ? <ImagePreview key={key} title={current.title} url={url} actual={imageSize === '1'} onRetry={retry}/> :
                    <div className="preview-state"><ErrorNotice message="Couldn’t load this image."/></div>
            ) : current.kind === 'video' || current.kind === 'audio' ? (
                url ? <Player key={key} item={current} url={url}/> :
                    <div className="preview-state"><ErrorNotice message="This file cannot be played."/></div>
            ) : loading ? (
                <PreviewLoading label={tr("Loading document…")}/>
            ) : error ? (
                <div className="preview-state">{error === 'This text file is too large to preview.' ?
                    <ErrorNotice message={error}/> : <ErrorNotice message={error === 'HTTP 404' ? 'This file is no longer available.' : 'Could not read this file.'}
                        next={error === 'HTTP 404' ? 'Check whether it was moved or deleted.' : undefined} detail={error} action="Retry" onRetry={retry}/>}</div>
            ) : (readText || current.content !== undefined) && !text ? (
                <div className="preview-state"><Empty icon="file" title="This file is empty."/></div>
            ) : current.kind === 'website' ? (
                mode === 'source' && text ? (
                    <div className="st-code st-code--panel"><SyntaxCode text={text} language="html" lineNumbers wrap={wrap}/></div>
                ) : (
                    <iframe key={`${current.id}-${revision}-${version}`} title={current.title} src={current.content ? undefined : url ?? undefined} srcDoc={current.content} sandbox="allow-scripts allow-pointer-lock" referrerPolicy="no-referrer"/>
                )
            ) : current.kind === 'code' ? (
                <div className="st-code st-code--panel"><SyntaxCode text={text} filename={filename} lineNumbers wrap={wrap}/></div>
            ) : current.kind === 'table' ? (
                <TablePreview key={current.id} text={text} draft={source?.origin === 'draft'}/>
            ) : mode === 'source' ? (
                <div className="st-code st-code--panel"><SyntaxCode text={text} language="markdown" lineNumbers wrap={wrap}/></div>
            ) : (
                <article className="document-markdown" dir="auto"><PreviewMarkdown text={text}/></article>
            ))}
        </div>
        {ctxMenu && typeof document !== 'undefined' && createPortal(
            <div ref={ctxMenuRef} className="menu" role="menu" aria-label={tr('Preview file actions')}
                style={{ left: ctxMenu.left, top: ctxMenu.top, zIndex: 'var(--layer-popover)', width: 220 }}
                onKeyDown={e => {
                    const nodes = Array.from(ctxMenuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not(:disabled)') ?? []);
                    const at = nodes.indexOf(document.activeElement as HTMLElement);
                    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                        e.preventDefault();
                        nodes[(at + (e.key === 'ArrowDown' ? 1 : -1) + nodes.length) % nodes.length]?.focus();
                    }
                }}>
                {revealTarget && <button type="button" role="menuitem" className="menu__item" onClick={() => { setCtxMenu(null); runReveal(); }}>
                    <Icon name="folder" size={15}/>{tr(revealActionLabel)}
                </button>}
                {revealTarget?.kind === 'chat-file' && <button type="button" role="menuitem" className="menu__item" onClick={() => { setCtxMenu(null); runOpenDefault(); }}>
                    <Icon name="link" size={15}/>{tr('Open in default app')}
                </button>}
                {ctxMenu.selection ? <CopyMenuItem text={ctxMenu.selection} label={copyLabel} onClose={() => setCtxMenu(null)}>Copy selection</CopyMenuItem>
                    : text ? <CopyMenuItem text={text} label={copyLabel} onClose={() => setCtxMenu(null)}>{copyTitle}</CopyMenuItem> : null}
            </div>,
            document.body,
        )}
    </aside>;
}
