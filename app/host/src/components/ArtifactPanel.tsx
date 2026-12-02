import { tr } from '../lib/i18n';
import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Dialog, Icon, IconBtn, Seg, type IconName } from './ui';
import { CopyBtn } from './CopyBtn';
import { PreviewMarkdown } from './PreviewMarkdown';
import { SyntaxCode } from './SyntaxCode';
import { TablePreview } from './TablePreview';
import { artifactFilename, artifactIcon, safePreviewUrl, type PreviewArtifact } from '../lib/artifacts';
import { codeLanguageLabel } from '../lib/code-language';
import { scrollBehavior } from '../lib/responsive';
import { previewVersion } from '../lib/preview-merge';

const PdfPreview = lazy(() => import('./PdfPreview'));

function countLines(value: string): number {
    if (!value) return 0;
    const trimmed = value.endsWith('\n') ? value.slice(0, -1) : value;
    return trimmed ? trimmed.split('\n').length : 1;
}

function artifactBadgeLabel(item: PreviewArtifact, filename: string): string {
    if (item.kind === 'website') {
        return item.content !== undefined || item.url?.startsWith('/') ? 'HTML' : 'Website';
    }
    if (item.kind === 'markdown') return 'Markdown';
    if (item.kind === 'table') return 'Table';
    if (item.kind === 'image') return 'Image';
    if (item.kind === 'pdf') return 'PDF';
    const ext = filename.includes('.') ? filename.split('.').at(-1) ?? '' : '';
    const lang = ext ? codeLanguageLabel(ext) : '';
    return lang && lang !== ext ? lang : ext ? ext.toUpperCase() : 'Code';
}

function hostFromUrl(rawUrl: string | null): string {
    if (!rawUrl || rawUrl.startsWith('/') || rawUrl.startsWith('blob:')) return '';
    try {
        return new URL(rawUrl).hostname.replace(/^www\./, '');
    } catch {
        return '';
    }
}

export function ArtifactPanel({ items, selected, onSelect, onClose, onCloseTab, inline }: {
    items: PreviewArtifact[];
    selected: string | null;
    onSelect: (id: string) => void;
    onClose: () => void;
    onCloseTab: (id: string) => void;
    inline: boolean;
}) {
    const current = items.find(a => a.id === selected);
    // What the text loading depends on: the file's identity and its content version, not the object (the chat hands over new objects often).
    const version = useMemo(() => current ? previewVersion(current) : '', [current]);
    const [text, setText] = useState('');
    const [error, setError] = useState('');
    const [mode, setMode] = useState<'preview' | 'source'>('preview');
    const [revision, setRevision] = useState(0);
    const [loading, setLoading] = useState(false);
    const [imageSize, setImageSize] = useState('fit');
    const [wrap, setWrap] = useState(false);

    // A different file starts in the reading view; the same file with new content keeps the person's view.
    useEffect(() => {
        setMode('preview');
        setImageSize('fit');
        setWrap(false);
    }, [current?.id]);

    useEffect(() => {
        setError('');
        setLoading(false);
        if (!current) {
            setText('');
            return;
        }
        if (current.kind === 'website') {
            if (current.content !== undefined) {
                setText(current.content);
                return;
            }
            const localUrl = current.url && current.url.startsWith('/') ? safePreviewUrl(current.url) : null;
            if (!localUrl) {
                setText('');
                return;
            }
            const abort = new AbortController();
            fetch(localUrl, { signal: abort.signal, credentials: 'omit' })
                .then(r => (r.ok ? r.text() : ''))
                .then(content => {
                    if (!abort.signal.aborted && content.length <= 500000)
                        setText(content);
                })
                .catch(() => { });
            return () => abort.abort();
        }
        if (!['markdown', 'code', 'table'].includes(current.kind)) {
            setText('');
            return;
        }
        if (current.content !== undefined) {
            setText(current.content);
            return;
        }
        const url = current.url && safePreviewUrl(current.url);
        if (!url) {
            setError('This file cannot be opened.');
            return;
        }
        const abort = new AbortController();
        setLoading(true);
        fetch(url, { signal: abort.signal, credentials: 'omit' }).then(r => {
            if (!r.ok)
                throw new Error(`File returned ${r.status}`);
            return r.text();
        }).then(content => {
            if (content.length > 500000)
                throw new Error('This text file is too large to preview.');
            if (!abort.signal.aborted)
                setText(content);
        }).catch(e => {
            if (!abort.signal.aborted)
                setError(e.message);
        }).finally(() => {
            if (!abort.signal.aborted)
                setLoading(false);
        });
        return () => abort.abort();
    }, [current?.id, version, revision]);

    // A closed panel leaves with a short slide instead of vanishing (a bare shell; the page itself is already gone).
    const hadCurrent = useRef(false);
    const [leaving, setLeaving] = useState(false);
    useEffect(() => {
        if (current) { hadCurrent.current = true; setLeaving(false); return; }
        if (!hadCurrent.current || !inline) return;
        hadCurrent.current = false;
        if (matchMedia('(prefers-reduced-motion: reduce)').matches || document.documentElement.dataset.motion === 'reduced') return;
        setLeaving(true);
        // The leaving shell takes the 460 ms step of the motion scale (liquid.css); it is removed just after.
        const timer = setTimeout(() => setLeaving(false), 520);
        return () => clearTimeout(timer);
    }, [!!current, inline]);

    if (!current)
        return leaving ? <aside className="artifact-panel" data-leaving="true" aria-hidden="true"/> : null;

    const url = current.url ? safePreviewUrl(current.url) : null;
    const filename = artifactFilename(current);
    const htmlSource = current.kind === 'website' ? (current.content ?? text) : '';
    const canToggleHtmlSource = current.kind === 'website' && htmlSource.length > 0;
    const canToggleMarkdownSource = current.kind === 'markdown';
    const isCodeView = current.kind === 'code' || ((canToggleHtmlSource || canToggleMarkdownSource) && mode === 'source');
    const copyText = current.kind === 'code' || current.kind === 'markdown' || current.kind === 'table'
        ? text
        : canToggleHtmlSource
            ? htmlSource
            : '';
    const lineCount = isCodeView ? countLines(copyText) : 0;
    const kindBadge = artifactBadgeLabel(current, filename);
    const hostLabel = hostFromUrl(url);
    const metaDetail = loading
        ? 'Loading…'
        : isCodeView && lineCount > 0
            ? `${lineCount} ${lineCount === 1 ? 'line' : 'lines'}`
            : current.kind === 'website'
                ? (hostLabel || 'Live preview')
                : current.kind === 'markdown'
                    ? 'Formatted view'
                    : current.kind === 'table'
                        ? (text ? `${Math.max(0, countLines(text) - 1)} rows` : 'Spreadsheet view')
                        : current.kind === 'image'
                            ? (imageSize === '1' ? 'Actual size (100%)' : 'Fit to panel')
                            : current.kind === 'pdf'
                                ? 'Document viewer'
                                : filename;

    const copyLabel = current.kind === 'markdown' ? 'Markdown' : current.kind === 'table' ? 'CSV' : 'Code';
    const copyTitle = current.kind === 'markdown' ? 'Copy markdown' : current.kind === 'table' ? 'Copy table data' : 'Copy code';

    const content = <aside className="artifact-panel" aria-label={tr("{0} preview", [current.kind])}>
        {tr(!inline ? <ArtifactTabs onCloseTab={onCloseTab} items={items} selected={selected} onSelect={onSelect}/> : null)}
        <div className="artifact-subbar" role="toolbar" aria-label={tr("Preview file actions")}>
            <div className="artifact-subbar__meta">
                <span className="artifact-kind-badge">{tr(kindBadge)}</span>
                <span className="artifact-subbar__detail" title={filename}>{tr(metaDetail)}</span>
            </div>
            <div className="artifact-subbar__actions">
                {tr(canToggleHtmlSource ? (
                    <Seg ariaLabel={tr("Preview")} value={mode} options={[{ value: 'preview', label: 'Preview' }, { value: 'source', label: 'Code' }]} onChange={setMode}/>
                ) : canToggleMarkdownSource ? (
                    <Seg ariaLabel={tr("Markdown view")} value={mode} options={[{ value: 'preview', label: 'Read' }, { value: 'source', label: 'Source' }]} onChange={setMode}/>
                ) : current.kind === 'image' ? (
                    <Seg ariaLabel={tr("Image")} value={imageSize} options={[{ value: 'fit', label: 'Fit' }, { value: '1', label: '100%' }]} onChange={setImageSize}/>
                ) : null)}
                {tr(isCodeView ? (
                    <button type="button" className={`st-btn st-btn--icon st-code__wrap${wrap ? ' is-on' : ''}`} data-open={wrap || undefined} aria-pressed={wrap} aria-label={wrap ? 'Unwrap lines' : 'Wrap lines'} title={wrap ? 'Unwrap lines' : 'Wrap lines'} onClick={() => setWrap(v => !v)}><Icon name="layers" size={15}/></button>
                ) : null)}
                {tr(copyText ? (
                    <CopyBtn text={copyText} label={copyLabel} title={copyTitle} size={14} showLabel buttonLabel="Copy" className="artifact-subbar__copy" disabled={loading || !!error}/>
                ) : null)}
                {tr(current.kind === 'website' && mode === 'preview' ? (
                    <IconBtn name="refresh" size={15} title={tr("Reload preview")} onClick={() => setRevision(v => v + 1)}/>
                ) : null)}
                {tr(url && !url.startsWith('blob:') ? (
                    <a className="st-btn st-btn--icon" href={url} target="_blank" rel="noreferrer" aria-label={tr("Open outside preview")} title={tr("Open outside preview")}><Icon name="link" size={15}/></a>
                ) : null)}
            </div>
        </div>
        <div key={current.id} id="artifact-content" role="tabpanel" aria-labelledby={`artifact-tab-${items.findIndex(a => a.id === selected)}`} className="artifact-content">
            {tr(current.kind === 'website' ? (
                mode === 'source' && htmlSource ? (
                    <div className="st-code st-code--panel"><SyntaxCode text={htmlSource} language="html" lineNumbers wrap={wrap}/></div>
                ) : (
                    <iframe key={`${current.id}-${revision}-${version}`} title={current.title} src={current.content ? undefined : url ?? undefined} srcDoc={current.content} sandbox="allow-scripts allow-pointer-lock" referrerPolicy="no-referrer"/>
                )
            ) : current.kind === 'pdf' ? (
                url ? <Suspense fallback={<p className="muted preview-placeholder">{tr("Opening PDF viewer\u2026")}</p>}><PdfPreview key={`${current.id}-${revision}-${version}`} url={url}/></Suspense> : <p className="muted preview-placeholder">{tr("No PDF to display.")}</p>
            ) : current.kind === 'image' ? (
                <div className="image-preview" data-size={imageSize === '1' ? 'actual' : 'fit'}>{tr(url ? <img key={`${current.id}-${revision}-${version}`} src={url} alt={current.title} onError={() => setError('Couldn’t load this image.')}/> : null)}{tr(error ? <p role="alert">{tr(error)}</p> : null)}</div>
            ) : loading ? (
                <p className="muted preview-placeholder">{tr("Loading document\u2026")}</p>
            ) : error ? (
                <p role="alert" className="inline-error preview-placeholder">{tr(error)}</p>
            ) : current.kind === 'code' ? (
                <div className="st-code st-code--panel"><SyntaxCode text={text} filename={filename} lineNumbers wrap={wrap}/></div>
            ) : current.kind === 'table' ? (
                <TablePreview key={current.id} text={text}/>
            ) : mode === 'source' ? (
                <div className="st-code st-code--panel"><SyntaxCode text={text} language="markdown" lineNumbers wrap={wrap}/></div>
            ) : (
                <article className="document-markdown"><PreviewMarkdown text={text}/></article>
            ))}
        </div>
    </aside>;

    return inline ? content : <Dialog open title={tr("Preview")} onClose={onClose} sheet hideTitle>{tr(content)}</Dialog>;
}

export interface ExtraPreviewTab {
    id: string;
    title: string;
    icon: IconName;
    controls: string;
}

export function ArtifactTabs({ items, selected, onSelect, onCloseTab, extraTabs = [] }: {
    items: PreviewArtifact[];
    selected: string | null;
    onSelect: (id: string) => void;
    onCloseTab: (id: string) => void;
    extraTabs?: ExtraPreviewTab[];
}) {
    const tabs = [...items.map(a => ({ id: a.id, title: artifactFilename(a), icon: artifactIcon(a), controls: 'artifact-content' })), ...extraTabs];
    const ref = useRef<HTMLDivElement>(null), focusAfterClose = useRef(false);
    const [edges, setEdges] = useState({ overflow: false, left: false, right: false });
    const tabIds = tabs.map(t => t.id).join('|');
    const revealSelected = useCallback(() => {
        const strip = ref.current, tab = strip?.querySelector<HTMLButtonElement>('[aria-selected="true"]');
        if (!strip || !tab)
            return;
        const r = tab.parentElement!.getBoundingClientRect(), box = strip.getBoundingClientRect();
        if (r.left < box.left)
            strip.scrollLeft -= box.left - r.left + 4;
        else if (r.right > box.right)
            strip.scrollLeft += r.right - box.right + 4;
    }, []);
    const measure = useCallback(() => {
        const strip = ref.current;
        if (!strip)
            return;
        const max = strip.scrollWidth - strip.clientWidth;
        const next = { overflow: max > 1, left: strip.scrollLeft > 1, right: strip.scrollLeft < max - 1 };
        setEdges(old => old.overflow === next.overflow && old.left === next.left && old.right === next.right ? old : next);
    }, []);
    useLayoutEffect(() => {
        const strip = ref.current;
        if (!strip)
            return;
        const observer = new ResizeObserver(() => { measure(); revealSelected(); });
        observer.observe(strip);
        for (const tab of strip.children)
            observer.observe(tab);
        measure();
        return () => observer.disconnect();
    }, [tabIds, measure, revealSelected]);
    useEffect(() => {
        const tab = ref.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]');
        revealSelected();
        if (focusAfterClose.current) {
            tab?.focus({ preventScroll: true });
            focusAfterClose.current = false;
        }
        measure();
    }, [selected, tabIds, edges.overflow, measure, revealSelected]);
    function scroll(direction: number) {
        const strip = ref.current;
        if (strip)
            strip.scrollBy({ left: direction * Math.max(120, strip.clientWidth * .8), behavior: scrollBehavior() });
    }
    function close(id: string) { focusAfterClose.current = true; onCloseTab(id); }
    return <div className="artifact-tab-strip">{tr(edges.overflow ? <button type="button" className="st-btn st-btn--icon artifact-scroll artifact-scroll--left" aria-label={tr("Scroll preview tabs left")} title={tr("Scroll preview tabs left")} disabled={!edges.left} onClick={() => scroll(-1)}><Icon name="chevron" size={16}/></button> : null)}<div ref={ref} className="artifact-tabs" role="tablist" aria-label={tr("Open previews")} onScroll={measure}>{tr(tabs.map((a, i) => <div className="artifact-tab" role="presentation" data-selected={a.id === selected || undefined} key={a.id}>
    <button className="artifact-tab__select" role="tab" title={a.title} aria-selected={a.id === selected} aria-controls={a.controls} id={`artifact-tab-${i}`} tabIndex={a.id === selected ? 0 : -1} onClick={() => onSelect(a.id)} onKeyDown={e => {
                if (e.key === 'Delete') {
                    e.preventDefault();
                    close(a.id);
                    return;
                }
                if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) {
                    e.preventDefault();
                    const next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : (i + (e.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
                    onSelect(tabs[next].id);
                    ref.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
                }
            }}><Icon name={a.icon} size={14}/><span>{a.title}</span></button>
    <button className="artifact-tab__close" aria-label={tr("Close {0}", [a.title])} title={tr("Close {0}", [a.title])} tabIndex={a.id === selected ? 0 : -1} onClick={() => close(a.id)}><Icon name="x" size={12}/></button>
  </div>))}</div>{tr(edges.overflow ? <button type="button" className="st-btn st-btn--icon artifact-scroll artifact-scroll--right" aria-label={tr("Scroll preview tabs right")} title={tr("Scroll preview tabs right")} disabled={!edges.right} onClick={() => scroll(1)}><Icon name="chevron" size={16}/></button> : null)}</div>;
}
