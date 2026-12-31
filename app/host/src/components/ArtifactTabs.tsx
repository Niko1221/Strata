import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { artifactFilename, artifactIcon, type PreviewArtifact } from '../lib/artifacts';
import { FILES_ID } from '../lib/file-index';
import { scrollBehavior } from '../lib/responsive';
import { Icon, type IconName } from './ui';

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
    const current = items.find(item => item.id === selected);
    const tabs: ExtraPreviewTab[] = [];
    if (items.length || selected === FILES_ID)
        tabs.push({ id: FILES_ID, title: tr('Files'), icon: 'folder', controls: 'artifact-content' });
    if (current)
        tabs.push({ id: current.id, title: artifactFilename(current), icon: artifactIcon(current), controls: 'artifact-content' });
    tabs.push(...extraTabs);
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
        const position = strip.matches(':dir(rtl)') ? max + strip.scrollLeft : strip.scrollLeft;
        const next = { overflow: max > 1, left: position > 1, right: position < max - 1 };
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
    function close(id: string) {
        if (id === current?.id) {
            // Keep the source, including local-only files, available in the index.
            onSelect(FILES_ID);
            return;
        }
        focusAfterClose.current = true;
        onCloseTab(id);
    }
    const closeLabel = (tab: ExtraPreviewTab) => tab.id === current?.id
        ? tr('Close {0} and return to Files', [tab.title]) : tr('Close {0}', [tab.title]);
    return <div className="artifact-tab-strip">{tr(edges.overflow ? <button type="button" className="st-btn st-btn--icon artifact-scroll artifact-scroll--left" aria-label={tr("Scroll preview tabs left")} title={tr("Scroll preview tabs left")} disabled={!edges.left} onClick={() => scroll(-1)}><Icon name="chevron" size={16}/></button> : null)}<div ref={ref} className="artifact-tabs" role="tablist" aria-label={tr("Open previews")} onScroll={measure}>{tr(tabs.map((a, i) => <div className="artifact-tab" role="presentation" data-files={a.id === FILES_ID || undefined} data-selected={a.id === selected || undefined} key={a.id}>
    <button type="button" className="artifact-tab__select" role="tab" title={a.id === FILES_ID && current ? tr('Back to Files') : a.title} aria-selected={a.id === selected} data-initial-focus={a.id === selected || undefined} aria-controls={a.controls} id={a.id === selected ? 'current-preview-tab' : undefined} tabIndex={a.id === selected ? 0 : -1} onClick={() => onSelect(a.id)} onKeyDown={e => {
                if (e.key === 'Delete' && a.id !== FILES_ID) {
                    e.preventDefault();
                    close(a.id);
                    return;
                }
                if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) {
                    e.preventDefault();
                    const forward = e.key === (e.currentTarget.matches(':dir(rtl)') ? 'ArrowLeft' : 'ArrowRight');
                    const next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 : (i + (forward ? 1 : -1) + tabs.length) % tabs.length;
                    onSelect(tabs[next].id);
                    ref.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
                }
            }}><Icon name={a.icon} size={14}/><span>{a.title}</span></button>
    {a.id !== FILES_ID && <button type="button" className="artifact-tab__close" aria-label={closeLabel(a)} title={closeLabel(a)} tabIndex={a.id === selected ? 0 : -1} onClick={() => close(a.id)}><Icon name="x" size={12}/></button>}
  </div>))}</div>{tr(edges.overflow ? <button type="button" className="st-btn st-btn--icon artifact-scroll artifact-scroll--right" aria-label={tr("Scroll preview tabs right")} title={tr("Scroll preview tabs right")} disabled={!edges.right} onClick={() => scroll(1)}><Icon name="chevron" size={16}/></button> : null)}</div>;
}
