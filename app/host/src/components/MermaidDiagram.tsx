/**
 * Lazy-loaded, offline-bundled, streaming-safe Mermaid diagram renderer (#12477 / G-25).
 *
 * - Zero startup cost: `import('mermaid')` only loads when a message actually contains a mermaid fence.
 * - 100% offline: Mermaid is bundled into a separate Vite chunk — no external CDN requests.
 * - Streaming-safe: keeps the last valid SVG visible while tokens stream, tries trimmed candidates during
 *   streaming, and falls back cleanly to syntax-highlighted code if a closed fence has syntax errors.
 * - Includes Diagram / Code toggle, Export SVG button, Expand dialog, and Copy button.
 */
import { memo, useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { useStore } from '../lib/store';
import {
  ensureSvgStandalone,
  mermaidThemeFor,
  sanitizeMermaidSvg,
  streamingMermaidCandidates,
  type MermaidTheme,
} from '../lib/mermaid-diagram';
import { CopyBtn } from './CopyBtn';
import { SyntaxCode } from './SyntaxCode';
import { Dialog, Icon, IconBtn } from './ui';

type MermaidApi = typeof import('mermaid').default;

let mermaidPromise: Promise<MermaidApi> | null = null;
let renderQueue: Promise<unknown> = Promise.resolve();
let activeTheme: MermaidTheme | null = null;
let seq = 0;
const svgCache = new Map<string, string>();

function loadMermaid(): Promise<MermaidApi> {
  mermaidPromise ??= import('mermaid').then(mod => mod.default);
  return mermaidPromise;
}

function enqueueMermaidRender(source: string, theme: MermaidTheme, incomplete: boolean): Promise<string> {
  const key = `${theme}:${incomplete ? 'p' : 'f'}:${source}`;
  const cached = svgCache.get(key);
  if (cached) return Promise.resolve(cached);

  const task = renderQueue.then(async () => {
    const mermaid = await loadMermaid();
    if (activeTheme !== theme) {
      mermaid.initialize({
        startOnLoad: false,
        theme,
        securityLevel: 'strict',
        suppressErrorRendering: true,
        flowchart: { htmlLabels: false },
      });
      activeTheme = theme;
    }
    const candidates = streamingMermaidCandidates(source, incomplete);
    let lastError: unknown = null;
    for (const candidate of candidates) {
      const id = `strata-mmd-${++seq}`;
      try {
        const rendered = await mermaid.render(id, candidate);
        const clean = sanitizeMermaidSvg(rendered?.svg ?? '');
        if (clean) {
          if (svgCache.size > 160) svgCache.clear();
          svgCache.set(key, clean);
          return clean;
        }
      } catch (err) {
        lastError = err;
        // Mermaid sometimes leaves a temporary element behind on parse failure.
        if (typeof document !== 'undefined') document.getElementById(`d${id}`)?.remove();
      }
    }
    throw lastError instanceof Error ? lastError : new Error('Could not render Mermaid diagram.');
  });
  renderQueue = task.catch(() => {});
  return task;
}

function readTheme(): MermaidTheme {
  if (typeof document === 'undefined') return 'default';
  const attr = document.documentElement.getAttribute('data-theme');
  const prefersDark = typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: dark)').matches;
  return mermaidThemeFor(attr, prefersDark);
}

function downloadSvg(svg: string) {
  const standalone = ensureSvgStandalone(svg);
  if (!standalone || typeof document === 'undefined') return;
  const blob = new Blob([standalone], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'diagram.svg';
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export interface MermaidDiagramProps {
  code: string;
  language: string;
  lineCount: number;
  incomplete?: boolean;
}

export const MermaidDiagram = memo(function MermaidDiagram({ code, language, lineCount, incomplete }: MermaidDiagramProps) {
  useStore(s => s.language);
  const [view, setView] = useState<'diagram' | 'code'>('diagram');
  const [theme, setTheme] = useState<MermaidTheme>(readTheme);
  const [svg, setSvg] = useState<string>('');
  const [renderError, setRenderError] = useState<string>('');
  const [rendering, setRendering] = useState<boolean>(false);
  const [expanded, setExpanded] = useState<boolean>(false);
  const lastGoodSvg = useRef<string>('');

  // Keep diagram colors aligned with Strata's light/dark theme toggle.
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const sync = () => setTheme(readTheme());
    const observer = new MutationObserver(sync);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const mq = typeof matchMedia !== 'undefined' ? matchMedia('(prefers-color-scheme: dark)') : null;
    mq?.addEventListener?.('change', sync);
    return () => {
      observer.disconnect();
      mq?.removeEventListener?.('change', sync);
    };
  }, []);

  useEffect(() => {
    let alive = true;
    const trimmed = code.trim();
    if (!trimmed) {
      setSvg('');
      setRenderError('');
      return;
    }
    const delay = incomplete ? 140 : 0;
    const timer = setTimeout(() => {
      setRendering(true);
      enqueueMermaidRender(trimmed, theme, !!incomplete)
        .then(clean => {
          if (!alive) return;
          lastGoodSvg.current = clean;
          setSvg(clean);
          setRenderError('');
          setRendering(false);
        })
        .catch(err => {
          if (!alive) return;
          setRendering(false);
          if (incomplete) {
            // While streaming, keep showing the last good SVG without jarring errors.
            if (lastGoodSvg.current) setSvg(lastGoodSvg.current);
          } else {
            setSvg('');
            setRenderError(err instanceof Error ? err.message : 'Diagram syntax error');
          }
        });
    }, delay);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [code, theme, incomplete]);

  const hasDiagram = !!svg;
  const showingDiagram = view === 'diagram' && hasDiagram;
  const copy = <CopyBtn text={code} label="Code" title="Copy code" size={15} showLabel/>;
  const exportBtn = <button type="button" className="st-btn st-mermaid__btn" disabled={!hasDiagram}
    title={tr('Export SVG')} aria-label={tr('Export SVG')} onClick={() => downloadSvg(svg)}>
    <Icon name="download" size={14}/><span>{tr('Export SVG')}</span>
  </button>;

  const modeSwitch = <span className="st-mermaid__tabs" role="group" aria-label={tr('Diagram view')}>
    <button type="button" className="st-btn st-mermaid__tab" aria-pressed={view === 'diagram'}
      onClick={() => setView('diagram')}>{tr('Diagram')}</button>
    <button type="button" className="st-btn st-mermaid__tab" aria-pressed={view === 'code'}
      onClick={() => setView('code')}>{tr('Code')}</button>
  </span>;

  const diagramCanvas = <div className="st-mermaid__canvas" role="img" aria-label={tr('Mermaid diagram')}
    dangerouslySetInnerHTML={{ __html: svg }}/>;

  const codeSource = <SyntaxCode text={code} language={language || 'mermaid'} lineNumbers={lineCount >= 6} wrap={false} highlight={!incomplete}/>;

  return (
    <div className="st-code st-mermaid" data-view={showingDiagram ? 'diagram' : 'code'}>
      <div className="st-code__head">
        <span className="st-code__lang">
          <span className="st-code__name">Mermaid</span>
          {incomplete ? <small className="st-code__partial">{tr('Streaming…')}</small>
            : rendering && !hasDiagram ? <small className="st-code__lines">{tr('Rendering…')}</small>
            : lineCount >= 4 ? <small className="st-code__lines">{tr('{0} lines', [lineCount])}</small> : null}
        </span>
        <span className="st-code__actions">
          {modeSwitch}
          {exportBtn}
          <IconBtn name="expand" size={15} title={tr('Expand diagram')} onClick={() => setExpanded(true)}/>
          {copy}
        </span>
      </div>
      {renderError && !incomplete && view === 'diagram' && (
        <div className="st-mermaid__notice" role="status">
          <Icon name="warning" size={14}/>
          <span>{tr('Could not render diagram. Showing Mermaid source instead.')}</span>
        </div>
      )}
      {showingDiagram ? diagramCanvas : codeSource}
      {expanded && (
        <Dialog open wide title="Mermaid" className="code-reader st-mermaid-dialog"
          headerActions={<>{modeSwitch}{exportBtn}{copy}</>}
          onClose={() => setExpanded(false)}>
          {showingDiagram ? <div className="st-mermaid__canvas st-mermaid__canvas--expanded" dangerouslySetInnerHTML={{ __html: svg }}/> : codeSource}
        </Dialog>
      )}
    </div>
  );
}, (a, b) => a.code === b.code && a.language === b.language && a.lineCount === b.lineCount && a.incomplete === b.incomplete);

export default MermaidDiagram;
