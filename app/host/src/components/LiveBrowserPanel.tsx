import { useEffect, useMemo, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import type { PreviewArtifact } from '../lib/artifacts';
import { setBrowserViewport, type BrowserViewState } from '../lib/browser-view';
import { Dialog, Icon, IconBtn } from './ui';
import '../styles/live-browser.css';

function formatAddress(view: BrowserViewState): { icon: 'search' | 'file' | 'shield'; text: string } {
  const raw = view.displayUrl || view.url || '';
  if (raw.startsWith('search://')) {
    return { icon: 'search', text: raw.slice('search://'.length) };
  }
  if (view.isLocalStage) {
    return { icon: 'file', text: raw || view.title || 'Preview.html' };
  }
  try {
    const parsed = new URL(raw);
    const cleanHost = parsed.hostname.replace(/^www\./, '');
    const path = parsed.pathname === '/' ? '' : parsed.pathname;
    return { icon: 'shield', text: `${cleanHost}${path}`.slice(0, 64) };
  } catch {
    return { icon: 'shield', text: raw.slice(0, 64) || view.title };
  }
}

type Preset = 'desktop' | 'mobile';

interface Props {
  view: BrowserViewState;
  inline: boolean;
  onOpenHtmlPreview: (artifact: PreviewArtifact) => void;
  onClose: () => void;
}

export function LiveBrowserPanel(props: Props) {
  // A chat owns its own decoded frame, controls and in-flight failure notice.
  return <BrowserStage key={props.view.sessionId} {...props}/>;
}

function BrowserStage({ view, inline, onOpenHtmlPreview, onClose }: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ width: 0, height: 0 });
  const [stepsOpen, setStepsOpen] = useState(false);
  const [switchingVp, setSwitchingVp] = useState(false);
  const [failed, setFailed] = useState<Preset | null>(null);
  const presets = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(entries => {
      const r = entries[0]?.contentRect;
      if (r) setBox({ width: r.width, height: r.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [inline, view.sessionId]);

  const geometry = useMemo(() => {
    const vw = Math.max(1, view.viewport.width || 1280);
    const vh = Math.max(1, view.viewport.height || 800);
    if (!box.width || !box.height) return { scale: 1, ox: 0, oy: 0, rw: vw, rh: vh };
    const pad = 20;
    const availW = Math.max(120, box.width - pad * 2);
    const availH = Math.max(120, box.height - pad * 2);
    const scale = Math.min(availW / vw, availH / vh);
    const rw = Math.round(vw * scale);
    const rh = Math.round(vh * scale);
    const ox = Math.round((box.width - rw) / 2);
    const oy = Math.round((box.height - rh) / 2);
    return { scale, ox, oy, rw, rh };
  }, [box.width, box.height, view.viewport.width, view.viewport.height]);

  const addr = formatAddress(view);
  const statusText = view.status === 'inspecting'
    ? tr('Inspecting')
    : view.status === 'updating'
      ? tr('Updating')
      : tr('Browsing');

  const cursorX = Math.round(view.cursor.x * geometry.scale);
  const cursorY = Math.round(view.cursor.y * geometry.scale);
  const flipTagLeft = cursorX > geometry.rw * 0.62;
  const flipTagUp = cursorY > geometry.rh * 0.76;

  const cursorElRef = useRef<HTMLDivElement>(null);
  const motionRef = useRef({
    rx: 48,
    ry: 36,
    ready: false,
    fromX: 48,
    fromY: 36,
    ctrlX: 48,
    ctrlY: 36,
    toX: 48,
    toY: 36,
    startAt: 0,
    duration: 520,
    arcSign: 1,
  });

  useEffect(() => {
    const el = cursorElRef.current;
    if (!el || !view.cursor.visible) return;
    const reduced =
      (typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches) ||
      document.documentElement.dataset.motion === 'reduced';
    const m = motionRef.current;
    if (!m.ready) {
      m.rx = Math.max(16, Math.round(geometry.rw * 0.16));
      m.ry = Math.max(16, Math.round(geometry.rh * 0.14));
      m.ready = true;
    }
    if (reduced) {
      m.rx = cursorX;
      m.ry = cursorY;
      m.toX = cursorX;
      m.toY = cursorY;
      el.style.transform = `translate3d(${cursorX}px, ${cursorY}px, 0)`;
      return;
    }
    const dx = cursorX - m.rx;
    const dy = cursorY - m.ry;
    const dist = Math.hypot(dx, dy);
    if (dist < 1.5) {
      m.rx = cursorX;
      m.ry = cursorY;
      el.style.transform = `translate3d(${cursorX}px, ${cursorY}px, 0)`;
      return;
    }
    m.arcSign *= -1;
    const perp = Math.min(34, dist * 0.18) * m.arcSign;
    m.fromX = m.rx;
    m.fromY = m.ry;
    m.ctrlX = (m.rx + cursorX) * 0.5 + (-dy / dist) * perp;
    m.ctrlY = (m.ry + cursorY) * 0.5 + (dx / dist) * perp;
    m.toX = cursorX;
    m.toY = cursorY;
    m.duration = Math.max(360, Math.min(680, Math.round(310 + dist * 0.95)));
    m.startAt = performance.now();

    let raf = 0;
    const step = (now: number) => {
      const rawT = Math.min(1, Math.max(0, (now - m.startAt) / m.duration));
      const t = rawT < 0.5 ? 4 * rawT * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 3) / 2;
      const inv = 1 - t;
      const nx = inv * inv * m.fromX + 2 * inv * t * m.ctrlX + t * t * m.toX;
      const ny = inv * inv * m.fromY + 2 * inv * t * m.ctrlY + t * t * m.toY;
      m.rx = nx;
      m.ry = ny;
      if (cursorElRef.current) {
        cursorElRef.current.style.transform = `translate3d(${nx.toFixed(1)}px, ${ny.toFixed(1)}px, 0)`;
      }
      if (rawT < 1) {
        raf = requestAnimationFrame(step);
      }
    };
    el.style.transform = `translate3d(${m.rx.toFixed(1)}px, ${m.ry.toFixed(1)}px, 0)`;
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [cursorX, cursorY, view.cursor.visible, geometry.rw, geometry.rh]);

  const latestStep = view.steps.at(-1) ?? null;
  const cursorLabel = view.cursor.label?.replace(/(?: ·)? @e\d+$/, '');

  const current = view.viewport.preset;
  const label = (preset: Preset) => preset === 'desktop' ? tr('Desktop') : tr('Mobile');
  const currentLabel = current === 'desktop' || current === 'mobile' ? label(current) : `${view.viewport.width} × ${view.viewport.height}`;
  // The host may complete a viewport change even when its HTTP reply was lost.
  useEffect(() => { setFailed(null); }, [current]);
  const switchPreset = async (preset: Preset) => {
    if (switchingVp || current === preset) return;
    setFailed(null);
    setSwitchingVp(true);
    try {
      await setBrowserViewport(view.sessionId, preset);
    } catch {
      setFailed(preset);
    } finally {
      setSwitchingVp(false);
    }
  };

  const openInCodePreview = () => {
    if (!view.stageHtml) return;
    onOpenHtmlPreview({
      id: `visual-html:${view.sessionId}`,
      title: view.title.endsWith('.html') ? view.title : `${view.title || 'Design'}.html`,
      kind: 'website',
      content: view.stageHtml,
    });
  };

  const body = (
    <div id="browser-content" className="vb-panel">
      <div className="vb-chrome">
        <span className="vb-status" data-tone={view.status}>
          <i className="vb-status__dot" aria-hidden="true"/>
          <span>{statusText}</span>
        </span>
        <div className="vb-address" title={view.displayUrl || view.url}>
          <Icon name={addr.icon} size={13}/>
          <span>{addr.text}</span>
        </div>
        <div className="vb-controls">
          <div ref={presets} className="vb-vp-seg" role="group" aria-label={tr('Browser')} aria-busy={switchingVp}>
            {(['desktop', 'mobile'] as const).map(preset => (
              <button key={preset} type="button" className="vb-vp-btn" data-preset={preset}
                data-active={current === preset || undefined} aria-pressed={current === preset}
                aria-disabled={switchingVp} onClick={() => void switchPreset(preset)}
                title={label(preset) + (preset === 'desktop' ? ' (1280×800)' : ' (390×844)')}>
                {label(preset)}
              </button>
            ))}
          </div>
          {view.isLocalStage && view.stageHtml ? (
            <button type="button" className="vb-open-code" onClick={openInCodePreview} title={tr('Open in Preview')}>
              <Icon name="file" size={13}/>
              <span>{tr('Open in Preview')}</span>
            </button>
          ) : null}
          {!inline ? <IconBtn name="x" size={16} title={tr('Close browser')} onClick={onClose}/> : null}
        </div>
      </div>

      {failed && failed !== current && <div className="vb-feedback">
        <span role="status">{tr('Couldn’t switch to {0}. Still showing {1}.', [label(failed), currentLabel])}</span>
        <button type="button" className="vb-vp-btn" onClick={() => {
          presets.current?.querySelector<HTMLButtonElement>(`[data-preset="${failed}"]`)?.focus({ preventScroll: true });
          void switchPreset(failed);
        }}>{tr('Retry')}</button>
      </div>}
      <div className="vb-stage" ref={stageRef}>
        <div
          className="vb-viewport"
          data-mobile={view.viewport.preset === 'mobile' || undefined}
          style={{ width: geometry.rw, height: geometry.rh, left: geometry.ox, top: geometry.oy }}
        >
          {view.frame ? (
            <img className="vb-frame" src={view.frame} alt={view.title} draggable={false}/>
          ) : (
            <div className="vb-empty">
              <Icon name="computer" size={22}/>
              <span>{tr('Starting browser…')}</span>
            </div>
          )}

          {view.highlight ? (
            <div
              className="vb-highlight"
              data-tone={view.highlight.tone ?? 'inspect'}
              style={{
                transform: `translate3d(${Math.round(view.highlight.x * geometry.scale)}px, ${Math.round(view.highlight.y * geometry.scale)}px, 0)`,
                width: Math.max(12, Math.round(view.highlight.width * geometry.scale)),
                height: Math.max(12, Math.round(view.highlight.height * geometry.scale)),
              }}
            />
          ) : null}

          {view.cursor.visible ? (
            <div
              ref={cursorElRef}
              className="vb-cursor"
              data-clicking={view.cursor.clicking || undefined}
              aria-hidden="true"
            >
              <span className="vb-cursor__halo"/>
              {view.cursor.clickSeq > 0 ? (
                <span key={view.cursor.clickSeq} className="vb-cursor__ripple"/>
              ) : null}
              <svg className="vb-cursor__arrow" width="20" height="20" viewBox="0 0 24 24" fill="none">
                <path
                  d="M4.5 3.2L19.4 10.6C20.3 11.05 20.15 12.4 19.15 12.65L13.1 14.15L10.35 19.85C9.9 20.8 8.5 20.6 8.3 19.55L4.5 3.2Z"
                  fill="#0f172a"
                  stroke="#ffffff"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
              </svg>
              {cursorLabel ? (
                <span className="vb-cursor__tag" data-flip={flipTagLeft || undefined} data-flip-y={flipTagUp || undefined}>
                  {cursorLabel}
                </span>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>

      {latestStep ? (
        <div className="vb-footer">
          <button
            type="button"
            className="vb-footer__bar"
            aria-expanded={stepsOpen}
            onClick={() => setStepsOpen(v => !v)}
          >
            <Icon name="activity" size={13}/>
            <span className="vb-footer__latest">{tr(latestStep.label)}{latestStep.detail ? ` · ${latestStep.detail}` : null}</span>
            <span className="vb-footer__count">{view.steps.length}</span>
            <Icon name="chevron" size={13} className={stepsOpen ? 'vb-footer__chev is-open' : 'vb-footer__chev'}/>
          </button>
          {stepsOpen ? (
            <ol className="vb-steps" aria-label={tr('Recent steps')}>
              {view.steps.map(step => (
                <li key={step.id} className="vb-steps__item">
                  <span className="vb-steps__label">{tr(step.label)}</span>
                  {step.detail ? <span className="vb-steps__detail">{step.detail}</span> : null}
                </li>
              ))}
            </ol>
          ) : null}
        </div>
      ) : null}
    </div>
  );

  if (!inline) {
    return (
      <Dialog open onClose={onClose} title={tr('Live Browser')}>
        {body}
      </Dialog>
    );
  }

  return <aside className="context context--browser" aria-label={tr('Live Browser')}>{body}</aside>;
}
