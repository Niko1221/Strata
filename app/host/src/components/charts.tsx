import { useId, useMemo, useRef, useState, type MouseEvent } from 'react';
import { localeTag, tr } from '../lib/i18n';
import { nearestSample, referencePaths, sampleAxis, speedScale, type Series } from '../lib/monitor-chart';
import { sampleRange } from '../lib/monitor-time';
import { clientXInRectSpace } from '../lib/overlay-place';
import type { MonitorSample } from '../lib/types';
import { Icon, Select } from './ui';
import '../styles/monitor-plots.css';

/** A count without a known limit has no arc. */
export function Gauge({ value, label }: { value?: number | null; label: string }) {
  const level = Number.isFinite(value) ? Math.min(100, Math.max(0, value!)) : null;
  return <div className="gauge">
    {level != null && <svg viewBox="0 0 96 96" aria-hidden="true">
      <circle cx="48" cy="48" r="42" stroke="var(--st-surface-2)" />
      {/* An open path, not a dashed circle: Chromium drops the leading round cap of the first
         dash on a closed circle, leaving an unfilled notch where the arc starts at 12 o'clock (#12096). */}
      {level > 0 && <path d="M 48 6 a 42 42 0 1 1 0 84 a 42 42 0 1 1 0 -84" pathLength="100" stroke="var(--st-accent)"
        strokeLinecap="round" strokeDasharray={`${level} 100`} />}
    </svg>}
    <strong className="num">{label}</strong>
  </div>;
}

interface Feed {
  timestamps: readonly number[];
  stale?: boolean;
  range?: string;
}

interface SparkProps extends Feed {
  label: string;
  data: Series;
  unit: string;
  maximum?: number;
  tone?: string;
}

const measured = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n);

export function MonitorSpark(props: SparkProps) {
  return <Plots {...props} compact />;
}

export function MonitorHistory({ history, timestamps, range, detailed, stale }: Feed & {
  history: readonly MonitorSample[];
  detailed: boolean;
}) {
  const [windowMs, setWindow] = useState('0');
  // Indexed feeds have no clock, so time-based controls would be misleading.
  const span = timestamps.length && timestamps.length === history.length ? timestamps.at(-1)! - timestamps[0] : 0;
  const windows = [15000, 60000, 300000].filter(ms => span >= 2 * ms && timestamps.at(-3)! >= timestamps.at(-1)! - ms);
  const duration = windows.includes(Number(windowMs)) ? Number(windowMs) : 0;
  const from = duration ? timestamps.findIndex(t => t >= timestamps.at(-1)! - duration) : 0;
  const times = useMemo(() => from ? timestamps.slice(from) : timestamps, [from, timestamps]);
  const [generation, reading] = useMemo(() => {
    const samples = from ? history.slice(from) : history;
    return [samples.map(s => s.outputTps), samples.map(s => s.promptTps)];
  }, [from, history]);
  const hasOutput = generation.some(measured);
  const hasPrompt = reading.some(measured);
  const interval = from ? sampleRange([...times], localeTag())?.label : range;
  const windowPicker = windows.length > 0 && <Select ariaLabel={tr('History')} value={String(duration)} onChange={setWindow}
    options={[{ value: '0', label: tr('All') }, ...windows.map(ms => ({
      value: String(ms), label: ms < 60000 ? `${ms / 1000} s` : `${ms / 60000} min`,
    }))]} />;
  return <div className="monitor-history-plots">
    {!hasOutput && !hasPrompt ? <div className="monitor-plot-empty">
      <Icon name="activity" size={22} />{history.length ? tr('No recorded speed samples yet') : tr('No samples yet')}
      {windowPicker}
    </div> : <Plots key={hasOutput ? 'generation' : 'prompt'} timestamps={times} range={interval} stale={stale} windowPicker={windowPicker}
      label={hasOutput ? tr('Generation history') : tr('Prompt reading history')} unit={tr('tok/s')}
      data={hasOutput ? generation : reading} tone={hasOutput ? undefined : 'var(--st-info)'}
      secondary={hasOutput && hasPrompt ? reading : undefined} detailed={detailed} />}
  </div>;
}

interface PlotProps extends SparkProps {
  secondary?: Series;
  compact?: boolean;
  detailed?: boolean;
  windowPicker?: React.ReactNode;
}

function Plots({ data, timestamps, label, unit, secondary, maximum, compact, detailed, range, stale, tone, windowPicker }: PlotProps) {
  const group = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const frame = useMemo(() => ({
    data, secondary, axis: sampleAxis(data.length, timestamps),
  }), [data, secondary, timestamps]);
  // Timed pins follow the actual sample through the rolling window. Without a
  // reliable ID, freeze just the pinned chart instead of silently shifting it.
  const [pin, setPin] = useState<{ index: number; frame: typeof frame } | null>(null);
  const heldTime = pin?.frame.axis.timestamps[pin.index];
  const shown = pin && heldTime == null ? pin.frame : frame;
  const { axis } = shown;
  const last = axis.x.length - 1;
  const held = heldTime == null ? pin?.index : axis.timestamps.indexOf(heldTime);
  const expired = held === -1;
  const pinned = !!pin && !expired;
  const cursor = pinned ? held! : hover == null ? null : Math.min(last, hover);
  const active = cursor ?? last;
  const stamp = axis.timestamps[active];
  const locale = localeTag();
  const timed = !!axis.timestamps.length;
  const clock = useMemo(() => timed ? new Intl.DateTimeFormat(locale, { timeStyle: 'medium' }) : null, [locale, timed]);
  const when = stamp && clock ? clock.format(stamp) : `${active + 1} / ${last + 1}`;
  const count = last === 0 ? tr('1 sample') : tr('Last {0} samples', [(last + 1).toLocaleString(locale)]);
  const caption = axis.timestamps.length && range ? range : count;

  function select(index: number | null) {
    setPin(index == null ? null : { index, frame: shown });
    setHover(null);
  }
  function release() {
    group.current?.querySelector<HTMLElement>('[role=slider]')?.focus({ preventScroll: true });
    select(null);
  }
  function position(event: MouseEvent<HTMLDivElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return nearestSample(axis.x, 100 * (clientXInRectSpace(event.clientX) - bounds.left) / (bounds.width || 1));
  }
  const interaction = {
    onFocus: () => { if (expired) setPin(null); setHover(last); },
    onBlur: () => setHover(null),
    onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => {
      if (expired) setPin(null);
      if (!pinned && e.pointerType !== 'touch') setHover(position(e));
    },
    onPointerLeave: () => setHover(null),
    onClick: (e: MouseEvent<HTMLDivElement>) => {
      const index = position(e);
      select(pinned && held === index ? null : index);
    },
    onKeyDown: (event: React.KeyboardEvent<HTMLDivElement>) => {
      const keys: Record<string, number | null> = {
        Home: 0, End: last, ArrowLeft: Math.max(0, active - 1), ArrowDown: Math.max(0, active - 1),
        ArrowRight: Math.min(last, active + 1), ArrowUp: Math.min(last, active + 1),
        Enter: pinned ? null : active, ' ': pinned ? null : active, Escape: null,
      };
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      select(keys[event.key]);
    },
  };
  const tracks = detailed && shown.secondary ? [shown.data, shown.secondary] : [shown.data];
  return <div ref={group} className={compact ? 'monitor-mini-plot' : 'monitor-speed-plots'} data-stale={stale || undefined}
    data-linked={tracks.length > 1 || undefined}>
    {tracks.map((series, i) => {
      const title = i ? tr('Prompt reading history') : label;
      return <div key={i} className="monitor-track">
        {!compact && <div className="monitor-track-heading">
          <h3>{!i && <Icon name="activity" size={18} />}{title}</h3>
          {!i && stale && <span className="monitor-track-paused"><Icon name="warning" size={14} />{tr('History paused')}</span>}
          <div className="monitor-track-range num">{i ? unit : caption}{!i && windowPicker}</div>
        </div>}
        <Track data={series} compact={compact} maximum={maximum} axis={axis} unit={unit} title={title}
          tone={i ? 'var(--st-info)' : tone} cursor={cursor} when={when} pinned={pinned} interaction={interaction} />
      </div>;
    })}
    {expired && <span className="monitor-pin-expired" role="status">{tr('Pinned sample expired')}</span>}
    {!compact && last > 0 && <div className="monitor-track-scale">
      <span dir="auto">{tr(pinned ? 'At capture uses the latest reading' : 'Oldest')}</span>
      {pinned ? <button type="button" className="monitor-unpin" onClick={release}
        onKeyDown={e => { if (e.key === 'Escape') release(); }}>
        {tr('Pinned')} · <bdi>{when}</bdi><Icon name="x" size={14} />
      </button> : <span className="num">{cursor != null ? when : tr('Latest')}</span>}
    </div>}
  </div>;
}

function Track({ data, axis, maximum, compact, cursor, unit, title, tone, pinned, when, interaction }: {
  data: Series;
  axis: ReturnType<typeof sampleAxis>;
  maximum?: number;
  compact?: boolean;
  cursor: number | null;
  unit: string;
  title: string;
  tone?: string;
  pinned: boolean;
  when: string;
  interaction: React.HTMLAttributes<HTMLDivElement>;
}) {
  const id = useId();
  const locale = localeTag();
  const geometry = useMemo(() => {
    const { top, divisions } = speedScale(data.reduce<number>((m, v) => measured(v) ? Math.max(m, v) : m, 0));
    const ticks = compact ? [] : Array.from({ length: divisions + 1 }, (_, i) =>
      (top * (divisions - i) / divisions).toLocaleString(locale, { notation: 'compact', maximumSignificantDigits: 3 }));
    return { ...referencePaths(data, compact ? maximum : top, axis), ticks };
  }, [axis, data, compact, maximum, locale]);
  const { dots, points, paths, ticks } = geometry;
  if (!paths.length && !dots.length) return <div className="monitor-track-blank" aria-hidden="true" />;
  const index = cursor ?? data.length - 1;
  const value = data[index];
  const digits = measured(value) && Math.abs(value) < 1 ? { maximumSignificantDigits: 3 } : { maximumFractionDigits: 1 };
  const reading = measured(value) ? `${value.toLocaleString(locale, digits)}${unit === '%' ? '' : ' '}${unit}` : tr('Unavailable');
  const x = axis.x[index];
  const marker = points[index];
  return <div className="spark monitor-plot" role="slider" tabIndex={0} aria-label={title}
    aria-valuemin={1} aria-valuemax={data.length} aria-valuenow={index + 1}
    aria-valuetext={`${pinned ? tr('Pinned') + ' · ' : ''}${when} · ${reading}`}
    aria-description={`${tr('Use arrow keys to inspect samples.')} ${tr('Click or tap to pin. Press Escape to release.')}`}
    style={{ '--plot-tone': tone } as React.CSSProperties} {...interaction}>
    {ticks.map((tick, i) => <span className="monitor-tick" key={i} aria-hidden="true"
      style={{ top: `${100 * i / (ticks.length - 1)}%` }}><span>{tick}</span></span>)}
    <svg viewBox="0 4 100 26" preserveAspectRatio="none" aria-hidden="true">
      <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
        <stop stopColor="currentColor" stopOpacity=".23" />
        <stop offset={1} stopColor="currentColor" stopOpacity=".025" />
      </linearGradient></defs>
      {paths.map(({ line, area }, i) => <g key={i}>
        <path d={area} fill={`url(#${id})`} />
        <path d={line} fill="none" stroke="currentColor" strokeWidth={compact ? 1.6 : 2.2}
          strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
      </g>)}
      {cursor != null && <line x1={x} x2={x} y1="4" y2="30" stroke="currentColor"
        strokeWidth={1} strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />}
    </svg>
    {dots.map(([left, y], i) => <span key={i} className="monitor-dot"
      style={{ left: `${left}%`, top: `${(y - 4) * 100 / 26}%` }} />)}
    {marker && (!compact || cursor != null) && <span className="monitor-dot monitor-marker"
      style={{ left: `${x}%`, top: `${(marker[1] - 4) * 100 / 26}%` }} />}
    {cursor != null && <span className="spark__readout num" aria-hidden="true"
      style={compact ? undefined : x < 50 ? { left: `calc(${x}% + 12px)`, right: 'auto' } : { right: `calc(${100 - x}% + 12px)` }}>
      {compact && pinned && <Icon name="pin" size={12} />}{reading}{compact && <small>{when}</small>}
    </span>}
  </div>;
}
