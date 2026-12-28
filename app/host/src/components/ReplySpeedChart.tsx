import { memo, useId, useMemo, useState } from 'react';
import { useStore } from '../lib/store';
import { tr } from '../lib/i18n';
import { speedScale } from '../lib/monitor-chart';
import type { ReplySample } from '../lib/reply-performance';
import { formatSpeed } from './TelemetryPopover';

export function preciseTime(ms: number) {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1).replace(/\.?0+$/, '')} s`;
  const seconds = Math.round(ms / 1000);
  return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
}

interface ChartProps {
  samples: readonly ReplySample[];
  duration: number | null;
  firstToken: number | null;
}

const CHART_W = 340;
const TOP_Y = 10;
const BASE_Y = 110;
const PLOT_H = BASE_Y - TOP_Y;

const round1 = (n: number) => Math.round(n * 10) / 10;

/** Build one smooth, monotone-clamped cubic Bezier path through ordered points with zero overshoot or white gaps. */
function buildContinuousPath(coords: readonly { x: number; y: number }[]): string {
  if (!coords.length) return '';
  if (coords.length === 1) return `M${coords[0].x} ${coords[0].y}`;
  if (coords.length === 2) return `M${coords[0].x} ${coords[0].y}L${coords[1].x} ${coords[1].y}`;
  const n = coords.length;
  const dx: number[] = new Array(n - 1);
  const dy: number[] = new Array(n - 1);
  const m: number[] = new Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    dx[i] = Math.max(0.01, coords[i + 1].x - coords[i].x);
    dy[i] = coords[i + 1].y - coords[i].y;
    m[i] = dy[i] / dx[i];
  }
  const tangents: number[] = new Array(n);
  tangents[0] = m[0];
  tangents[n - 1] = m[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (m[i - 1] * m[i] <= 0) tangents[i] = 0;
    else tangents[i] = (m[i - 1] + m[i]) / 2;
  }
  // Fritsch-Carlson monotonicity limiter so curves never dip below 0 or spike past peaks.
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(m[i]) < 1e-6) {
      tangents[i] = 0;
      tangents[i + 1] = 0;
      continue;
    }
    const a = tangents[i] / m[i];
    const b = tangents[i + 1] / m[i];
    const h = Math.hypot(a, b);
    if (h > 3) {
      const s = 3 / h;
      tangents[i] = s * a * m[i];
      tangents[i + 1] = s * b * m[i];
    }
  }
  const clampY = (y: number) => round1(Math.max(TOP_Y, Math.min(BASE_Y, y)));
  let d = `M${coords[0].x} ${coords[0].y}`;
  for (let i = 0; i < n - 1; i++) {
    const p0 = coords[i], p1 = coords[i + 1];
    const step = (p1.x - p0.x) / 3;
    const c1x = round1(p0.x + step);
    const c1y = clampY(p0.y + tangents[i] * step);
    const c2x = round1(p1.x - step);
    const c2y = clampY(p1.y - tangents[i + 1] * step);
    d += `C${c1x} ${c1y} ${c2x} ${c2y} ${p1.x} ${p1.y}`;
  }
  return d;
}

// Observations are decode rates on a real time axis. Always connect every sample
// into ONE continuous curve and area fill with clean headroom so tool/API pauses
// never fragment the chart into disconnected vertical slivers or white gaps.
export function plot(samples: readonly ReplySample[], duration: number | null, firstToken: number | null = null) {
  const end = Math.max(samples.at(-1)!.ms, duration ?? 0, 1);
  const peak = Math.max(...samples.map(s => s.tps));
  const scaled = speedScale(peak * 1.3);
  const ceiling = Math.max(scaled.top, peak * 1.25, 1);
  const points = samples.map(s => {
    const x = round1(s.ms / end * CHART_W);
    const y = round1(BASE_Y - PLOT_H * Math.min(1, s.tps / ceiling));
    return { x, y, ...s };
  });
  const marker = firstToken !== null && firstToken > 0 && firstToken <= end ? round1(firstToken / end * CHART_W) : null;
  // Anchor the continuous area right at the First token guide so there is zero white gap between prefill and decode.
  const curveCoords: { x: number; y: number }[] =
    marker !== null && points.length > 0 && marker < points[0].x
      ? [{ x: marker, y: points[0].y }, ...points]
      : points;
  const stroke = buildContinuousPath(curveCoords);
  const fill = curveCoords.length > 1
    ? `${stroke}V${BASE_Y}H${curveCoords[0].x}Z`
    : '';
  return { end, ceiling, points, stroke, fill, marker };
}

export const ReplySpeedChart = memo(function ReplySpeedChart({ samples, duration, firstToken }: ChartProps) {
  useStore(s => s.language);
  const id = useId();
  const [selected, setSelected] = useState<number | null>(null);
  const { end, ceiling, points, stroke, fill, marker } = useMemo(() => plot(samples, duration, firstToken), [samples, duration, firstToken]);
  const index = selected === null ? points.length - 1 : Math.min(points.length - 1, selected);
  const point = points[index];
  const text = `${preciseTime(point.ms)} · ${point.estimated ? '≈' : ''}${formatSpeed(point.tps)} tok/s`;
  const mid = ceiling / 2;
  // Keyboard steps through individual readings. The pointer uses their actual
  // time coordinates, which remain uneven after long replies are thinned.
  function nearest(clientX: number, input: HTMLInputElement) {
    const rect = input.getBoundingClientRect();
    const x = (clientX - rect.left) / rect.width * CHART_W;
    let best = 0;
    for (let i = 1; i < points.length; i++) {
      if (Math.abs(points[i].x - x) < Math.abs(points[best].x - x)) best = i;
    }
    setSelected(best);
  }
  return <div className="perf-plot" dir="ltr">
    <div className="perf-chart">
      <div className="perf-scale" aria-hidden="true">
        <span>{formatSpeed(ceiling)} tok/s</span>
        <span>{formatSpeed(mid)}</span>
        <span>0</span>
      </div>
      <svg viewBox="0 0 340 116" aria-hidden="true">
        <defs>
          <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" stopColor="currentColor" stopOpacity=".16"/>
            <stop offset="1" stopColor="currentColor" stopOpacity=".01"/>
          </linearGradient>
        </defs>
        <path d="M0 10H340 M0 60H340 M0 110H340" className="perf-grid"/>
        {marker !== null && marker >= 4 && <rect x="0" y="10" width={marker} height="100" className="perf-prefill"/>}
        {fill && <path d={fill} fill={`url(#${id})`}/>}
        <path d={stroke} fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round"/>
        {marker !== null && <path d={`M${marker} 10V110`} className="perf-guide"/>}
        {selected !== null && <path d={`M${point.x} 10V110`} className="perf-guide"/>}
        <circle cx={point.x} cy={point.y} r="6.5" fill="currentColor" opacity=".16"/>
        <circle cx={point.x} cy={point.y} r="3.2" fill="currentColor"/>
      </svg>
      {selected !== null && <span className="perf-value" style={{left: `clamp(72px, ${point.x / 3.4}%, 100% - 72px)`}}>{text}</span>}
      <input type="range" min={0} max={points.length - 1} step={1} value={index}
        aria-label={tr('Decode speed')} aria-valuetext={text}
        onFocus={() => setSelected(index)} onChange={event => setSelected(Number(event.currentTarget.value))}
        onPointerMove={event => nearest(event.clientX, event.currentTarget)}
        onClick={event => { if (event.detail) nearest(event.clientX, event.currentTarget); }}
        onPointerLeave={() => setSelected(null)} onBlur={() => setSelected(null)}/>
    </div>
    <div className="perf-axis">
      <span>0 s</span>
      <span>{firstToken !== null ? tr('First token') + ' · ' + preciseTime(firstToken) : tr('Decode speed')}</span>
      <span>{preciseTime(end)}</span>
    </div>
  </div>;
});
