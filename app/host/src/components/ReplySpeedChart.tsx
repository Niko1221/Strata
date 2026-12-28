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

// Observations are decode rates on a real time axis. Draw each contiguous span
// separately with clean headroom so steady speeds do not saturate the chart.
function plot(samples: readonly ReplySample[], duration: number | null) {
  const end = Math.max(samples.at(-1)!.ms, duration ?? 0, 1);
  const peak = Math.max(...samples.map(s => s.tps));
  const scaled = speedScale(peak * 1.3);
  const ceiling = Math.max(scaled.top, peak * 1.25, 1);
  let stroke = '', fill = '', segFirst = 0, segCount = 0, segBuf = '';
  const points = samples.map((s, i) => {
    const x = Math.round(s.ms / end * CHART_W * 10) / 10;
    const y = Math.round((BASE_Y - PLOT_H * Math.min(1, s.tps / ceiling)) * 10) / 10;
    const segment = !i || s.gap;
    if (segment) { segFirst = x; segCount = 0; segBuf = ''; }
    const cmd = `${segment ? 'M' : 'L'}${x} ${y}`;
    stroke += cmd;
    segBuf += cmd;
    segCount += 1;
    if (!samples[i + 1] || samples[i + 1].gap) {
      if (segCount > 1) fill += `${segBuf}V${BASE_Y}H${segFirst}Z`;
    }
    return { x, y, ...s };
  });
  return { end, ceiling, points, stroke, fill };
}

export const ReplySpeedChart = memo(function ReplySpeedChart({ samples, duration, firstToken }: ChartProps) {
  useStore(s => s.language);
  const id = useId();
  const [selected, setSelected] = useState<number | null>(null);
  const { end, ceiling, points, stroke, fill } = useMemo(() => plot(samples, duration), [samples, duration]);
  const index = selected === null ? points.length - 1 : Math.min(points.length - 1, selected);
  const point = points[index];
  const marker = firstToken !== null && firstToken > 0 && firstToken <= end ? Math.round(firstToken / end * CHART_W * 10) / 10 : null;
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
        {points.map((s, i) => (s.gap || i === 0) && (!points[i + 1] || points[i + 1].gap) &&
          <circle key={s.ms} cx={s.x} cy={s.y} r="2.5" fill="currentColor"/>)}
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
