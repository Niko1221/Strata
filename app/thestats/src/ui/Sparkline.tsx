import { useId } from 'react';

type Series = Array<number | null>;

function pathFor(data: Series, width: number, height: number, min: number, max: number): string {
  const span = max - min || 1;
  const step = data.length > 1 ? width / (data.length - 1) : width;
  let path = '';
  let open = false;
  data.forEach((value, index) => {
    if (value == null || !Number.isFinite(value)) {
      open = false;
      return;
    }
    const x = index * step;
    const y = height - ((value - min) / span) * height;
    path += `${open ? 'L' : 'M'}${x.toFixed(2)},${y.toFixed(2)}`;
    open = true;
  });
  return path;
}

function bounds(series: Series[]): [number, number] {
  const values = series.flat().filter((value): value is number => value != null && Number.isFinite(value));
  if (!values.length) return [0, 1];
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (min === max) return [min - 1, max + 1];
  return [min, max];
}

export function Sparkline({
  data,
  secondary,
  height = 64,
  tone = 'var(--st-accent)',
  secondaryTone = 'var(--st-info)',
  fill = true,
  min,
  max,
  className = '',
}: {
  data: Series;
  secondary?: Series;
  height?: number;
  tone?: string;
  secondaryTone?: string;
  fill?: boolean;
  min?: number;
  max?: number;
  className?: string;
}) {
  const id = useId().replace(/:/g, '');
  const [low, high] = bounds(secondary ? [data, secondary] : [data]);
  const bottom = min ?? low;
  const top = max ?? high;
  const width = 100;
  const line = pathFor(data, width, 100, bottom, top);
  const second = secondary ? pathFor(secondary, width, 100, bottom, top) : '';
  const first = data.find((value) => value != null) ?? 0;
  const last = [...data].reverse().find((value) => value != null) ?? 0;
  const area = line ? `${line}L${width},100L0,100Z` : '';
  const flat = Math.abs((last ?? 0) - (first ?? 0)) < 0.001;
  return (
    <svg
      className={`spark ${className}`.trim()}
      viewBox={`0 0 ${width} 100`}
      preserveAspectRatio="none"
      style={{ height }}
      role="img"
      aria-label="Trend"
    >
      <defs>
        <linearGradient id={`g-${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={tone} stopOpacity="0.24" />
          <stop offset="100%" stopColor={tone} stopOpacity="0" />
        </linearGradient>
      </defs>
      {fill && area ? <path d={area} fill={`url(#g-${id})`} /> : null}
      {second ? <path d={second} fill="none" stroke={secondaryTone} strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" opacity="0.55" /> : null}
      {line ? <path d={line} fill="none" stroke={tone} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" opacity={flat ? 0.7 : 1} /> : null}
    </svg>
  );
}
