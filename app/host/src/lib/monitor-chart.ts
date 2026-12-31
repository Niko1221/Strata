export type Series = readonly (number | null | undefined)[];
type Point = readonly [number, number];

/** Only verified wall-clock samples get elapsed-time spacing. Indexed feeds pass []. */
export function sampleAxis(count: number, times: readonly number[]) {
  const timed = count > 0 && times.length === count && times.every((t, i) =>
    Number.isFinite(t) && t > 0 && t <= 8.64e15 && (!i || t > times[i - 1]));
  const timestamps = timed ? times : [];
  const x = Array.from({ length: count }, (_, i) => count === 1 ? 50 : timed
    ? 100 * (times[i] - times[0]) / (times[count - 1] - times[0])
    : 100 * i / (count - 1));

  // Intervals much longer than the normal cadence are outages, not slopes.
  const intervals = timestamps.slice(1).map((t, i) => t - timestamps[i]);
  const sorted = [...intervals].sort((a, b) => a - b);
  const gap = sorted.length ? Math.max(10000, 5 * sorted[Math.floor((sorted.length - 1) / 2)]) : Infinity;
  const breaks = intervals.map(duration => duration > gap);
  return { x, timestamps, breaks };
}

export function nearestSample(positions: readonly number[], percent: number) {
  return positions.reduce((best, x, i) => Math.abs(x - percent) < Math.abs(positions[best] - percent) ? i : best, 0);
}

/** Coarse steps keep a small change in peak speed from rescaling the entire chart. */
export function speedScale(peak: number) {
  if (!(peak > 0) || !Number.isFinite(peak)) return { top: 1, divisions: 2 };
  const power = 10 ** Math.floor(Math.log10(peak));
  const step = [1.5, 2, 3, 4, 5, 6, 8, 10].find(factor => factor * power >= peak) ?? 10;
  return { top: step * power, divisions: step % 1.5 === 0 ? 3 : 2 };
}

/** The original 100×32 geometry. Keep isolated observations separate from lines. */
export function referencePaths(data: Series, maximum?: number, axis = sampleAxis(data.length, [])) {
  const peak = data.reduce<number>((best, n) => typeof n === 'number' && Number.isFinite(n) ? Math.max(best, n) : best, 0);
  const top = maximum && maximum > 0 ? maximum : peak || 1;
  const points = data.map((n, i) => typeof n === 'number' && Number.isFinite(n)
    ? [axis.x[i], 30 - Math.max(0, Math.min(1, n / top)) * 26] as const : null);
  const segments: Point[][] = [];
  for (const [i, point] of points.entries()) {
    if (!point) continue;
    if (!points[i - 1] || axis.breaks[i - 1]) segments.push([]);
    segments[segments.length - 1].push(point);
  }
  const dots = segments.filter(segment => segment.length === 1).map(segment => segment[0]);
  const paths = segments.filter(segment => segment.length > 1).map(segment => {
    const line = segment.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(2)},${y.toFixed(2)}`).join('');
    return { line, area: `${line}L${segment.at(-1)![0].toFixed(2)},32L${segment[0][0].toFixed(2)},32Z` };
  });
  return { points, paths, dots, top };
}
