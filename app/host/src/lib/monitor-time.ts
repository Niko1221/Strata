/** A chart window is meaningful only when every sample has an ordered, real timestamp. */
export function sampleRange(times: number[], locale: string) {
  if (!times.length || times.some((t, i) => !Number.isFinite(t) || t <= 0 || t > 8.64e15 || (i && t <= times[i - 1]))) return null;
  const first = times[0], last = times.at(-1)!;
  const sameDay = new Date(first).toDateString() === new Date(last).toDateString();
  const clock = new Intl.DateTimeFormat(locale, { timeStyle: 'medium', dateStyle: sameDay ? undefined : 'short' });
  return { last, label: first === last ? clock.format(last) : `${clock.format(first)} – ${clock.format(last)}` };
}
