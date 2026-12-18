import { tr } from './i18n';

export interface Task { id?: string; title: string; prompt: string; frequency: string; at: string; weekday: number; timeZone: string; mode?: 'plan' | 'manual' | 'bypass'; enabled: boolean; archived?: boolean; nextRunAt?: string; lastRunAt?: string; status?: string; output?: string; demo?: boolean; error?: string; attention?: string | null; /** The files the last run made or changed (name, full path). */ files?: { name: string; path: string }[]; /** When the last run ended, and one plain sentence of its answer (the board's card line). */ finishedAt?: string | null; lastLine?: string | null; /** The person dismissed this run's card on the board. A new run clears it. */ ackedAt?: string | null; /** This task's own wall-clock limit for one run (milliseconds); null or absent means the service default applies. */ timeoutMs?: number | null; }
export const blankTask = (): Task => ({ title:'', prompt:'', frequency:'daily', at:'09:00', weekday:1, timeZone:Intl.DateTimeFormat().resolvedOptions().timeZone, mode:'bypass', enabled:true });

/* ---- run-limit maths: the UI shows a start and a stop moment, the record stores the duration between them ---- */

const WEEKDAYS = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'];
const clockFormat = (timeZone: string) => new Intl.DateTimeFormat('en-GB', { timeZone, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', weekday: 'short' });

/** The wall-clock parts of a moment in a time zone. */
function partsIn(timeZone: string, ms: number) {
    const parts = clockFormat(timeZone).formatToParts(ms);
    const get = (type: string) => parts.find(p => p.type === type)?.value ?? '';
    return { y: Number(get('year')), mo: Number(get('month')), d: Number(get('day')), h: Number(get('hour')), mi: Number(get('minute')), wd: WEEKDAYS.indexOf(get('weekday')) };
}

/** The epoch (ms) of a wall-clock date and time in a time zone; re-checks a few times so DST offsets converge. */
function zonedEpoch(y: number, mo: number, d: number, h: number, mi: number, timeZone: string): number {
    const wanted = Date.UTC(y, mo - 1, d, h, mi);
    let t = wanted;
    for (let i = 0; i < 3; i++) {
        const p = partsIn(timeZone, t);
        // Move by the gap between the wall clock at `t` and the wall clock asked for; zero once they match.
        const drift = Date.UTC(p.y, p.mo - 1, p.d, p.h, p.mi) - wanted;
        if (drift === 0) break;
        t -= drift;
    }
    return t;
}

/** The 'HH:MM' a moment falls on in a time zone. */
export function clockText(ms: number, timeZone: string): string {
    const p = partsIn(timeZone, ms);
    return `${String(p.h).padStart(2, '0')}:${String(p.mi).padStart(2, '0')}`;
}

/** The next schedule start strictly after `from` (ms); null when the schedule cannot be read. Mirrors the host's nextRun(). */
export function nextStartAt(task: Pick<Task, 'frequency' | 'at' | 'weekday' | 'timeZone'>, from: number = Date.now()): number | null {
    const timeZone = task.timeZone;
    if (task.frequency === 'hourly') return (Math.floor(from / 60_000) + 1) * 60_000;
    const [h, mi] = String(task.at ?? '').split(':').map(Number);
    if (!Number.isInteger(h) || !Number.isInteger(mi) || h < 0 || h > 23 || mi < 0 || mi > 59) return null;
    const now = partsIn(timeZone, from);
    for (let add = 0; add < 8; add++) {
        // Noon anchors the day so a DST shift never moves the calendar date.
        const day = partsIn(timeZone, zonedEpoch(now.y, now.mo, now.d + add, 12, 0, timeZone));
        if (task.frequency === 'weekdays' && (day.wd === 0 || day.wd === 6)) continue;
        if (task.frequency === 'weekly' && day.wd !== task.weekday) continue;
        const start = zonedEpoch(day.y, day.mo, day.d, h, mi, timeZone);
        if (start > from) return start;
    }
    return null;
}

/** The first `stopAt` (HH:MM) moment strictly after `startEpoch`; null when stopAt is not a valid time. */
export function stopAfterAt(startEpoch: number, stopAt: string, timeZone: string): number | null {
    const [h, mi] = String(stopAt ?? '').split(':').map(Number);
    if (!Number.isInteger(h) || !Number.isInteger(mi) || h < 0 || h > 23 || mi < 0 || mi > 59) return null;
    const s = partsIn(timeZone, startEpoch);
    const sameDay = zonedEpoch(s.y, s.mo, s.d, h, mi, timeZone);
    if (sameDay > startEpoch) return sameDay;
    const next = partsIn(timeZone, zonedEpoch(s.y, s.mo, s.d + 1, 12, 0, timeZone));
    return zonedEpoch(next.y, next.mo, next.d, h, mi, timeZone);
}

/** A duration as people read it: "15 h", "1 h 30 min", "45 min" — in the interface language. */
export function durationText(ms: number): string {
    const total = Math.max(0, Math.round(ms / 60_000));
    const h = Math.floor(total / 60), m = total % 60;
    return h > 0 && m > 0 ? tr('{0} h {1} min', [h, m]) : h > 0 ? tr('{0} h', [h]) : tr('{0} min', [m]);
}
