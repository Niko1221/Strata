import { localeTag, tr } from './i18n';
import type { MonitorSnapshot } from './snapshot';

export interface SnapshotOptions {
    model: boolean;
    gpu: boolean;
    last: boolean;
    system: boolean;
    requests: boolean;
}

const number = (value: number | null, digits = 0) => value === null ? '—' :
    value.toLocaleString(localeTag(), { maximumFractionDigits: digits, minimumFractionDigits: digits });
const parts = (...values: (string | false)[]) => values.filter(Boolean).join(' · ');

/** The image, accessible description, clipboard and drafts share the same redaction choices. */
export function snapshotCard(s: MonitorSnapshot, options: SnapshotOptions) {
    const last = !s.current || options.last;
    const result = last ? s.last : s.current;
    const reading = !last && s.current?.readingPrompt;
    const queue = !s.single;
    const history = s.history.some(v => v !== null) ? s.history : [];
    const badge = parts(tr('Monitor'), s.simulated && tr('Sample data'), s.estimated && tr('Estimated'),
        s.stale ? tr('Updates paused') : s.historyStale && !!history.length && tr('History paused'));
    const title = s.aggregate ? tr('All models ({0})', [number(s.modelCount)]) : queue ? tr('Request queue')
        : options.model && s.family ? s.family : tr('Local model');
    const subtitle = parts(s.quant, !!s.context && tr('{0} context', [
        s.context % 1024 === 0 ? number(s.context / 1024) + 'K' : number(s.context),
    ]), options.gpu && s.gpuName);
    const label = queue ? tr('Active requests') : reading ? tr('Prompt reading')
        : last && result ? tr('Average generation · last reply') : !result ? tr('Generation speed')
        : s.stale ? tr('Last generation speed') : tr('Generation speed at capture');
    const metric = queue ? s.running : (reading ? result?.prefill : result?.rate) ?? null;
    const value = number(metric, queue || reading ? 0 : 1);
    const unit = queue || metric === null ? '' : 'tok/s';
    const note = queue ? tr('Across all models') : !result ? tr('No completed replies')
        : reading ? s.current?.read != null ? tr('{0} tokens read', [number(s.current.read)]) : ''
        : parts(result.output !== null && tr('{0} tokens generated', [number(result.output)]),
            last && s.last?.durationMs != null && number(s.last.durationMs / 1000, 1) + ' s');
    const plotLabel = queue ? tr('Queued requests') : history.length
        ? parts(tr('Recent history at capture'), history.length === 1 ? tr('1 sample') : tr('{0} samples', [number(history.length)]), 'tok/s')
        : tr('No generation history');
    const queueCount = queue ? number(s.queued) : '';
    const footer = queue ? tr('Loaded models') : reading ? tr('Context limit') : tr('Prompt reading');
    const footerValue = queue ? number(s.modelCount) : reading ? number(s.context)
        : result?.prefill == null ? '—' : number(result.prefill) + ' tok/s';
    const summary = [parts('Strata', badge), parts(title, subtitle), parts(label, (value + ' ' + unit).trim()), note,
        parts(plotLabel, queueCount), parts(footer, footerValue)].filter(Boolean).join('\n');
    return { badge, title, subtitle, label, value, unit, note, history, x: s.x, breaks: s.breaks, plotLabel, queueCount, footer, footerValue, summary };
}

export function diagnosticsText(s: MonitorSnapshot, options: SnapshotOptions, summary: string) {
    const text = [summary];
    const system = s.system;
    if (system && options.system) {
        text.push('', tr('System readings · all apps'));
        const rows: [string, number | null, string][] = [
            [tr('CPU load'), system.cpu, '%'], [tr('System RAM'), system.ram, ' GB'],
            [tr('Total RAM'), system.totalRam, ' GB'], [tr('GPU load'), system.gpu, '%'],
            [tr('GPU memory'), system.vram, ' GB'], [tr('GPU temperature'), system.temperature, ' °C'],
        ];
        for (const [label, value, unit] of rows)
            if (value !== null) text.push(parts(label, number(value, 1) + unit));
    }
    if (options.requests && s.requests.length) {
        text.push('', tr('Recent requests'), parts(tr('Status'), tr('Prompt'), tr('Reused'), tr('Output'), 'tok/s', tr('Duration')));
        for (const r of s.requests) text.push(parts(tr(r.status), number(r.prompt), number(r.reused), number(r.output), number(r.rate, 1),
            r.durationMs === null ? '—' : number(r.durationMs / 1000, 1) + ' s'));
    }
    return text.join('\n');
}
