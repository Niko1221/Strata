import type { NativeInstance } from './native';
import { tr } from './i18n';

export function contextLabel(tokens: number) {
    if (tokens % 1048576 === 0) return `${tokens / 1048576}M`;
    if (tokens % 1024 === 0) return `${tokens / 1024}K`;
    return `${tokens.toLocaleString()} ${tr('tokens')}`;
}

export function validContext(value: unknown): value is number {
    return typeof value === 'number' && Number.isSafeInteger(value) && value > 0;
}

export function instanceContext(instance: NativeInstance) {
    const reported = instance.metrics?.engine?.max_context;
    return validContext(reported) ? reported : instance.context;
}

export function workNotice(instance: NativeInstance) {
    const live = instance.metrics?.live;
    return Number.isInteger(live?.running) && Number.isInteger(live?.queued)
        ? tr("{0} active · {1} queued. Finish or cancel requests first.", [live.running, live.queued])
        : tr("Finish or cancel this model’s requests before unloading it.");
}
