import { displayReading, requestStatus } from './monitor-display';
import { sampleAxis } from './monitor-chart';
import type { NativeFamily } from './native';
import type { MonitorState, RuntimeModel, ServeRequest } from './types';

interface SnapshotInput {
    data: MonitorState;
    model?: RuntimeModel;
    modelCount: number;
    catalog?: NativeFamily[];
    gpuName?: string;
    stale: boolean;
    historyStale?: boolean;
    simulated: boolean;
    diagnostics?: boolean;
}

const reading = (value?: number | null) => typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
const displayName = (name?: string) =>
    name && !/[/\\:\u0000-\u001f\u202a-\u202e\u2066-\u2069]|\.(gguf|strata|safetensors)\b/i.test(name) && name.length <= 64
        ? name.trim() : '';

function requestReading(request: ServeRequest) {
    return {
        status: requestStatus(request), rate: reading(request.tps), prefill: reading(request.promptTps),
        output: reading(request.tokensOut), prompt: reading(request.tokensIn),
        reused: reading(request.cachedTokens), durationMs: reading(request.durationMs),
        simulated: request.usageSource === 'demo',
    };
}

/** Freeze only approved fields at the click. No dashboard DOM, raw labels, IDs, logs or live object references. */
export function captureSnapshot({ data, model, modelCount, catalog, gpuName, stale, historyStale, simulated, diagnostics }: SnapshotInput) {
    const aggregate = !model && modelCount > 1;
    const single = !aggregate && !!(model || modelCount || data.variantId);
    const id = model?.variantId ?? data.variantId;
    const family = single && catalog?.find(f => f.sizes.some(s => s.id === id && !s.custom));
    const quant = family && family.sizes.find(s => s.id === id && !s.custom)?.model;
    const requests = (data.requests ?? []).filter(r => !model || r.instanceId === model.id || (!r.instanceId && modelCount <= 1));
    const display = displayReading({ ...data, requests });
    const source = data.telemetry?.throughput;
    const last = single && display.last ? requestReading(display.last) : null;
    const current = single && display.active ? {
        rate: display.writing ? reading(display.rate) : null,
        prefill: reading(display.reading ? display.rate : display.secondary),
        output: display.writing ? reading(data.generation?.done) : null,
        read: display.reading ? reading(data.prompt.done) : null,
        readingPrompt: display.reading,
    } : null;
    const hardware = data.hardware;
    const history = single ? data.history.slice(-60) : [];
    const { x, breaks } = sampleAxis(history.length, history.map(sample => sample.t));
    return {
        capturedAt: Date.now(), diagnostics: !!diagnostics, single, aggregate, modelCount,
        stale, historyStale: !!historyStale, estimated: source === 'estimated',
        simulated: simulated || source === 'demo' || !!last?.simulated,
        family: family ? displayName(family.title) : '',
        quant: quant && /^(?:(?:UD-|GSQ-RCO-)?I?Q\d[\w-]*|SQ-\d+|BF16|F16|NVFP4[\w-]*)$/i.test(quant) ? quant : '',
        context: single ? reading(data.context.maxTokens) : null,
        gpuName: displayName(gpuName),
        current, last,
        running: reading(data.queue.running), queued: reading(data.queue.waiting),
        history: history.map(s => reading(s.outputTps)), x, breaks,
        // Diagnostics have a separate, bounded and opt-in text preview.
        requests: diagnostics ? requests.slice(0, 12).map(requestReading) : [],
        system: diagnostics ? {
            cpu: reading(hardware.cpuLoad), ram: reading(hardware.ramUsedGb), totalRam: reading(hardware.ramTotalGb),
            gpu: reading(hardware.gpuLoad), vram: reading(hardware.vramUsedGb), temperature: reading(hardware.gpuTempC),
        } : null,
    };
}
export type MonitorSnapshot = ReturnType<typeof captureSnapshot>;
