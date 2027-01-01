import type { NativeInstance, NativeState } from './native';
import type { ApiKeyMetrics, CallerInfo, GpuReading, Hardware, MonitorSample, MonitorState, QueueEntry, ServeRequest } from './types';
import { gpuId, gpuCapacity, hasReading } from './monitor-hardware';
import { aggregatePhase, engineTime, latestCompleted, nativeActivity, phaseLabel } from './monitor-activity';

type Fields = Record<string, unknown>;
const fields = (item: unknown): item is Fields => !!item && typeof item === 'object' && !Array.isArray(item);
const list = (items: unknown): unknown[] => Array.isArray(items) ? items : [];
const text = (value: unknown) => typeof value === 'string' ? value : undefined;
const value = (n: unknown) => hasReading(n) ? n : null;
const bytes = (n: unknown) => hasReading(n) ? n / 1024 ** 3 : null;
const reading = (n: unknown) => value(n) ?? NaN;
const total = (list: (number | null)[]) => list.length && list.every(hasReading) ? list.reduce((sum,n) => sum + n, 0) : NaN;
const iso = (ms?: number) => hasReading(ms) ? new Date(ms).toISOString() : '';

/**
 * Project safe header-based caller info only (#10258 / #11627 / F-10).
 * Explicitly strips OS process inspection fields (`pid`, `proc`, `parent`, `script`, `exe`, `cmdline`)
 * so local process details stay strictly opt-in / off by default.
 */
export function sanitizeCaller(raw: unknown): CallerInfo | null {
  if (typeof raw === 'string') {
    const label = raw.trim().slice(0, 80);
    return label ? { label } : null;
  }
  if (!fields(raw)) return null;
  const label = (text(raw.label) ?? text(raw.name) ?? text(raw.client) ?? text(raw.kind) ?? '').trim().slice(0, 80);
  if (!label) return null;
  const kind = text(raw.kind)?.trim().slice(0, 40);
  const transport = text(raw.transport)?.trim().slice(0, 40);
  return { label, ...(kind ? { kind } : {}), ...(transport ? { transport } : {}) };
}

/** Parse engine `live.queue` entries in arrival order (#10258 / #11627 / #11634). */
function parseQueueEntries(live: Fields | undefined, modelLabel: string): QueueEntry[] {
  if (!live) return [];
  return list(live.queue).filter(fields).map((item, idx) => {
    const caller = sanitizeCaller(item.caller ?? item.client);
    const waitS = value(item.wait_s ?? item.wait_sec);
    const waitMs = waitS !== null ? Math.max(0, Math.round(waitS * 1000))
      : value(item.wait_ms) !== null ? Math.max(0, Math.round(Number(item.wait_ms))) : null;
    return {
      id: text(item.id) ?? `q-${idx}`,
      client: caller?.label ?? 'API client',
      model: text(item.model) ?? modelLabel,
      endpoint: text(item.endpoint),
      waitMs,
      state: item.state === 'generating' || item.state === 'running' ? 'generating' : 'queued',
      threadId: text(item.thread_id) ?? text(item.thread) ?? null,
    };
  });
}

/** Parse engine `metrics.api_keys` snapshot (#7067 / V-10). Uses display names/hints only — never raw keys. */
export function parseApiKeyMetrics(raw: unknown): ApiKeyMetrics | null {
  if (!fields(raw)) return null;
  const rawEntries = Array.isArray(raw.entries) ? raw.entries
    : Array.isArray(raw.keys) ? raw.keys
    : fields(raw.keys) ? Object.entries(raw.keys).map(([name, v]) => (fields(v) ? { name, ...v } : { name })) : [];
  const entries = rawEntries.filter(fields).map(e => {
    const name = (text(e.name) ?? text(e.label) ?? text(e.hint) ?? '').trim().slice(0, 80);
    if (!name) return null;
    return {
      name,
      active: Math.max(0, Math.round(value(e.active ?? e.in_flight) ?? 0)),
      limit: value(e.limit ?? e.max_slots ?? e.ceiling),
      reserved: value(e.reserved ?? e.reserve),
      requests: value(e.requests ?? e.total_requests),
      tokensIn: value(e.tokens_in ?? e.prompt_tokens),
      tokensOut: value(e.tokens_out ?? e.output_tokens),
      lastUsedAt: text(e.last_used_at) ?? null,
    };
  }).filter((e): e is NonNullable<typeof e> => e !== null);
  const unlistedRaw = fields(raw.unlisted) ? raw.unlisted : null;
  const unlisted = unlistedRaw ? {
    active: Math.max(0, Math.round(value(unlistedRaw.active) ?? 0)),
    limit: value(unlistedRaw.limit ?? unlistedRaw.max_slots),
  } : null;
  if (!entries.length && !unlisted) return null;
  return {
    slots: value(raw.slots ?? raw.total_slots),
    reservedTotal: value(raw.reserved_total ?? raw.reserved),
    entries,
    unlisted,
  };
}

function requestLog(instance: NativeInstance): ServeRequest[] {
  const occurrences = new Map<string, number>();
  return list(instance.metrics?.requests).filter(fields).map(r => {
    // Older engines send no request ID. Count ties within one timestamp so a
    // new request prepended to the log doesn't invalidate the reader's anchor.
    const key = String(r.id ?? `${instance.id}:${r.time ?? ''}`);
    const occurrence = occurrences.get(key) ?? 0;
    occurrences.set(key, occurrence + 1);
    const finishReason = (text(r.finish_reason) ?? text(r.finish))?.toLowerCase();
    const stopped = ['cancel', 'cancelled', 'canceled', 'disconnect', 'stopped'].includes(finishReason ?? '');
    const failed = !!r.error || r.state === 'error' || finishReason === 'error' || finishReason === 'failed';
    const promptTps = hasReading(r.prompt_ms) && r.prompt_ms > 0 && hasReading(r.prompt_tokens) &&
      hasReading(r.reused) && r.reused >= 0 && r.reused <= r.prompt_tokens
        ? (r.prompt_tokens - r.reused) / (r.prompt_ms / 1000)
        : null;
    const caller = sanitizeCaller(r.caller);
    return {
      id: occurrence ? `${key}:${occurrence}` : key,
      instanceId: instance.id, at: iso(engineTime(r.time)), client: caller?.label ?? 'Native engine',
      ...(caller ? { caller } : {}),
      endpoint: text(r.endpoint) ?? '/v1/chat/completions', state: failed ? 'error' : 'done',
      tokensIn: value(r.prompt_tokens), tokensOut: value(r.output_tokens), cachedTokens: value(r.reused),
      hitRate: value(r.hit_rate), pcieShare: value(r.pcie_share), durationMs: reading(r.duration_s) * 1000,
      model: instance.label, tps: value(r.decode_tok_s), promptTps, usageSource: 'reported',
      finishReason, cancelRequested: stopped,
    };
  });
}

// Native /mcp has shipped both status/state and tool/name spellings. Unavailable
// servers can omit the tool list altogether.
function mcpState(raw: unknown): MonitorState['mcp'] {
  if (!fields(raw)) return;
  const servers = list(raw.servers).filter(fields).map(server => {
    const tools = list(server.tools).flatMap(tool => {
      if (typeof tool === 'string') return [{ name: tool }];
      if (!fields(tool)) return [];
      const name = text(tool.name) ?? text(tool.tool);
      return name ? [{ name, description: text(tool.description) }] : [];
    });
    return {
      name: text(server.name) || '—',
      state: (text(server.state) ?? text(server.status) ?? 'unknown').toLowerCase(),
      transport: text(server.transport),
      info: fields(server.info) ? {name: text(server.info.name), version: text(server.info.version)} : undefined,
      error: text(server.error), tools,
    };
  });
  return { servers, tools: value(raw.tools) ?? servers.reduce((n, server) => n + server.tools.length, 0) };
}

function engineDevices(instance: NativeInstance, native: NativeState): Fields[] {
  const h = instance.metrics?.hardware;
  if (!h) return [];
  const devices = list(h.gpus).filter(fields);
  if (devices.length) return devices;
  const index = instance.gpus.length === 1 ? instance.gpus[0] :
    native.hardware?.gpus.length === 1 ? native.hardware.gpus[0].index : null;
  if (index === null) return [];
  return [{
    index, util: h.gpu_util, mem_used: h.gpu_mem_used, mem_total:h.gpu_mem_total,
    temp: h.gpu_temp, power: h.gpu_power, power_limit: h.gpu_power_limit,
    pcie_rx_mb: value(h.pcie_rx_mb) ?? h.gpu_pcie_rx_mb,
    pcie_gen: value(h.pcie_gen) ?? h.gpu_pcie_gen,
    pcie_gen_max: value(h.pcie_gen_max) ?? h.gpu_pcie_gen_max,
    pcie_width: value(h.pcie_width) ?? h.gpu_pcie_width,
  }];
}

/** Chat needs the device readings without projecting request logs or rebuilding chart history. */
export function nativeSensors(native: NativeState, inventory: Hardware | null) {
  // The host is shared. Each card keeps the timestamp of the model that reported
  // it, independently of the model chosen for the request log and charts.
  const reporting = native.instances.filter(i => i.metrics).sort((a,b) =>
    (engineTime(b.metrics?.time) ?? 0) - (engineTime(a.metrics?.time) ?? 0));
  const hardware = reporting.find(i => i.metrics?.hardware)?.metrics?.hardware;
  const devices = new Map<number, { data: Fields, at?: number }>();
  for (const instance of reporting) {
    for (const data of engineDevices(instance, native)) {
      if (hasReading(data.index) && !devices.has(data.index)) {
        devices.set(data.index, { data, at: engineTime(instance.metrics?.time) });
      }
    }
  }
  const gpus: GpuReading[] = (inventory?.gpus ?? []).map(gpu => {
    const device = devices.get(gpu.index), r = device?.data;
    return {
      id: gpuId(gpu), utilizationPct: value(r?.util), memoryUsedGb: bytes(r?.mem_used),
      memoryTotalGb:bytes(r?.mem_total), temperatureC: value(r?.temp), powerW: value(r?.power),
      powerLimitW: value(r?.power_limit), pcieRxMbs: value(r?.pcie_rx_mb), pcieGen: value(r?.pcie_gen),
      pcieGenMax: value(r?.pcie_gen_max), pcieWidth: value(r?.pcie_width),
      source: r ? 'sensor' : 'unavailable', sampledAt: iso(device?.at),
    };
  });

  return { reporting, hasHardware: !!hardware,
    sensors: {
      gpus, cpuLoad: value(hardware?.cpu_pct ?? hardware?.cpu), gpuLoad: value(hardware?.gpu_util),
      vramUsedGb: bytes(hardware?.gpu_mem_used), vramTotalGb: gpuCapacity(inventory?.gpus ?? []),
      ramUsedGb: bytes(hardware?.ram_used), ramTotalGb: bytes(hardware?.ram_total) ?? inventory?.memory.totalGb ?? NaN,
      gpuTempC: value(hardware?.gpu_temp), tempLimitC: 90, powerW: value(hardware?.gpu_power),
      powerLimitW: value(hardware?.gpu_power_limit), pcieRxMbs: value(hardware?.pcie_rx_mb) ?? value(hardware?.gpu_pcie_rx_mb),
      diskReadGbs: hasReading(hardware?.disk_read_mb) ? hardware.disk_read_mb / 1024 : null,
      diskWriteMbs: value(hardware?.disk_write_mb),
    },
  };
}

/** Native engine data, independent of the currently displayed host sensors. */
export function nativeMonitorData(native: NativeState, inventory: Hardware | null, selection = 'all'): MonitorState {
  const instances = native.instances;
  const selected = instances.length === 1 ? instances[0] : instances.find(i => i.id === selection);
  const scoped = selected ? [selected] : instances;
  const activity = scoped.map(nativeActivity);
  const phase = aggregatePhase(activity);
  const active = ['reading', 'thinking', 'generating'].includes(phase);
  const live = selected?.metrics?.live, engine = selected?.metrics?.engine;
  const readingSlot = list(live?.slots).filter(fields).find(s => s.state === 'reading');
  const promptTotal = hasReading(live?.prompt_total) && live.prompt_total > 0 ? live.prompt_total
    : hasReading(readingSlot?.prompt_tokens) && readingSlot.prompt_tokens > 0 ? readingSlot.prompt_tokens
    : phase === 'reading' && hasReading(live?.prompt_tokens) && live.prompt_tokens > 0 ? live.prompt_tokens
    : reading(live?.prompt_total);
  const promptDone = hasReading(live?.prompt_read) ? live.prompt_read
    : hasReading(readingSlot?.prompt_read) ? readingSlot.prompt_read
    : phase === 'reading' && hasReading(promptTotal) && promptTotal > 0 ? 0
    : reading(live?.prompt_read);
  const allRequests = instances.flatMap(requestLog);
  const latestByModel = latestCompleted(allRequests);
  const requests = (selected ? allRequests.filter(r => r.instanceId === selected.id) : allRequests)
    .sort((a,b) => a.at < b.at ? 1 : a.at > b.at ? -1 : 0);
  const last = selected && latestByModel[selected.id];
  const used = phase === 'reading' && hasReading(promptTotal) ? promptTotal
    : active ? reading(live?.prompt_tokens) + reading(live?.generated)
    : reading(last?.tokensIn) + reading(last?.tokensOut);
  const maxContext = hasReading(engine?.max_context) && engine.max_context > 0
    ? engine.max_context : reading(selected?.context);

  const { reporting, sensors, hasHardware } = nativeSensors(native, inventory);
  // Indexed arrays may be right aligned but do not establish true elapsed time.
  // Keep the relative positions for legacy plots, never backdate a missing clock.
  const metricInstance = selected ?? reporting[0];
  const raw = metricInstance?.metrics, historyRaw = raw?.history ?? {};
  const sampledAt = engineTime(raw?.time);
  const count = Math.max(0, ...Object.values(historyRaw).filter(Array.isArray).map(series => series.length));
  const at = (key: string, index: number) => {
    const series = historyRaw[key];
    return Array.isArray(series) ? value(series[index - (count - series.length)]) : null;
  };
  const reported = list(raw?.hardware?.gpus).filter(fields);
  const historyIndices = reported.length ? reported.map(gpu => gpu.index)
    : metricInstance?.gpus.length ? metricInstance.gpus
    : native.hardware?.gpus.length === 1 ? [native.hardware.gpus[0].index] : [];
  const gpuIds = (inventory?.gpus ?? []).filter(gpu => historyIndices.includes(gpu.index)).map(gpuId);
  const history = Array.from({length: count}, (_, index) => {
    const disk = at('disk_read_mb', index);
    const sample: MonitorSample = {
      t: sampledAt == null ? NaN : sampledAt - (count-index-1)*1000,
      outputTps: selected ? at('tok_s', index) : null,
      promptTps: selected ? at('prefill_tok_s_mean', index) : null,
      cpuLoad: at('cpu', index), ramUsedGb: bytes(at('ram_used', index)), gpuLoad: at('gpu_util', index),
      vramUsedGb: bytes(at('gpu_mem_used', index)), gpuTempC: at('gpu_temp', index),
      powerW: at('gpu_power', index), pcieRxMbs: at('pcie_rx_mb', index) ?? at('gpu_pcie_rx_mb', index),
      diskReadGbs: hasReading(disk) ? disk / 1024 : null, gpuIds,
    };
    if (gpuIds.length === 1) sample.gpus = [{
      id: gpuIds[0], source: 'sensor', sampledAt: index === count-1 ? iso(sampledAt) : '',
      utilizationPct: sample.gpuLoad, memoryUsedGb: sample.vramUsedGb, temperatureC: sample.gpuTempC,
      powerW: sample.powerW, pcieRxMbs: sample.pcieRxMbs,
    }];
    return sample;
  });

  const totals = scoped.map(instance => instance.metrics?.totals);
  const tokenTotal = (key: string) => total(totals.map(item => value(item?.[key])));
  const cache = selected?.metrics?.conversation_cache;
  const tokensIn = tokenTotal('prompt_tokens'), cachedTokens = tokenTotal('reused');
  const promptMs = tokenTotal('prompt_ms'), decodeMs = tokenTotal('decode_ms');
  const activeCaller = sanitizeCaller(live?.caller);
  const queueEntries = scoped.flatMap(inst => parseQueueEntries(inst.metrics?.live, inst.label));
  const queueOmitted = scoped.reduce((sum, inst) => sum + Math.max(0, Math.round(value(inst.metrics?.live?.queue_omitted) ?? 0)), 0);
  const apiKeys = parseApiKeyMetrics(raw?.api_keys);
  return {
    phase, phaseLabel: selected?.status === 'unloading' ? 'Unloading model'
      : selected?.held ? 'The engine stopped several times, so it is not started again for now.'
      : selected?.status === 'ready' && selected.phase === 'unavailable' ? 'Waiting for engine telemetry…'
      : phase === 'error' && selected?.error ? selected.error
      : phaseLabel[phase],
    variantId: selected?.model ?? null, sampledAt, latestByModel, history, requests,
    activeCaller, queueEntries, queueOmitted, apiKeys,
    telemetry: {
      throughput: raw ? 'engine' : 'unavailable', thermals: hasHardware ? 'sensor' : 'unavailable',
      memory: hasHardware ? 'sensor' : 'unavailable', context: selected && hasReading(used) ? 'reported' : 'unavailable',
    },
    prompt: {
      done: promptDone, total: promptTotal,
      pct: hasReading(promptDone) && hasReading(promptTotal) && promptTotal > 0
        ? Math.min(100, promptDone / promptTotal * 100) : NaN,
    },
    generation: {done: value(live?.generated), total: value(live?.max_tokens)},
    outputTps: selected ? activity[0].outputTps : NaN, promptTps: selected ? activity[0].promptTps : NaN,
    queue: {running: total(activity.map(row => row.active)), waiting: total(activity.map(row => row.queued))},
    context: {usedTokens: used, maxTokens: maxContext, pct: hasReading(used) && maxContext > 0 ? used/maxContext*100 : NaN},
    expertCache: {
      used: reading(engine?.expert_slots), total: reading(engine?.experts),
      memoryGb: hasReading(engine?.expert_cache_mib) ? engine.expert_cache_mib / 1024 : null,
      source: hasReading(engine?.expert_slots) ? 'engine' : 'unavailable',
    },
    hardware: sensors,
    mcp: mcpState(raw?.mcp),
    conversationCache: cache ? {
      source: 'engine', enabled: cache.enabled, parked: cache.parked, slots: cache.slots,
      memoryGb: bytes(cache.bytes) ?? undefined, budgetGb: hasReading(cache.budget_mib) ? cache.budget_mib / 1024 : undefined,
      parks: cache.parks, restores: cache.restores, evictions: cache.evictions,
      lastEvent: cache.last_event, lastAt: cache.last_at, lastTokens: cache.last_tokens,
      requests: cache.requests, requestsReused: cache.requests_reused, lastPrompt: cache.last_prompt,
      lastReused: cache.last_reused, diskOn: cache.disk_on === true, diskFiles: cache.disk_files,
      diskMemoryGb: hasReading(cache.disk_mib) ? cache.disk_mib / 1024 : undefined,
      diskWrites: cache.disk_writes, diskReads: cache.disk_reads,
    } : undefined,
    totals: {
      tokensIn, tokensOut: tokenTotal('output_tokens'), requests: tokenTotal('requests'), avgTps: NaN,
      since: selected?.loadedAt ?? instances[0]?.loadedAt ?? '', ttftMs: NaN, cachedTokens,
      uncachedTokens: tokensIn - cachedTokens, promptMs: hasReading(promptMs) ? promptMs : undefined,
      decodeMs: hasReading(decodeMs) ? decodeMs : undefined,
    },
  };
}

const sensorFields = ['utilizationPct','memoryUsedGb','memoryTotalGb','temperatureC','powerW','powerLimitW',
  'pcieRxMbs','pcieGen','pcieGenMax','pcieWidth','fanPct','clockMhz'] as const;
const systemFields = ['cpuLoad','ramUsedGb','ramTotalGb','diskReadGbs','diskWriteMbs'] as const;
const deviceFields = ['cpuTempC','ssdTempC','energyWh','gpuLoad','gpuTempC','vramUsedGb','vramTotalGb',
  'powerW','powerLimitW','pcieRxMbs'] as const;

/** Merge per field, matching the same device. Missing readings can fall back to
 * the host, including per-socket CPU use. Zero power and idle sensors are valid. */
export function withHostSensors<T extends Pick<MonitorState, 'hardware'>>(live: T, host: MonitorState | null, preferHost = false): T {
  const sensors = host?.hardware;
  if (!sensors) return live;
  const demo = Object.values(host.telemetry ?? {}).includes('demo');
  // The host can report actual CPU/disk counters alongside simulated GPU data.
  const useSystem = (!demo || host.telemetry?.system === 'sensor') && host.telemetry?.system !== 'demo';
  const hardware = {...live.hardware};
  if (useSystem) {
    for (const key of systemFields) {
      const fallback = sensors[key];
      if ((preferHost || !hasReading(hardware[key])) && hasReading(fallback)) hardware[key] = fallback;
    }
    if (sensors.cpus?.length && (preferHost || !hardware.cpus?.length)) hardware.cpus = sensors.cpus;
  }
  if (!demo) for (const key of deviceFields) {
    const fallback = sensors[key];
    if ((preferHost || !hasReading(hardware[key])) && hasReading(fallback)) hardware[key] = fallback;
  }
  const hostGpus = sensors.gpus?.filter(g => g.source !== 'demo' && (!demo || g.source === 'sensor'));
  hardware.gpus = hardware.gpus?.length ? hardware.gpus.map(gpu => {
    const hostGpu = hostGpus?.find(g => g.id === gpu.id);
    if (!hostGpu) return gpu;
    const merged = {...gpu};
    for (const key of sensorFields) {
      const fallback = hostGpu[key];
      if ((preferHost || !hasReading(gpu[key])) && hasReading(fallback)) merged[key] = fallback;
    }
    if (!sensorFields.some(key => hasReading(gpu[key])) || (preferHost && sensorFields.some(key => hasReading(hostGpu[key])))) {
      merged.source = hostGpu.source;
      merged.sampledAt = hostGpu.sampledAt;
    }
    return merged;
  }) : hostGpus;
  return {...live, hardware};
}
