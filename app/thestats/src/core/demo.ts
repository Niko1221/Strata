import type { ChatSession, HistoryPoint, ModelInfo, RequestRow, Telemetry } from './types';

const now = Date.now();

const request = (id: string, prompt: string, tokens: number, tps: number, hit: number, minutesAgo: number): RequestRow => ({
  id,
  at: new Date(now - minutesAgo * 60_000).toISOString(),
  prompt,
  tokens,
  tps,
  hit,
  state: 'done',
});

export const DEMO_REQUESTS: RequestRow[] = [
  request('r1', 'The capital of France is', 256, 18.4, 0.974, 2),
  request('r2', 'Explain the thermal guard in one paragraph', 512, 17.9, 0.972, 9),
  request('r3', 'Write a Metal kernel for a 4-bit matvec', 384, 18.1, 0.976, 21),
  request('r4', 'Summarise the pack build log', 128, 19.2, 0.981, 34),
  request('r5', 'Draft the release notes for The Strats', 640, 17.4, 0.969, 51),
  request('r6', 'Why does a fanless Air throttle?', 192, 16.8, 0.971, 73),
];

function history(): HistoryPoint[] {
  const points: HistoryPoint[] = [];
  for (let i = 59; i >= 0; i--) {
    const wave = Math.sin(i / 5) * 0.9 + Math.cos(i / 11) * 0.5;
    points.push({
      t: now - i * 5_000,
      decode: 18.2 + wave + (i % 7 === 0 ? -0.8 : 0),
      prefill: 238 + Math.sin(i / 4) * 16,
      memory: 11.86 + Math.sin(i / 9) * 0.06,
      pressure: i > 44 && i < 50 ? 1 : 0,
    });
  }
  return points;
}

export function initialTelemetry(): Telemetry {
  return {
    source: 'demo',
    phase: 'generating',
    model: 'Qwen4-35B-A3B',
    quant: 'UD-Q2_K_XL',
    contextMax: 32_768,
    contextUsed: 3_214,
    decodeTps: 18.4,
    prefillTps: 241,
    memoryUsedGb: 11.9,
    memoryTotalGb: 17.18,
    memoryCapGb: 12.0,
    arenaGb: 7.0,
    weightsGb: 2.8,
    kvGb: 2.1,
    expertHit: 0.974,
    expertWindowMb: 54.4,
    windowMs: 62.3,
    tokensPerWindow: 1.13,
    acceptance: 0.124,
    tokensOut: 256,
    uptimeS: 5_412,
    requests: DEMO_REQUESTS,
    history: history(),
  };
}

let tick = 0;

/** A believable demo stream, so the shell is fully usable without an engine. */
export function nextTelemetry(previous: Telemetry): Telemetry {
  tick += 1;
  const active = tick % 24 < 17;
  const decode = active
    ? Math.max(14.8, Math.min(20.2, previous.decodeTps + (Math.random() - 0.5) * 0.55))
    : Math.max(0, previous.decodeTps * 0.55);
  const prefill = active ? 232 + Math.random() * 28 : previous.prefillTps * 0.7;
  const contextUsed = Math.min(previous.contextMax, previous.contextUsed + (active ? 7 : 0));
  const memory = Math.max(11.7, Math.min(12.0, previous.memoryUsedGb + (Math.random() - 0.5) * 0.02));
  const point: HistoryPoint = {
    t: Date.now(),
    decode,
    prefill,
    memory,
    pressure: tick % 41 > 34 ? 1 : 0,
  };
  return {
    ...previous,
    phase: active ? 'generating' : 'idle',
    decodeTps: decode,
    prefillTps: prefill,
    contextUsed,
    memoryUsedGb: memory,
    tokensOut: previous.tokensOut + (active ? 1 : 0),
    uptimeS: previous.uptimeS + 2,
    expertHit: Math.max(0.965, Math.min(0.981, previous.expertHit + (Math.random() - 0.5) * 0.0015)),
    windowMs: Math.max(59, Math.min(66, previous.windowMs + (Math.random() - 0.5) * 0.7)),
    tokensPerWindow: Math.max(1.08, Math.min(1.18, previous.tokensPerWindow + (Math.random() - 0.5) * 0.01)),
    history: [...previous.history.slice(-89), point],
  };
}

export const DEMO_MODELS: ModelInfo[] = [
  {
    id: 'qwen4-35b-a3b',
    name: 'Qwen4-35B-A3B',
    family: 'Qwen4',
    quant: 'UD-Q2_K_XL',
    sizeGb: 27.7,
    context: 131_072,
    tps: 18.4,
    loaded: true,
    fit: 'tight',
    note: 'The one running now. 256 experts, 8 active, streamed from SSD.',
  },
  {
    id: 'qwen3.8-27b',
    name: 'Qwen3.8-27B',
    family: 'Qwen3.8',
    quant: 'Q2_0',
    sizeGb: 18.2,
    context: 32_768,
    tps: 9.1,
    loaded: false,
    fit: 'tight',
    note: 'Dense. The old 16 GB ceiling made it a 9 tok/s model.',
  },
  {
    id: 'qwen4-8b',
    name: 'Qwen4-8B',
    family: 'Qwen4',
    quant: 'Q4_K_M',
    sizeGb: 5.1,
    context: 32_768,
    tps: 38.6,
    loaded: false,
    fit: 'fits',
    note: 'Small enough to stay resident. A good everyday chat model.',
  },
  {
    id: 'qwen3.8-4b',
    name: 'Qwen3.8-4B',
    family: 'Qwen3.8',
    quant: 'Q4_K_M',
    sizeGb: 2.6,
    context: 32_768,
    tps: 52.4,
    loaded: false,
    fit: 'fits',
    note: 'Fast, quiet, and easy on the battery. The fanless default.',
  },
];

export function demoSession(id: string, title: string, updated: number, messages: ChatSession['messages']): ChatSession {
  return { id, title, updated, messages };
}

export function initialSessions(): ChatSession[] {
  return [
    demoSession('s1', 'Qwen4 on the M5', now - 2 * 60_000, [
      {
        id: 'm1', role: 'user', at: now - 8 * 60_000,
        content: 'The capital of France is',
      },
      {
        id: 'm2', role: 'assistant', at: now - 8 * 60_000 + 12_000,
        content: 'Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin. The capital of the United Kingdom is London. The capital of Japan is Tokyo.',
      },
      {
        id: 'm3', role: 'user', at: now - 2 * 60_000,
        content: 'Good. Now tell me what the stats screen is showing.',
      },
      {
        id: 'm4', role: 'assistant', at: now - 2 * 60_000 + 8_000,
        content: 'Decode is around 18.4 tok/s at a 32k context. The expert stream is hitting 97.4% of its windows from the arena, about 54 MB per window, and the T=2 window is 62 ms. Memory is 11.9 GB planned against a 12.0 GB cap.',
      },
    ]),
    demoSession('s2', 'Thermal guard notes', now - 47 * 60_000, [
      {
        id: 'm5', role: 'user', at: now - 47 * 60_000,
        content: 'Why does the fanless Air slow down after thirteen minutes?',
      },
      {
        id: 'm6', role: 'assistant', at: now - 47 * 60_000 + 9_000,
        content: 'The chassis has no fan, so the SoC reaches its sustained power limit and the scheduler lowers clocks. Decode falls from about 18 tok/s to 10–13 tok/s. It recovers after a few minutes idle. The 95 °C guard backs the process off before macOS has to pause it.',
      },
    ]),
    demoSession('s3', 'Pack build log', now - 3 * 60 * 60_000, [
      {
        id: 'm7', role: 'user', at: now - 3 * 60 * 60_000,
        content: 'Did the rebuilt pack skip the fused tensors?',
      },
      {
        id: 'm8', role: 'assistant', at: now - 3 * 60 * 60_000 + 6_000,
        content: 'Yes. 621 tensors, zero fused rows, zero blk.40 rows. The four fused Qwen4 tensors are split into canonical row views at load, so the GGUF never has to be rewritten.',
      },
    ]),
  ];
}

export const DEMO_REPLIES = [
  'That is the shape of it. The app keeps the numbers in one place: decode, thermal pressure, the expert arena, and the context budget.',
  'The short answer: 32k at a 7.0 GB arena is the reliable default. 64k is close, 128k sits on the cap and is better for a single long read than for an overnight run.',
  'The guard reads thermal pressure without permission. The die sensor is different: macOS only gives it to a process with administrator approval, so The Strats asks first and never stores the password.',
  'You can see it in the throughput card: the T=2 windows carry most of the tokens, and the occasional T=4 window is a suffix draft that paid for itself. Turning suffix drafts off drops the rate to about 13.5 tok/s.',
  'That is a good next step. The MTP block in the Qwen4 GGUF is the biggest remaining speed win, but it is a real Metal port, not a flag.',
  'The Strats is deliberately modular: a small core for telemetry and preferences, a UI kit, and one folder per screen. The thermal helper is a separate process, so the front end can be replaced without touching it.',
];
