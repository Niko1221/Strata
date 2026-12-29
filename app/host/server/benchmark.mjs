/**
 * 4-stage sequential streaming benchmark (Conversation, Structured JSON, Prose, Prefill)
 * plus privacy scrubbing and legacy report normalization.
 *
 * Prompts and filler() match strata-cards (32,700 chars, SHA-256
 * ce2ee52182e24b6a7297421ba346f74c7f40194f36ac7e016ecbadac2811cef3).
 */
import { randomInt } from 'node:crypto';
import { effortWord } from './effort-word.mjs';
import { cancelOnAbort } from './stream-abort.mjs';

export const BENCHMARK_STAGES = Object.freeze([
  Object.freeze({ id: 'conv', label: 'Conversation', kind: 'write', maxTokens: 1200, temperature: 0.6 }),
  Object.freeze({ id: 'struct', label: 'Structured JSON', kind: 'write', maxTokens: 2048, temperature: 0 }),
  Object.freeze({ id: 'prose', label: 'Prose', kind: 'write', maxTokens: 1200, temperature: 0.6 }),
  Object.freeze({ id: 'prefill', label: 'Prefill', kind: 'read', maxTokens: 32, temperature: 0 }),
]);

/** 0 = run every writing stage to natural completion so the engine always returns exact timings. */
export const DEFAULT_WRITE_BUDGET_MS = 0;
export const DEFAULT_WRITE_TIMEOUT_MS = 180_000;
export const DEFAULT_PREFILL_TIMEOUT_MS = 180_000;
const FILLER_CHARS = 32_700;
const FILLER_CHARS_PER_TOKEN = 32_700 / 16_210;

const SYLLABLES = [
  'ba', 'ko', 'ne', 'tri', 'su', 'mx', 'dh', 'ra', 'qu', 'li', 'vo', 'ze', 'pro', 'net', 'sync', 'dat', 'mon',
  'gw', 'ssl', 'rpc', 'ftp', 'smt', 'ldap', 'ntp', 'x11',
];
const WORDS = [
  'service', 'gateway', 'remote', 'control', 'protocol', 'server', 'agent', 'daemon', 'transfer', 'session',
  'monitor', 'relay', 'name', 'mail', 'port', 'bridge', 'access', 'message', 'registry', 'channel',
];

let cachedFiller = null;

/** Deterministic 32,700-char prompt filler matching bench.rs bit-for-bit. */
export function filler() {
  if (cachedFiller !== null) return cachedFiller;
  let a = 20260910 >>> 0;
  const pick = n => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul((a ^ (a >>> 15)) >>> 0, (1 | a) >>> 0) >>> 0;
    t = ((t + (Math.imul((t ^ (t >>> 7)) >>> 0, (61 | t) >>> 0) >>> 0)) ^ t) >>> 0;
    const r = (t ^ (t >>> 14)) >>> 0;
    return Number((BigInt(r) * BigInt(n)) >> 32n);
  };
  const parts = [];
  let len = 0;
  while (len < FILLER_CHARS) {
    let line = '';
    const count = 3 + pick(3);
    for (let i = 0; i < count; i++) line += SYLLABLES[pick(SYLLABLES.length)];
    const port = 1 + pick(65535);
    const proto = pick(2) === 0 ? 'tcp' : 'udp';
    line += `\t\t${port}/${proto}\t\t# ${WORDS[pick(WORDS.length)]}`;
    if (pick(2) === 0) line += ` ${WORDS[pick(WORDS.length)]}`;
    line += '\n';
    parts.push(line);
    len += line.length;
  }
  cachedFiller = parts.join('').slice(0, FILLER_CHARS);
  return cachedFiller;
}

/** Build the prefill text, shortened when the model's active context is under 18K. */
export function prefillText(maxContext, now = Date.now) {
  const full = filler();
  const ctx = Number(maxContext);
  let body = full;
  let shortened = false;
  if (Number.isFinite(ctx) && ctx > 0 && ctx < 18_000) {
    const targetTokens = Math.max(512, Math.min(16_000, Math.floor(ctx * 0.72) - 96));
    const maxChars = Math.min(full.length, Math.max(1024, Math.floor(targetTokens * FILLER_CHARS_PER_TOKEN)));
    if (maxChars < full.length) {
      const cut = full.slice(0, maxChars);
      const nl = cut.lastIndexOf('\n');
      body = nl > 512 ? cut.slice(0, nl + 1) : cut;
      shortened = true;
    }
  }
  const prompt = `Document ${now()}:\n${body}\n\nIn one sentence, what is this document?`;
  const estimatedTokens = Math.max(1, Math.round(body.length / FILLER_CHARS_PER_TOKEN));
  return { prompt, shortened, estimatedTokens };
}

/** Build the chat completion request payload for one benchmark stage with thinking turned OFF per model family. */
export function stagePayload(id, instance, { maxContext, now = Date.now } = {}) {
  const model = instance?.apiModelId || instance?.model || 'local';
  const effort = effortWord(instance ?? {}, 'off');
  let prompt;
  let maxTokens;
  let temperature;
  let estimatedPromptTokens = null;
  let shortened = false;

  if (id === 'conv') {
    prompt = 'Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.';
    maxTokens = 1200;
    temperature = 0.6;
  } else if (id === 'struct') {
    prompt = 'Output a JSON array of 200 objects with no prose and no markdown code fences. Every object must have these exact keys and values in order: "id" (sequential integer 1..200), "status" ("active"), "region" ("us-east-1"), "role" ("worker"), "tier" ("standard"), "enabled" (true), "tags" (["prod","v1"]). Start immediately with [ and end with ].';
    maxTokens = 2048;
    temperature = 0;
  } else if (id === 'prose') {
    prompt = 'Write an essay on the Odyssey.';
    maxTokens = 1200;
    temperature = 0.6;
  } else if (id === 'prefill') {
    const built = prefillText(maxContext, now);
    prompt = built.prompt;
    estimatedPromptTokens = built.estimatedTokens;
    shortened = built.shortened;
    maxTokens = 32;
    temperature = 0;
  } else {
    throw new Error(`Unknown benchmark stage: ${id}`);
  }

  return {
    payload: {
      model,
      messages: [{ role: 'user', content: prompt }],
      max_tokens: maxTokens,
      temperature,
      ...(id === 'struct' ? { presence_penalty: 0 } : {}),
      stream: true,
      stream_options: { include_usage: true },
      enable_thinking: false,
      reasoning_effort: effort,
      chat_template_kwargs: { enable_thinking: false },
    },
    estimatedPromptTokens,
    shortened,
  };
}

const round1 = n => Math.round(n * 10) / 10;

/** Remove directory paths, drive letters, file extensions, tokens, and control characters from a display string. */
export function sanitizeLabel(raw, { max = 96, fallback = '' } = {}) {
  if (typeof raw !== 'string') return fallback;
  let text = raw.replace(/[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]/g, '').trim();
  if (!text) return fallback;
  // Strip Windows drive paths or Unix paths (keep basename only if it looks like a filesystem path).
  if (/^[a-zA-Z]:[\\/]/.test(text) || /^\\\\/.test(text) || /^\/(?:home|users|var|tmp|opt|mnt|Volumes|private|root)\b/i.test(text) || text.includes('\\')) {
    const parts = text.split(/[\\/]+/).filter(Boolean);
    text = parts.at(-1) ?? '';
  }
  // Never keep raw bearer/API key fragments.
  text = text.replace(/\b(?:sk|ghp|hf)_[A-Za-z0-9_-]{8,}\b/g, '').trim();
  // Strip local weight file extensions & multi-shard suffixes.
  text = text
    .replace(/-\d{5}-of-\d{5}(?=\.(?:gguf|strata|safetensors)\b|$)/i, '')
    .replace(/\.(?:gguf|strata|safetensors|bin|part)$/i, '')
    .trim();
  if (!text) return fallback;
  return text.slice(0, max);
}

/** Build a clean model display name (never a file path) for cards & filenames. */
export function cleanModelName(rawModel, { catalog, installedModel } = {}) {
  if (catalog?.families && installedModel) {
    for (const family of catalog.families) {
      const hit = (family.sizes ?? []).find(s => s.id === installedModel);
      if (hit && !hit.custom) {
        return sanitizeLabel(family.title || hit.model || installedModel, { max: 96, fallback: 'Local model' });
      }
    }
  }
  const raw = String(rawModel ?? '').trim();
  // Preserve org/model format like "Qwen/Qwen3.8-Flash-Next" when it has exactly one slash and is not a path.
  if (/^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(raw) && !/\.(?:gguf|strata|safetensors)$/i.test(raw)) {
    return raw.slice(0, 96);
  }
  return sanitizeLabel(raw, { max: 96, fallback: 'Local model' });
}

/** Build a clean filename for saved Benchmark cards (never "Monitor"). */
export function benchmarkFilename(result) {
  const modelRaw = cleanModelName(result?.model ?? 'Model');
  const modelPart = modelRaw
    .replace(/^[^/]+\//, '')
    .replace(/[^A-Za-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48) || 'Model';
  const at = typeof result?.at === 'number' && Number.isFinite(result.at)
    ? new Date(result.at)
    : typeof result?.at === 'string' && Number.isFinite(Date.parse(result.at))
      ? new Date(Date.parse(result.at))
      : new Date();
  const date = at.toISOString().slice(0, 10);
  return `Strata-Benchmark-${modelPart}-${date}.png`;
}

function normalizeVendor(value) {
  const s = typeof value === 'string' ? value.trim().toLowerCase() : '';
  if (!s) return '';
  if (s === 'cuda' || s === 'nvidia') return 'nvidia';
  if (s === 'hip' || s === 'rocm' || s === 'amd') return 'amd';
  if (s === 'sycl' || s === 'oneapi' || s === 'intel') return 'intel';
  if (s === 'metal' || s === 'apple') return 'apple';
  if (s === 'cpu') return 'cpu';
  return '';
}

function gpuVendor(g) {
  if (!g || typeof g !== 'object') return '';
  const direct = normalizeVendor(g.vendor) || normalizeVendor(g.backend);
  if (direct) return direct;
  const name = String(g.name ?? '');
  if (/\b(?:nvidia|geforce|rtx|gtx|quadro|tesla|titan|gb10|h100|h200|b100|b200|a100|l40)\b/i.test(name)) return 'nvidia';
  if (/\b(?:amd|radeon|instinct|firepro|rx\s*\d|r9700|strix)\b/i.test(name)) return 'amd';
  if (/\b(?:intel|arc\b|uhd\s*graphics|iris\b)/i.test(name)) return 'intel';
  if (/\b(?:apple|m[1-9]\b)/i.test(name)) return 'apple';
  return '';
}

function gpuMemoryGb(g) {
  if (!g || typeof g !== 'object') return 0;
  for (const val of [g.unified_gb, g.vram_gb, g.vramGb]) {
    const n = Number(val);
    if (Number.isFinite(n) && n > 0) return n;
  }
  const mib = Number(g.vram_total_mib ?? g.vramMib ?? 0);
  if (Number.isFinite(mib) && mib > 0) return mib / 1024;
  const bytes = Number(g.mem_total ?? g.vram_bytes ?? 0);
  if (Number.isFinite(bytes) && bytes > 0) return bytes / (1024 ** 3);
  return 0;
}

function isSoftwareAdapter(g) {
  if (!g || typeof g !== 'object') return true;
  if (g.software === true) return true;
  if (normalizeVendor(g.vendor) === 'cpu' || normalizeVendor(g.backend) === 'cpu') return true;
  const name = String(g.name ?? '').trim();
  return /^(?:CPU(?: only)?$|Microsoft Basic (?:Display|Render)\b|llvmpipe\b|Remote Desktop\b|Virtual Display\b)/i.test(name);
}

function isLargeUmaGpu(g) {
  if (!g || typeof g !== 'object') return false;
  const vendor = gpuVendor(g);
  if (vendor === 'apple') return true;
  const unifiedGb = Number(g.unified_gb ?? 0);
  if (Number.isFinite(unifiedGb) && unifiedGb >= 8) return true;
  const hint = `${g.arch ?? ''} ${g.name ?? ''}`;
  if (/\bgfx115[01]\b|\bstrix\s*(?:halo|point)\b|\b80[456]0s\b/i.test(hint)) return true;
  return (g.uma === true || g.unified === true) && gpuMemoryGb(g) > 2;
}

function isTinyIntegratedDisplay(g) {
  if (!g || typeof g !== 'object') return true;
  if (isSoftwareAdapter(g)) return true;
  if (isLargeUmaGpu(g)) return false;
  const mem = gpuMemoryGb(g);
  const name = String(g.name ?? '').trim();
  if (/^(?:AMD\s+)?Radeon(?:\(TM\))?\s+Graphics$/i.test(name) && mem <= 2) return true;
  if (/\bIntel(?:\(R\))?\s+(?:UHD|HD|Iris(?:\s+Xe)?)\s*Graphics\b/i.test(name) && mem <= 2) return true;
  if (g.integrated === true && mem <= 2) return true;
  if (g.uma === true && mem <= 2) return true;
  if (mem > 0 && mem <= 2 && /^(?:amd|intel)$/.test(gpuVendor(g))) return true;
  if (mem === 0 && !g.uma && !g.unified) return true;
  return false;
}

function filterVendorPool(list, targetVendor) {
  const nonSoftware = list.filter(g => g && !isSoftwareAdapter(g));
  if (!nonSoftware.length) return [];
  let pool = nonSoftware;
  if (targetVendor) {
    const matched = pool.filter(g => gpuVendor(g) === targetVendor);
    if (matched.length) pool = matched;
    else return [];
  }
  const usable = pool.filter(g => g.usable !== false);
  if (usable.length) pool = usable;
  const discrete = pool.filter(g => !isTinyIntegratedDisplay(g));
  if (discrete.length) pool = discrete;
  return pool;
}

function selectByWantedIndices(pool, wanted) {
  if (!wanted.length || !pool.length) return [];
  const bySensorIdx = new Map();
  const byIdx = new Map();
  for (const g of pool) {
    if (Number.isInteger(g.sensorIndex) && !bySensorIdx.has(g.sensorIndex)) bySensorIdx.set(g.sensorIndex, g);
    if (Number.isInteger(g.index) && !byIdx.has(g.index)) byIdx.set(g.index, g);
  }
  const picked = [];
  const seen = new Set();
  for (const idx of wanted) {
    const hit = bySensorIdx.get(idx) ?? byIdx.get(idx) ?? (idx >= 0 && idx < pool.length ? pool[idx] : null);
    if (hit && !seen.has(hit)) {
      seen.add(hit);
      picked.push(hit);
    }
  }
  return picked;
}

/** Resolve active GPUs and total GPU memory actually used by the instance. */
export function resolveActiveHardware({ instance, nativeHardware, hostHardware, backend = null }) {
  const nativeGpus = Array.isArray(nativeHardware?.gpus) ? nativeHardware.gpus : [];
  const hostGpus = Array.isArray(hostHardware?.gpus) ? hostHardware.gpus : [];
  const reportedGpus = Array.isArray(instance?.metrics?.hardware?.gpus) ? instance.metrics.hardware.gpus : [];

  const targetVendor =
    normalizeVendor(backend) ||
    normalizeVendor(instance?.backend) ||
    normalizeVendor(instance?.metrics?.engine?.backend) ||
    normalizeVendor(nativeHardware?.engine_vendor) ||
    normalizeVendor(nativeHardware?.backend) ||
    normalizeVendor(hostHardware?.accelerator?.backend) ||
    '';

  const wanted = Array.isArray(instance?.gpus) && instance.gpus.length
    ? instance.gpus.filter(Number.isFinite)
    : reportedGpus.map(g => g?.index).filter(Number.isFinite);

  // 1) Prefer real GPU descriptors reported directly by the running engine when they carry name + memory.
  const namedReported = reportedGpus.filter(g => g && !isSoftwareAdapter(g) && sanitizeLabel(g.name ?? '', { max: 80 }) && (gpuMemoryGb(g) > 0 || isLargeUmaGpu(g)));
  let used = [];
  if (namedReported.length) {
    const reportedPool = targetVendor ? filterVendorPool(namedReported, targetVendor) : filterVendorPool(namedReported, '');
    used = reportedPool.length ? reportedPool : namedReported;
  }

  // 2) Otherwise resolve against Control's nativeHardware (filtered by active backend vendor BEFORE indexing)
  //    or hostHardware.gpus, excluding tiny integrated display adapters whenever a real GPU exists.
  if (!used.length) {
    const sources = nativeGpus.length && hostGpus.length
      ? [nativeGpus, hostGpus]
      : nativeGpus.length
        ? [nativeGpus]
        : [hostGpus];

    let pool = [];
    if (targetVendor) {
      for (const src of sources) {
        pool = filterVendorPool(src, targetVendor);
        if (pool.length) break;
      }
    }
    if (!pool.length) {
      for (const src of sources) {
        const clean = filterVendorPool(src, '');
        if (clean.length) {
          // If multiple vendors exist without an explicit backend hint, pick the dominant discrete vendor (prefer NVIDIA, else max VRAM).
          const vendors = [...new Set(clean.map(gpuVendor).filter(Boolean))];
          if (vendors.length > 1) {
            const preferred = vendors.includes('nvidia')
              ? 'nvidia'
              : gpuVendor([...clean].sort((a, b) => gpuMemoryGb(b) - gpuMemoryGb(a))[0]);
            pool = filterVendorPool(clean, preferred);
          } else {
            pool = clean;
          }
          if (pool.length) break;
        }
      }
    }

    if (wanted.length && pool.length) {
      used = selectByWantedIndices(pool, wanted);
    }
    if (!used.length && pool.length) {
      const withMem = pool.filter(g => gpuMemoryGb(g) > 0 || isLargeUmaGpu(g));
      used = withMem.length ? withMem : pool;
    }
  }

  const gpuNames = used
    .map(g => sanitizeLabel(g.name ?? '', { max: 80 }))
    .filter(Boolean);
  const gpu = gpuNames.join(' + ');

  let memTotal = 0;
  for (const g of used) {
    const vram = gpuMemoryGb(g);
    if (Number.isFinite(vram) && vram > 0) memTotal += vram;
  }
  const memory = memTotal > 0 ? `${Math.round(memTotal)} GB` : '';

  const cpuRaw = hostHardware?.cpu?.model ?? hostHardware?.processors?.[0]?.model ?? nativeHardware?.cpu?.name ?? '';
  const cpu = sanitizeLabel(cpuRaw, { max: 96 });
  const ramGb = Number(nativeHardware?.ram_gb ?? hostHardware?.memory?.totalGb ?? 0);
  const ram = Number.isFinite(ramGb) && ramGb > 0 ? `${Math.round(ramGb)} GB` : '';

  return { gpu, memory, cpu, ram };
}

/** Produce a strictly sanitized payload safe to pass to `strata-cards` (no paths, hostnames, or keys). */
export function sanitizeBenchmarkForCard(result, { showGpu = true, showCpu = true, showRam = true } = {}) {
  const rows = {};
  for (const stage of BENCHMARK_STAGES) {
    const row = result?.rows?.[stage.id];
    const tps = Number(row?.tps);
    if (!Number.isFinite(tps) || tps <= 0) continue;
    const cleanRow = { tps: stage.id === 'prefill' ? Math.round(tps) : round1(tps) };
    if (row?.est === true) cleanRow.est = true;
    const n = Number(row?.n);
    if (Number.isFinite(n) && n > 0) cleanRow.n = Math.round(n);
    rows[stage.id] = cleanRow;
  }
  const atMs = typeof result?.at === 'number' && Number.isFinite(result.at)
    ? result.at
    : typeof result?.at === 'string' && Number.isFinite(Date.parse(result.at))
      ? Date.parse(result.at)
      : Date.now();
  const rawBuild = sanitizeLabel(String(result?.build ?? ''), { max: 40 });
  const build = rawBuild ? (rawBuild.startsWith('v') ? rawBuild : `v${rawBuild}`) : '';
  return {
    at: atMs,
    model: cleanModelName(result?.model ?? 'Local model'),
    quant: sanitizeLabel(String(result?.quant ?? ''), { max: 48 }),
    gpu: showGpu ? sanitizeLabel(String(result?.gpu ?? ''), { max: 160 }) : '',
    memory: showGpu ? sanitizeLabel(String(result?.memory ?? ''), { max: 32 }) : '',
    cpu: showCpu ? sanitizeLabel(String(result?.cpu ?? ''), { max: 96 }) : '',
    ram: showRam ? sanitizeLabel(String(result?.ram ?? ''), { max: 32 }) : '',
    build,
    rows,
  };
}

/** Normalize either v2 (4-stage) or legacy (single 200-token) native-benchmark.json for API callers. */
export function normalizeBenchmarkReport(raw) {
  if (!raw || typeof raw !== 'object') return null;
  if (raw.rows && typeof raw.rows === 'object') {
    const seed = Number.isInteger(raw.seed) && raw.seed > 0 ? raw.seed : 1;
    return { ...raw, seed };
  }
  // Legacy 200-token format: preserve existing fields AND synthesize a readable conv/prefill view if tps is present.
  const outTps = Number(raw.outputTps);
  const promptTps = Number(raw.promptTps);
  const rows = {};
  if (Number.isFinite(outTps) && outTps > 0) rows.conv = { tps: round1(outTps) };
  if (Number.isFinite(promptTps) && promptTps > 0) rows.prefill = { tps: Math.round(promptTps), ...(raw.tokensIn > 0 ? { n: Math.round(raw.tokensIn) } : {}) };
  const at = typeof raw.at === 'number' ? raw.at : Number.isFinite(Date.parse(raw.at)) ? Date.parse(raw.at) : Date.now();
  return {
    ...raw,
    legacy: true,
    seed: Number.isInteger(raw.seed) && raw.seed > 0 ? raw.seed : 1,
    at,
    model: cleanModelName(raw.model ?? 'Local model'),
    rows,
  };
}

/** Stream one stage over SSE with optional writing-stage time cap (returns null if stage produced no measurable speed). */
async function runSingleStage({
  stage,
  instance,
  fetcher,
  userSignal,
  maxContext,
  stageBudgetMs,
  prefillTimeoutMs,
  onTick,
  now,
}) {
  const { payload, estimatedPromptTokens, shortened } = stagePayload(stage.id, instance, { maxContext, now });
  const stageController = new AbortController();
  const onUserAbort = () => stageController.abort(userSignal.reason ?? new Error('Benchmark stopped.'));
  if (userSignal?.aborted) throw Object.assign(new Error('Benchmark stopped.'), { name: 'AbortError', cancelled: true });
  userSignal?.addEventListener('abort', onUserAbort, { once: true });

  let capped = false;
  let capTimer = null;
  let guardTimer = null;
  const startedAt = now();
  let firstTokenAt = null;
  let lastTokenAt = null;
  let chunks = 0;
  let chars = 0;
  let timings = null;
  let usage = null;
  let lastTickAt = 0;

  const armWriteCap = () => {
    if (stage.kind !== 'write' || capTimer || stageBudgetMs <= 0) return;
    capTimer = setTimeout(() => {
      capped = true;
      stageController.abort(new Error('stage_budget_reached'));
    }, stageBudgetMs);
    capTimer.unref?.();
  };

  const guardMs = stage.kind === 'write'
    ? (stageBudgetMs > 0 ? Math.max(60_000, stageBudgetMs * 3) : DEFAULT_WRITE_TIMEOUT_MS)
    : prefillTimeoutMs;
  guardTimer = setTimeout(() => {
    capped = true;
    stageController.abort(new Error('stage_timeout'));
  }, guardMs);
  guardTimer.unref?.();

  // JSON averages ~2.5 chars/token (short punctuation & keys), prose/conversation ~4 chars/token.
  const charsPerToken = stage.id === 'struct' ? 2.5 : 4;
  const estimateTokens = () => (chunks > 0 ? (chars / chunks < 6 ? chunks : Math.ceil(chars / charsPerToken)) : 0);

  const emitLive = (force = false) => {
    const t = now();
    if (!force && t - lastTickAt < 200) return;
    lastTickAt = t;
    const elapsedMs = t - startedAt;
    const decodeMs = firstTokenAt !== null ? t - firstTokenAt : 0;
    const tokens = usage?.completion_tokens > 0 ? usage.completion_tokens : estimateTokens();
    let liveTps = null;
    if (stage.kind === 'write') {
      if (Number.isFinite(timings?.predicted_per_second) && timings.predicted_per_second > 0) {
        liveTps = round1(timings.predicted_per_second);
      } else if (tokens > 0 && decodeMs >= 150) {
        liveTps = round1(tokens / (decodeMs / 1000));
      }
    } else if (Number.isFinite(timings?.prompt_per_second) && timings.prompt_per_second > 0) {
      liveTps = Math.round(timings.prompt_per_second);
    }
    const pct = stage.kind === 'write'
      ? Math.min(99, Math.max(
        firstTokenAt !== null && stageBudgetMs > 0 ? Math.round((decodeMs / stageBudgetMs) * 100) : 0,
        stage.maxTokens > 0 ? Math.round((tokens / stage.maxTokens) * 100) : 0,
      ))
      : firstTokenAt !== null ? 90 : Math.min(85, Math.round((elapsedMs / Math.max(2000, Math.min(20_000, prefillTimeoutMs))) * 85));
    let remainingMs = null;
    if (stage.kind === 'write' && firstTokenAt !== null) {
      if (stageBudgetMs > 0) {
        remainingMs = Math.max(0, stageBudgetMs - decodeMs);
      } else if (liveTps && liveTps > 0 && tokens >= 16 && stage.maxTokens > tokens) {
        remainingMs = Math.round(((stage.maxTokens - tokens) / liveTps) * 1000);
      }
    }
    onTick?.({ tps: liveTps, tokens, elapsedMs, remainingMs, pct });
  };

  try {
    const response = await fetcher(`http://127.0.0.1:${instance.port}/v1/chat/completions`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        ...(instance.key ? { authorization: `Bearer ${instance.key}` } : {}),
      },
      signal: stageController.signal,
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let msg = `Engine returned HTTP ${response.status}.`;
      try {
        const errBody = await response.json();
        if (errBody?.error?.message) msg = String(errBody.error.message);
      } catch { /* ignore */ }
      throw new Error(msg);
    }

    const contentType = String(response.headers?.get?.('content-type') ?? '').toLowerCase();
    // Support non-streaming JSON fallback if a test or engine ignores stream:true.
    if (!response.body || contentType.includes('application/json')) {
      const body = await response.json();
      if (body?.timings) timings = body.timings;
      if (body?.usage) usage = body.usage;
      const content = body?.choices?.[0]?.message?.content ?? '';
      if (typeof content === 'string' && content.length > 0) {
        firstTokenAt = startedAt;
        lastTokenAt = now();
        chars = content.length;
        chunks = Math.max(1, Math.ceil(content.length / 4));
      }
    } else {
      const reader = response.body.getReader();
      const offAbort = cancelOnAbort(reader, stageController.signal);
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let eventData = '';
      const processEvent = raw => {
        const trimmed = raw.trim();
        if (!trimmed || trimmed === '[DONE]') return trimmed === '[DONE]';
        let parsed;
        try { parsed = JSON.parse(trimmed); } catch { return false; }
        if (parsed?.error) throw new Error(parsed.error.message ?? 'Benchmark stage failed.');
        if (parsed?.timings) timings = parsed.timings;
        if (parsed?.usage) usage = parsed.usage;
        const choice = parsed?.choices?.[0];
        const delta = choice?.delta;
        const piece = (typeof delta?.content === 'string' ? delta.content : '')
          + (typeof delta?.reasoning_content === 'string' ? delta.reasoning_content : '')
          + (typeof delta?.reasoning === 'string' ? delta.reasoning : '');
        if (piece.length > 0) {
          const t = now();
          if (firstTokenAt === null) {
            firstTokenAt = t;
            armWriteCap();
          }
          lastTokenAt = t;
          chunks += 1;
          chars += piece.length;
          emitLive();
        }
        return false;
      };
      try {
        let doneStream = false;
        while (!doneStream && !stageController.signal.aborted) {
          const { done, value } = await reader.read();
          if (stageController.signal.aborted) break;
          if (done) {
            buffer += decoder.decode() + '\n\n';
          } else {
            buffer += decoder.decode(value, { stream: true });
          }
          let nl;
          while ((nl = buffer.indexOf('\n')) >= 0) {
            const line = buffer.slice(0, nl).trimEnd();
            buffer = buffer.slice(nl + 1);
            if (!line) {
              if (eventData) {
                const isEnd = processEvent(eventData);
                eventData = '';
                if (isEnd) { doneStream = true; break; }
              }
            } else if (line.startsWith('data:')) {
              const data = line.slice(5).trimStart();
              if (eventData.endsWith('}') && (data.startsWith('{') || data === '[DONE]')) {
                const isEnd = processEvent(eventData);
                eventData = '';
                if (isEnd) { doneStream = true; break; }
              }
              eventData += (eventData ? '\n' : '') + data;
              if (eventData === '[DONE]') { eventData = ''; doneStream = true; break; }
            }
          }
          if (done) break;
        }
        if (eventData && !stageController.signal.aborted) processEvent(eventData);
      } catch (err) {
        if (userSignal?.aborted) throw Object.assign(new Error('Benchmark stopped.'), { name: 'AbortError', cancelled: true });
        if (!capped) throw err;
      } finally {
        offAbort();
        try { await reader.cancel(); } catch { /* ignore */ }
        try { reader.releaseLock(); } catch { /* ignore */ }
      }
    }
  } catch (err) {
    if (userSignal?.aborted) throw Object.assign(new Error('Benchmark stopped.'), { name: 'AbortError', cancelled: true });
    if (!capped) throw err;
  } finally {
    clearTimeout(capTimer);
    clearTimeout(guardTimer);
    userSignal?.removeEventListener('abort', onUserAbort);
  }

  if (userSignal?.aborted) throw Object.assign(new Error('Benchmark stopped.'), { name: 'AbortError', cancelled: true });

  const endedAt = now();
  const predictedN = Number(timings?.predicted_n) > 0
    ? Number(timings.predicted_n)
    : Number(usage?.completion_tokens) > 0
      ? Number(usage.completion_tokens)
      : estimateTokens();
  const promptN = Number(timings?.prompt_n) > 0
    ? Number(timings.prompt_n)
    : Number(usage?.prompt_tokens) > 0
      ? Number(usage.prompt_tokens)
      : estimatedPromptTokens;

  if (stage.kind === 'read') {
    const enginePromptTps = Number(timings?.prompt_per_second);
    const n = Number.isFinite(promptN) && promptN > 0 ? Math.round(promptN) : null;
    if (Number.isFinite(enginePromptTps) && enginePromptTps > 0) {
      return {
        tps: Math.round(enginePromptTps),
        ...(n ? { n } : {}),
        ...(shortened ? { shortened: true } : {}),
      };
    }
    if (n && n > 0) {
      const readMs = Math.max(10, (firstTokenAt ?? endedAt) - startedAt);
      const tps = Math.round(n / (readMs / 1000));
      if (tps > 0) return { tps, n, est: true, ...(shortened ? { shortened: true } : {}) };
    }
    return null;
  }

  // Writing stage (conv / struct / prose)
  const engineDecodeTps = Number(timings?.predicted_per_second);
  if (Number.isFinite(engineDecodeTps) && engineDecodeTps > 0) {
    const row = { tps: round1(engineDecodeTps) };
    if (predictedN > 0) row.n = Math.round(predictedN);
    const draftN = Number(timings?.draft_n);
    const draftAccepted = Number(timings?.draft_n_accepted);
    if (Number.isFinite(draftN) && draftN > 0) {
      row.draftN = Math.round(draftN);
      if (Number.isFinite(draftAccepted) && draftAccepted >= 0) row.draftAccepted = Math.round(draftAccepted);
    }
    return row;
  }
  if (predictedN > 0) {
    const decodeEnd = lastTokenAt && lastTokenAt > (firstTokenAt ?? startedAt) ? lastTokenAt : endedAt;
    const decodeMs = Math.max(50, decodeEnd - (firstTokenAt ?? startedAt));
    const tps = round1(predictedN / (decodeMs / 1000));
    if (tps > 0) return { tps, n: Math.round(predictedN), est: true };
  }
  return null;
}

/**
 * Execute all 4 benchmark stages sequentially on one ready, idle model instance.
 * Emits rich live progress snapshots and returns a sanitized, card-ready result.
 */
export async function runFourStageBenchmark({
  instance,
  fetcher,
  signal,
  nativeHardware = null,
  hostHardware = null,
  backend = null,
  catalog = null,
  buildVersion = '',
  stageBudgetMs = DEFAULT_WRITE_BUDGET_MS,
  prefillTimeoutMs = DEFAULT_PREFILL_TIMEOUT_MS,
  onProgress = () => {},
  now = Date.now,
}) {
  const startedAt = now();
  const maxContext = Number(instance?.metrics?.engine?.max_context ?? instance?.context ?? 0) || 0;
  const stageStates = BENCHMARK_STAGES.map(s => ({
    id: s.id,
    label: s.label,
    kind: s.kind,
    state: 'pending',
    tps: null,
    est: false,
    n: null,
    pct: 0,
    elapsedMs: 0,
    remainingMs: null,
  }));

  const publish = (activeIndex, summary) => {
    const totalPct = Math.round(
      stageStates.reduce((acc, st) => acc + (st.state === 'done' || st.state === 'skipped' ? 100 : st.pct), 0) / stageStates.length,
    );
    const active = stageStates[activeIndex];
    const remainingWriteStages = BENCHMARK_STAGES.slice(activeIndex + 1).filter(s => s.kind === 'write');
    let etaMs = null;
    if (stageBudgetMs > 0) {
      const activeRemaining = active?.remainingMs ?? (active?.kind === 'write' ? stageBudgetMs : 5000);
      etaMs = Math.max(0, activeRemaining + remainingWriteStages.length * stageBudgetMs);
    } else {
      const observedWriteTps = active?.kind === 'write' && active.tps > 0
        ? active.tps
        : [...stageStates].reverse().find(s => s.kind === 'write' && s.tps > 0)?.tps ?? null;
      if (observedWriteTps && observedWriteTps > 0) {
        const activeRem = active?.remainingMs ?? (active?.kind === 'read' ? 4000 : 0);
        const futureWriteMs = remainingWriteStages.reduce((acc, s) => acc + Math.round((s.maxTokens / observedWriteTps) * 1000), 0);
        const hasPrefillAhead = BENCHMARK_STAGES.slice(activeIndex + 1).some(s => s.kind === 'read');
        etaMs = Math.max(0, activeRem + futureWriteMs + (hasPrefillAhead ? 5000 : 0));
      }
    }
    onProgress({
      stageIndex: activeIndex,
      stageId: active?.id ?? null,
      stageLabel: active?.label ?? '',
      stages: stageStates.map(s => ({ ...s })),
      percent: Math.min(100, totalPct),
      elapsedMs: now() - startedAt,
      etaMs,
      summary,
    });
  };

  const rows = {};
  for (let i = 0; i < BENCHMARK_STAGES.length; i++) {
    if (signal?.aborted) throw Object.assign(new Error('Benchmark stopped.'), { name: 'AbortError', cancelled: true });
    const stage = BENCHMARK_STAGES[i];
    stageStates[i].state = 'running';
    publish(i, `Benchmarking ${stage.label}…`);

    try {
      const row = await runSingleStage({
        stage,
        instance,
        fetcher,
        userSignal: signal,
        maxContext,
        stageBudgetMs,
        prefillTimeoutMs,
        now,
        onTick: tick => {
          stageStates[i].tps = tick.tps;
          stageStates[i].pct = tick.pct;
          stageStates[i].elapsedMs = tick.elapsedMs;
          stageStates[i].remainingMs = tick.remainingMs;
          publish(i, tick.tps ? `${stage.label}: ${tick.tps} tok/s` : `Benchmarking ${stage.label}…`);
        },
      });
      if (row && row.tps > 0) {
        rows[stage.id] = row;
        stageStates[i].state = 'done';
        stageStates[i].tps = row.tps;
        stageStates[i].est = row.est === true;
        stageStates[i].n = row.n ?? null;
        stageStates[i].pct = 100;
        stageStates[i].remainingMs = 0;
      } else {
        stageStates[i].state = 'skipped';
        stageStates[i].pct = 100;
        stageStates[i].remainingMs = 0;
      }
    } catch (err) {
      if (signal?.aborted || err?.cancelled || err?.name === 'AbortError') {
        throw Object.assign(new Error('Benchmark stopped.'), { name: 'AbortError', cancelled: true });
      }
      // A single stage failing leaves that row omitted (shown as a dash) unless every writing stage fails.
      stageStates[i].state = 'skipped';
      stageStates[i].pct = 100;
      stageStates[i].remainingMs = 0;
    }
    publish(i, `Finished ${stage.label}`);
  }

  const writingSpeeds = ['conv', 'struct', 'prose']
    .map(k => rows[k]?.tps)
    .filter(v => typeof v === 'number' && Number.isFinite(v) && v > 0);
  if (!writingSpeeds.length) {
    throw new Error('The benchmark did not record a writing speed. Make sure the model is responding and try again.');
  }

  const topTps = Math.max(...writingSpeeds);
  const hw = resolveActiveHardware({ instance, nativeHardware, hostHardware, backend });
  const installedRow = catalog?.families
    ?.flatMap(f => (f.sizes ?? []).map(s => ({ family: f, size: s })))
    .find(x => x.size.id === instance?.model);
  const quant = sanitizeLabel(
    installedRow?.size?.model && !installedRow.size.custom ? installedRow.size.model : '',
    { max: 48 },
  );
  const model = cleanModelName(
    installedRow?.family?.title || instance?.label || instance?.apiModelId || instance?.model || 'Local model',
    { catalog, installedModel: instance?.model },
  );
  const rawBuild = sanitizeLabel(String(instance?.engineVersion || buildVersion || ''), { max: 40 });
  const build = rawBuild ? (rawBuild.startsWith('v') ? rawBuild : `v${rawBuild}`) : '';

  return {
    version: 2,
    seed: randomInt(1, 0x7fffffff),
    at: now(),
    model,
    quant,
    gpu: hw.gpu,
    memory: hw.memory,
    cpu: hw.cpu,
    ram: hw.ram,
    build,
    context: maxContext || null,
    rows,
    // Legacy compatibility fields
    summary: 'Benchmark complete.',
    durationMs: now() - startedAt,
    outputTps: round1(topTps),
    promptTps: rows.prefill?.tps ?? null,
    source: Object.values(rows).some(r => r?.est) ? 'stream' : 'engine',
  };
}
