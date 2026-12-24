/**
 * Optional Hugging Face Hub discovery for the Models screen.
 *
 * It lists GGUF repositories whose declared architecture is one the Strata
 * engine runs, so a person can see what exists on the Hub without leaving the
 * app. Nothing here runs at startup: the cache is read only when the screen (or
 * the CLI) asks for it. Browsing uses metadata only. After an explicit selection
 * Control rechecks the fixed revision and downloads the complete GGUF set.
 *
 * The cache is one JSON file in the host's data folder (STRATA_HOME/data,
 * `hf-discovery.json`). The Terminal's `strata models remote` reads and writes
 * the same file (terminal/strata_control/hf_discovery.py).
 */
import { existsSync, mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';

export const HF_API_BASE = 'https://huggingface.co/api';
export const CACHE_FILE = 'hf-discovery.json';
export const CACHE_SCHEMA = 1;
export const DEFAULT_LIMIT = 20;
export const MAX_LIMIT = 50;
export const MAX_SEARCH = 100;
export const DEFAULT_TIMEOUT_MS = 20_000;

/**
 * GGUF architecture -> the engine family Strata runs it as. The left column is
 * what the model's own metadata says (`general.architecture` in the GGUF, which
 * the Hub copies into `gguf.architecture`). Include the Universal importer
 * families from strata_control/universal_family.py. Keep this table,
 * and the one in hf_discovery.py, in step when an engine family is added.
 */
export const SUPPORTED_ARCHITECTURES = Object.freeze({
  qwen: 'qwen',                 // Qwen3.8-Flash-Next (the qwen/swift/coder/unsloth/gyro packs)
  qwen2: 'qwen',
  qwen35: 'qwen',               // dense Qwen3.8 (the fork's Qwen3.8 program)
  qwen35moe: 'qwen36',
  qwen4exp: 'qwen4-35b-a3b',
  deepseek: 'deepseek-v4.1-flash',
  deepseek2: 'deepseek-v4.1-flash',
  dsv41: 'deepseek-v4.1-flash',
  deepseek41: 'deepseek-v4.1-flash',
  inkling2: 'inkling-2-mini',
  inkling2_loop: 'inkling-2-mini',
  hy_v4_flash: 'hy4-flash',
  ling32: 'ling-3.2-air',
  nemochonk: 'nemochonk',
  'glm-loop': 'glm54',
  ...Object.fromEntries([
    'llama', 'qwen3', 'qwen2moe', 'qwen3moe', 'qwen3next', 'gemma', 'gemma2', 'gemma3',
    'phi2', 'phi3', 'phimoe', 'mistral', 'mistral3', 'mixtral', 'internlm2', 'starcoder2',
    'command-r', 'cohere2', 'granite', 'granitehybrid', 'olmo2', 'olmoe', 'smollm3', 'stablelm',
    'nemotron', 'nemotron_h', 'mamba2', 'jamba', 'bamba', 'plamo2', 'gptneox', 'falcon_h1',
  ].map(arch => [arch, 'universal'])),
  'muse-glimmer': 'glimmer',
});

const compact = value => String(value ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');
// The engine's architecture names, matched without case or separators (Hy4-Flash = hy_v4_flash = hyv4flash).
const ARCHITECTURE_KEYS = Object.freeze(Object.fromEntries(Object.keys(SUPPORTED_ARCHITECTURES).map(name => [compact(name), name])));
// Hugging Face config spellings that differ from the GGUF architecture name:
// a DeepSeek-V2 GGUF says deepseek2, its config.json says deepseek_v2.
const CONFIG_ALIASES = Object.freeze({ deepseekv2: 'deepseek2' });

/** The engine architecture a Hub model info answer names, or null. `gguf.architecture` is the model's own metadata. */
export function hfArchitecture(info) {
  const config = info?.config && typeof info.config === 'object' ? info.config : {};
  const candidates = [info?.gguf?.architecture, config.model_type, ...(Array.isArray(config.architectures) ? config.architectures : [])];
  for (const raw of candidates) {
    if (typeof raw !== 'string' || !raw.trim()) continue;
    const key = compact(raw.trim().replace(/^architecture:/i, '').replace(/(ForCausalLM|ForConditionalGeneration|ForSeq2SeqLM|ForSequenceClassification|Model)$/i, ''));
    const arch = ARCHITECTURE_KEYS[key] ?? CONFIG_ALIASES[key];
    if (arch && Object.hasOwn(SUPPORTED_ARCHITECTURES, arch)) return arch;
    if (raw === info?.gguf?.architecture) return null;
  }
  return null;
}

const QUANT = /(?:^|[-_.])((?:UD-)?(?:IQ\d[A-Z0-9_]*|Q\d[A-Z0-9_]*|BF16|F16|F32|MXFP4|NVFP4|TQ[12]_0))(?=[-_.]|$)/i;

/** The quantization a GGUF file name carries (Q4_K_M, UD-Q4_K_XL, IQ3_XXS...), upper-cased, or null. */
export function quantFromFile(name) {
  const base = String(name ?? '').split('/').pop().replace(/\.gguf$/i, '').replace(/-\d{5}-of-\d{5}$/i, '');
  return base.match(QUANT)?.[1]?.toUpperCase() ?? null;
}

/** The model's GGUF files in a Hub file list, without picture readers and calibration files. */
export function ggufFiles(siblings) {
  const files = [];
  for (const item of Array.isArray(siblings) ? siblings : []) {
    const name = String(item?.rfilename ?? item?.path ?? '');
    if (!/\.gguf$/i.test(name) || /(^|\/)(mmproj|imatrix)/i.test(name)) continue;
    const size = Number(item?.lfs?.size ?? item?.size);
    files.push({ name, bytes: Number.isSafeInteger(size) && size > 0 ? size : null });
  }
  return files;
}

/** The files grouped by quantization, with the bytes of every shard added up. */
export function quantsOf(files) {
  const rows = new Map();
  for (const file of files) {
    const quant = quantFromFile(file.name);
    if (!quant) continue;
    const row = rows.get(quant) ?? { quant, bytes: 0, sized: true, files: [] };
    row.files.push(file.name);
    if (file.bytes === null) row.sized = false;
    else row.bytes += file.bytes;
    rows.set(quant, row);
  }
  return [...rows.values()].sort((a, b) => a.quant.localeCompare(b.quant));
}

const printable = value => String(value ?? '').replace(/[\x00-\x1f\x7f]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 160);

// Several variants can have the same quant. Offer only whole sets, with a
// separate choice for each base filename and a pin for every part.
function downloadChoices(siblings, files) {
  const pins = new Map(siblings.filter(Boolean).map(item => [item.rfilename, item.lfs]));
  const choices = [];
  for (const { name } of files) {
    const quant = quantFromFile(name);
    if (!quant) continue;
    const shard = name.match(/^(.*)-(\d{5})-of-(\d{5})(\.gguf)$/i);
    if (!shard && /-\d+-of-\d+\.gguf$/i.test(name)) continue;
    if (shard && shard[2] !== '00001') continue;
    const count = shard ? Number(shard[3]) : 1;
    if (!count || count > files.length) continue;
    let bytes = 0;
    for (let i = 1; i <= count; i++) {
      const part = shard ? shard[1] + '-' + String(i).padStart(5, '0') + '-of-' + shard[3] + shard[4] : name;
      const pin = pins.get(part);
      if (!Number.isSafeInteger(pin?.size) || pin.size <= 0 || !/^[a-f0-9]{64}$/.test(pin.sha256)) {
        bytes = 0;
        break;
      }
      bytes += pin.size;
    }
    if (bytes) choices.push({ quant, name, count, bytes });
  }
  return choices.sort((a, b) => a.bytes - b.bytes);
}

/** One catalog entry for a Hub repository, or null when it holds no GGUF file we can name. */
export function catalogEntry(info, arch) {
  const family = SUPPORTED_ARCHITECTURES[arch];
  const repo = printable(info?.id);
  if (!family || !/^[\w.-]+\/[\w.-]+$/.test(repo)) return null;
  const files = ggufFiles(info?.siblings);
  const quants = quantsOf(files);
  if (!quants.length) return null;
  const shortName = repo.split('/').pop().replace(/-GGUF$/i, '');
  const name = printable(info?.cardData?.model_name) || shortName;
  const bytes = quants.reduce((sum, row) => sum + row.bytes, 0);
  return {
    id: `hf-${repo.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 96)}`,
    family,
    architecture: arch,
    name,
    repo,
    revision: info.sha ?? null,
    choices: downloadChoices(info.siblings, files),
    quants,
    bytes,
    downloads: Number.isFinite(Number(info?.downloads)) ? Number(info.downloads) : 0,
    likes: Number.isFinite(Number(info?.likes)) ? Number(info.likes) : 0,
    gated: info?.gated === true || (typeof info?.gated === 'string' && info.gated !== 'false'),
    updatedAt: typeof info?.lastModified === 'string' ? info.lastModified : null,
  };
}

const hubError = (message, name = 'Error') => Object.assign(new Error(message), { name });
class HubHttpError extends Error {
  constructor(status) { super(`The Hugging Face Hub returned HTTP ${status}.`); this.status = status; }
}

async function readJson(fetchImpl, url, signal, page) {
  let res;
  try {
    res = await fetchImpl(url, { headers: { accept: 'application/json' }, redirect: 'error', signal });
  } catch (err) {
    if (signal?.aborted) {
      if (signal.reason?.name === 'TimeoutError') throw hubError('The Hugging Face Hub did not answer in time. Check the connection and try again.', 'TimeoutError');
      throw signal.reason ?? err;
    }
    throw hubError('Could not reach the Hugging Face Hub. Check the connection and try again.');
  }
  if (!res.ok) {
    try { await res.body?.cancel(); } catch { /* the status is the whole answer */ }
    throw new HubHttpError(res.status);
  }
  if (page) {
    const next = res.headers?.get('link')?.match(/<([^>]+)>;\s*rel="next"/i);
    // Rebuild every URL on the fixed API origin. Only the cursor is opaque.
    page.cursor = next ? new URL(next[1], url).searchParams.get('cursor') : null;
  }
  try { return await res.json(); } catch { throw hubError('The Hugging Face Hub sent an answer that is not JSON.'); }
}

function query(search, limit) {
  if (typeof search !== 'string' || search.length > MAX_SEARCH || /[\x00-\x1f\x7f]/.test(search)) throw new Error(`Search for at most ${MAX_SEARCH} printable characters.`);
  const count = limit === undefined ? DEFAULT_LIMIT : Number(limit);
  if (!Number.isInteger(count) || count < 1 || count > MAX_LIMIT) throw new Error(`Look at 1 to ${MAX_LIMIT} repositories at a time.`);
  return { search: search.trim(), limit: count };
}

async function pool(items, width, worker) {
  const queue = [...items];
  await Promise.all(Array.from({ length: Math.min(width, queue.length) }, async () => {
    while (queue.length) await worker(queue.shift());
  }));
}

/**
 * The discovery service. `directory` is the data folder the cache lives in;
 * `fetchImpl` is injectable for tests. Construction touches no network.
 */
export function createHfDiscovery({ directory, fetchImpl = fetch, timeoutMs = DEFAULT_TIMEOUT_MS, now = () => new Date() }) {
  if (typeof directory !== 'string' || !directory) throw new Error('A data folder is needed for the Hub discovery cache.');
  const file = join(directory, CACHE_FILE);

  function cached() {
    try {
      if (!existsSync(file)) return null;
      const value = JSON.parse(readFileSync(file, 'utf8'));
      if (!value || value.schema !== CACHE_SCHEMA || typeof value.fetchedAt !== 'string' || !Array.isArray(value.models)) return null;
      return value;
    } catch { return null; }
  }

  function save(payload) {
    mkdirSync(directory, { recursive: true });
    const temp = `${file}.${randomUUID()}.tmp`;
    try {
      writeFileSync(temp, JSON.stringify(payload, null, 2), { mode: 0o600 });
      renameSync(temp, file);
    } catch (err) {
      try { unlinkSync(temp); } catch { /* it was never written */ }
      throw err;
    }
  }

  /** Ask the Hub now and replace the cache only with a complete answer. */
  async function refresh({ search = '', limit, cursor, signal } = {}) {
    const asked = query(search, limit);
    const previous = cursor ? cached() : null;
    if (cursor && (previous?.nextCursor !== cursor || previous.query.search !== asked.search)) {
      throw new Error('The search has changed. Refresh the list.');
    }
    const timeout = AbortSignal.timeout(timeoutMs);
    const requestSignal = signal ? AbortSignal.any([signal, timeout]) : timeout;
    // The Hub's text search misses models tagged uncensored under another name.
    // Each search has its own continuation. Never restart an exhausted one.
    const uncensored = asked.search.toLowerCase() === 'uncensored';
    const sources = uncensored ? ['name', 'tag'] : ['name'];
    const continuations = {};
    const pages = await Promise.all(sources.map(async source => {
      const current = previous?.continuations?.[source] ?? (source === 'name' ? cursor : null);
      if (previous?.continuations && !previous.continuations[source]) return [];
      const url = new URL(HF_API_BASE + '/models');
      url.search = new URLSearchParams({ filter: 'gguf', sort: 'downloads', direction: '-1',
        limit: String(uncensored ? Math.ceil(asked.limit / 2) : asked.limit) }).toString();
      if (source === 'tag') url.searchParams.append('filter', 'uncensored');
      else if (asked.search) url.searchParams.set('search', asked.search);
      if (current) url.searchParams.set('cursor', current);
      for (const key of ['gguf', 'config', 'downloads', 'likes', 'private', 'disabled']) url.searchParams.append('expand', key);
      const page = {};
      const rows = await readJson(fetchImpl, url.href, requestSignal, page);
      if (!Array.isArray(rows)) throw hubError('The Hugging Face Hub sent an unexpected model list.');
      if (page.cursor && page.cursor !== current) continuations[source] = page.cursor;
      return rows;
    }));
    const unique = new Map((previous?.models ?? []).map(entry => [entry.repo, entry]));
    const repos = new Map();
    for (const row of pages.flat()) {
      if (!row || typeof row.id !== 'string' || row.private || row.disabled || unique.has(row.id)) continue;
      if (!row.gguf?.architecture || hfArchitecture(row)) repos.set(row.id, row);
    }
    const entries = [];
    let unreadable = 0;
    await pool([...repos.values()], 4, async row => {
      const repo = row.id.split('/').map(encodeURIComponent).join('/');
      let info;
      try {
        info = await readJson(fetchImpl, `${HF_API_BASE}/models/${repo}?blobs=true`, requestSignal);
      } catch (err) {
        if (requestSignal.aborted) throw err;
        if (err instanceof HubHttpError && [401, 403, 404, 410].includes(err.status)) return;   // private, gated away or gone
        unreadable += 1;
        return;
      }
      if (!info || info.private === true || info.disabled === true) return;
      const arch = hfArchitecture(info);
      if (!arch) return;
      const entry = catalogEntry({ ...row, ...info }, arch);
      if (entry) entries.push(entry);
    });
    requestSignal.throwIfAborted();
    if (repos.size && unreadable === repos.size) throw hubError('The Hugging Face Hub answered, but none of the repositories could be read. Try again later.');
    for (const entry of entries) unique.set(entry.repo, entry);
    const models = [...unique.values()].sort((a, b) => b.downloads - a.downloads || b.likes - a.likes || a.repo.localeCompare(b.repo));
    const payload = { schema: CACHE_SCHEMA, fetchedAt: now().toISOString(), query: asked, models,
      continuations, nextCursor: continuations.name || continuations.tag || null, unreadable: (previous?.unreadable ?? 0) + unreadable };
    save(payload);
    return payload;
  }

  function selection({ repo, revision, file: name } = {}) {
    const entry = cached()?.models.find(model => model.repo === repo && model.revision === revision);
    if (!entry || entry.gated || !/^[a-f0-9]{40}$/.test(revision) || !entry.choices?.some(row => row.name === name)) {
      throw new Error('Refresh the Hub list and select a public GGUF.');
    }
    return { repo, revision, name };
  }

  return { cached, refresh, selection, file };
}

/**
 * The HTTP side the Models screen calls. Returns null for any other route, so
 * the caller keeps its own routing. `signal` aborts the Hub request when the
 * screen closes.
 */
export function createHfDiscoveryApi(discovery) {
  return {
    async handle({ method, path, body, signal }) {
      if (path === '/api/hf-discovery' && method === 'GET') return { status: 200, body: { cached: discovery.cached() } };
      if (path === '/api/hf-discovery/refresh' && method === 'POST') {
        try {
          return { status: 200, body: await discovery.refresh({ search: body?.search, limit: body?.limit, cursor: body?.cursor, signal }) };
        } catch (err) {
          const status = err?.name === 'TimeoutError' || err?.name === 'AbortError' ? 504 : 400;
          return { status, body: { error: err?.message ?? 'Hugging Face Hub discovery failed.' } };
        }
      }
      return null;
    },
  };
}
