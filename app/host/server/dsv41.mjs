/**
 * DeepSeek-V4.1-Flash-1214 (`strata-dsv41`, shape `dsv41`, arch `deepseek41`):
 * - 3 ISTA-DASLab GSQ-RCO 5-shard split GGUF builds: GSQ-RCO-IQ1_S (1.50 bpw, 96.71 GiB, default),
 *   GSQ-RCO-IQ1_M (1.75 bpw, 112.73 GiB), GSQ-RCO-IQ2_XXS (2.00 bpw, 129.27 GiB) — zero pack step.
 * - Engram table auto-selection: IQ4_NL GGUF default (103.00 GiB / 110,595,290,720 B), Q8_0 GGUF,
 *   or official 1214 MXFP8 safetensors (model-00047/00048, 189.12 GiB) via `--engram`.
 * - DSpark-3 MoE drafter (`dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`, 7.92 GiB) ON by default with adaptive backoff + zero-VRAM Suffix Lookahead.
 * - Vision (`mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` / `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf`): CPU (0 VRAM) default on < 22 GB discrete cards,
 *   GPU default on >= 24 GB / UMA, explicit `--vision-mode cpu|gpu` override.
 * - Official 1214 sampling: temperature=1.0, top_p=1.0, thinking ON, parallel DSML tool calls, 12 GB+ GPU eligibility.
 */
export const DSV41_ARCH = 'deepseek41';
export const DSV41_FAMILY = 'deepseek41';
export const DSV41_COMPONENT = 'strata-dsv41';
export const DSV41_TITLE = 'DeepSeek-V4.1-Flash-1214';

// Single-constant HF repo ID (1-line flip when public launch URL is confirmed; never store private staging URLs here).
export const DSV41_GSQ_REPO = 'ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF';
export const DSV41_GSQ_REVISION = 'main';
export const DSV41_OFFICIAL_REPO = 'deepseek-ai/DeepSeek-V4.1-Flash-1214';

export const DSV41_GSQ_BUILDS = Object.freeze([
  'GSQ-RCO-IQ1_S',
  'GSQ-RCO-IQ1_M',
  'GSQ-RCO-IQ2_XXS',
]);
export const DSV41_DEFAULT_BUILD = 'GSQ-RCO-IQ1_S';
export const DSV41_MODELS = DSV41_GSQ_BUILDS;

export const DSV41_ENGRAM_KEY = 'dsv41_engram';
export const DSV41_DSPARK_KEY = 'dsv41_dspark';
export const DSV41_VISION_KEY = 'dsv41_mmproj';
export const DSV41_VISION_DEVICE_KEY = 'dsv41_vision_device';

export const DSV41_ENGRAM_IQ4_FILE = 'DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf';
export const DSV41_ENGRAM_IQ4_BYTES = 110_595_290_720;
export const DSV41_ENGRAM_IQ4_GIB = 103.0;
export const DSV41_ENGRAM_MXFP8_GIB = 189.12;
export const DSV41_DSPARK_FILE = 'dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf';
export const DSV41_VISION_FILE = 'mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf';
export const DSV41_VISION_BF16_FILE = 'mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf';

export const DSV41_BUILD_SHARDS = Object.freeze({
  'GSQ-RCO-IQ1_S': Object.freeze([
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf',
  ]),
  'GSQ-RCO-IQ1_M': Object.freeze([
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf',
  ]),
  'GSQ-RCO-IQ2_XXS': Object.freeze([
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00005.gguf',
    'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00005.gguf',
  ]),
});

export const DSV41_BUILD_FILES = Object.freeze({
  'GSQ-RCO-IQ1_S': 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf',
  'GSQ-RCO-IQ1_M': 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf',
  'GSQ-RCO-IQ2_XXS': 'DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf',
});

export const DSV41_BUILD_SIZES_GIB = Object.freeze({
  'GSQ-RCO-IQ1_S': 96.71,
  'GSQ-RCO-IQ1_M': 112.73,
  'GSQ-RCO-IQ2_XXS': 129.27,
});

export const DSV41_VISION_GIB = 0.48;
export const DSV41_DSPARK_GIB = 7.92;
export const DSV41_VISION_GPU_MIN_GB = 23.5;
export const DSV41_MIN_VRAM_GB = 11.5;
export const DSV41_VISION_DEVICES = Object.freeze(['cpu', 'gpu']);

export const DSV41_CONTEXTS = Object.freeze([4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]);
export const DSV41_DEFAULT_CONTEXT = 131072;
export const DSV41_PARALLEL_CHOICES = Object.freeze([1, 2, 4, 8]);
export const DSV41_PARALLEL_MAX = 8;

// 12 GB & 16 GB discrete GPUs (<= 17 GiB, single card) run C1-only focused on 32K/64K/128K/256K context lengths
// so 100% of VRAM serves hot experts and single-stream decode; >= 20-24 GB / multi-GPU / UMA keep full parallel + 1M ctx.
export const DSV41_TIGHT_VRAM_MAX_GB = 17;
export const DSV41_TIGHT_CONTEXTS = Object.freeze([32768, 65536, 131072, 262144]);
export const DSV41_TIGHT_MAX_CONTEXT = 262144;
export const DSV41_TIGHT_PARALLEL_CHOICES = Object.freeze([1]);
export const DSV41_TIGHT_PARALLEL_MAX = 1;

export const DSV41_SAMPLING = Object.freeze({ temperature: 1.0, top_p: 1.0 });
export const DSV41_EFFORTS = Object.freeze(['none', 'low', 'medium', 'high', 'max']);
export const DSV41_DEFAULT_EFFORT = 'high';

export const isDsv41 = config =>
  /^deepseek/i.test(String(config?.arch ?? '')) ||
  /(^|[\\/:])strata-dsv41(\.exe)?$/i.test(String(config?.exe ?? '')) ||
  config?.exe === `component:${DSV41_COMPONENT}`;

export const isDsv41Family = family => family === DSV41_FAMILY;

export const isDsv41Instance = instance =>
  /^deepseek/i.test(String(instance?.arch ?? '')) ||
  /^deepseek(?:-v4\.1-flash|41)/i.test(String(instance?.model ?? instance?.apiModelId ?? instance?.modelId ?? ''));

export const isUnifiedCard = card =>
  !!card && (card.uma === true || Number(card.unified_gb) > 0 || String(card.vendor ?? '').toLowerCase() === 'apple');

/** True on single discrete <= 17 GiB GPUs (12 GB & 16 GB): C1-only (--parallel 1) and 32K/64K/128K/256K contexts. */
export function isTightDsv41Card(card, gpus = 1) {
  if (!card || isUnifiedCard(card) || Number(gpus) > 1) return false;
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram > 0 && vram <= DSV41_TIGHT_VRAM_MAX_GB;
}

export const dsv41Contexts = (card, gpus = 1) =>
  isTightDsv41Card(card, gpus) ? DSV41_TIGHT_CONTEXTS : DSV41_CONTEXTS;

export const dsv41ParallelChoices = (card, gpus = 1) =>
  isTightDsv41Card(card, gpus) ? DSV41_TIGHT_PARALLEL_CHOICES : DSV41_PARALLEL_CHOICES;

export const dsv41ParallelMax = (card, gpus = 1) =>
  isTightDsv41Card(card, gpus) ? DSV41_TIGHT_PARALLEL_MAX : DSV41_PARALLEL_MAX;

export function dsv41ClampParallel(requested, card, gpus = 1) {
  if (isTightDsv41Card(card, gpus)) return 1;
  const n = Math.trunc(Number(requested) || 1);
  return Math.max(1, Math.min(DSV41_PARALLEL_MAX, n));
}

export function dsv41ClampContext(requested, card, gpus = 1) {
  const n = Math.trunc(Number(requested) || DSV41_DEFAULT_CONTEXT);
  if (isTightDsv41Card(card, gpus)) return Math.max(32768, Math.min(DSV41_TIGHT_MAX_CONTEXT, n));
  return Math.max(4096, Math.min(1048576, n));
}

export const dsv41PicturesCard = hardware =>
  [...(hardware?.gpus ?? [])]
    .filter(g => g && g.usable !== false)
    .sort((a, b) => (Number(b.vram_gb) || 0) - (Number(a.vram_gb) || 0))[0] ?? null;

/** Default Vision encoder placement: CPU (0 VRAM) on < 22 GB discrete cards, GPU on >= 24 GB / UMA; explicit cpu|gpu wins. */
export function dsv41VisionDevice(card, choice) {
  if (choice === 'cpu' || choice === 'gpu') return choice;
  if (isUnifiedCard(card)) return 'gpu';
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram >= DSV41_VISION_GPU_MIN_GB ? 'gpu' : 'cpu';
}

export const dsv41SavedVisionDevice = config =>
  DSV41_VISION_DEVICES.includes(config?.[DSV41_VISION_DEVICE_KEY]) ? config[DSV41_VISION_DEVICE_KEY] : null;

export function dsv41VisionShard(config) {
  if (!isDsv41(config)) return null;
  const key = config?.[DSV41_VISION_KEY];
  if (typeof key === 'string' && key.length > 0) return key;
  if (!Array.isArray(config?.args)) return null;
  const at = config.args.indexOf('--mmproj');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}

export function withoutDsv41Vision(args) {
  const list = (Array.isArray(args) ? args : []).map(String);
  const out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--mmproj' || list[i] === '--vision-mode' || list[i] === '--vision') {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    if (list[i] === '--vision-resident' || list[i] === '--vision-lazy') continue;
    out.push(list[i]);
  }
  return out;
}

export const dsv41PictureArgs = (file, device) => [
  '--mmproj',
  String(file),
  '--vision-mode',
  device === 'cpu' || device === 'gpu' ? device : 'cpu',
  ...(device === 'gpu' ? ['--vision-resident'] : []),
];

export function dsv41VisionPatch(word, card) {
  if (word === 'no') return { [DSV41_VISION_KEY]: null, [DSV41_VISION_DEVICE_KEY]: null };
  if (word === 'cpu' || word === 'gpu') return { [DSV41_VISION_DEVICE_KEY]: word };
  if (word === 'yes') return { [DSV41_VISION_DEVICE_KEY]: dsv41VisionDevice(card, null) };
  return {};
}

export const dsv41MtpChoice = config =>
  config?.mtp === false || config?.drafting === 'off' ? 'off' : config?.mtp === true || !!config?.[DSV41_DSPARK_KEY] ? 'on' : 'auto';

export const dsv41MtpPatch = choice =>
  choice === 'off' ? { mtp: false, drafting: 'off', [DSV41_DSPARK_KEY]: null } : choice === 'on' ? { mtp: true, drafting: 'auto' } : { mtp: null, drafting: 'auto' };

export const dsv41EffortChoice = config => {
  const w = String(config?.reasoning_effort ?? '').toLowerCase();
  if (w === 'none' || w === 'off') return 'none';
  if (w === 'low' || w === 'minimal') return 'low';
  if (w === 'medium' || w === 'med') return 'medium';
  if (w === 'max' || w === 'xhigh') return 'max';
  return 'high';
};

export const dsv41EffortPatch = choice => {
  const w = String(choice ?? '').toLowerCase();
  if (w === 'none' || w === 'off') return { reasoning_effort: 'none' };
  if (w === 'low') return { reasoning_effort: 'low' };
  if (w === 'medium') return { reasoning_effort: 'medium' };
  if (w === 'max' || w === 'xhigh') return { reasoning_effort: 'max' };
  return { reasoning_effort: null };
};

/** Map UI / chat reasoning level to DeepSeek-V4.1-Flash-1214 effort word (none | low | medium | high | max; default high). */
export const dsv41EffortWord = level => {
  const key = String(level ?? 'high').toLowerCase();
  if (key === 'off' || key === 'none') return 'none';
  if (key === 'minimal' || key === 'low') return 'low';
  if (key === 'medium' || key === 'med') return 'medium';
  if (key === 'xhigh' || key === 'max' || key === 'maximum') return 'max';
  return 'high';
};
