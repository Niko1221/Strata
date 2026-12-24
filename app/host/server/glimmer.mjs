/**
 * Meta Muse-Glimmer 1.5 30B (`strata-glimmer`, shape `glimmer`, arch `muse-glimmer`):
 * - All 4 ISTA-DASLab GSQ-RCO builds (GSQ-RCO-IQ2_XS, GSQ-RCO-IQ2_S, GSQ-RCO-IQ3_XXS, GSQ-RCO-IQ3_S)
 *   plus Unsloth base quants (NVFP4, UD-Q4_K_XL, UD-IQ4_XS, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, BF16)
 *   and Meta official INT4-Q4_K.
 * - 4 reasoning effort levels: low / medium / high / xhigh (default xhigh -> Reasoning strength 512).
 * - Vision encoder (`--mmproj` + `--vision-mode cpu|gpu`): CPU (0 VRAM) default on discrete GPUs < 23.5 GiB
 *   (< 22 GB discrete cards) and GPU on >= 23.5 GiB (24 GB+) or unified memory (UMA), with explicit override.
 * - DFlash-2 speculative drafter (`--draft`): auto-enabled when total usable VRAM >= 12 GiB (gated to GSQ-RCO-IQ2_XS on 12 GB).
 * - Native C1-C64 continuous batching (`--parallel 1..64`) and selectable KV format (`--kv auto|fp16|q8_0|q5_0|q4_1|nvfp4|q4_0`).
 */
export const GLIMMER_ARCH = 'muse-glimmer';
export const GLIMMER_FAMILY = 'glimmer';
export const GLIMMER_COMPONENT = 'strata-glimmer';
export const GLIMMER_TITLE = 'Meta Muse-Glimmer 1.5 30B';

export const GLIMMER_GSQ_REPO = 'ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF';
export const GLIMMER_GSQ_REVISION = '50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1';
export const GLIMMER_UNSLOTH_REPO = 'unsloth/Muse-Glimmer-1.5-30B-GGUF';
export const GLIMMER_UNSLOTH_REVISION = '3fd47b689ebdc2e160b537717cae869a85e1811a';
export const GLIMMER_META_REPO = 'meta-models/Muse-Glimmer-1.5-30B-GGUF';
export const GLIMMER_META_REVISION = '916bf4e6737f6e99751310a7d4c569f21da516aa';
export const GLIMMER_KUJIRACHAN_GSQ_REPO = 'Kujirachan/Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-GGUF';
export const GLIMMER_KUJIRACHAN_GSQ_REVISION = '9e3e604a7b647394e010210f46a21a3c8cc1be33';
export const GLIMMER_KUJIRACHAN_UNSLOTH_REPO = 'Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF';
export const GLIMMER_KUJIRACHAN_UNSLOTH_REVISION = 'aabba3b4719fd57174013a62edaf77c0accb6708';
export const GLIMMER_UEP1UP_REPO = 'uep1up/Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GGUF';
export const GLIMMER_UEP1UP_REVISION = '81434ffb92297021d3b6d1d8d14852784df36d0d';

export const GLIMMER_GSQ_BUILDS = Object.freeze(['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']);
export const GLIMMER_UNSLOTH_BUILDS = Object.freeze(['NVFP4', 'UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16']);
export const GLIMMER_META_BUILDS = Object.freeze(['INT4-Q4_K']);
export const GLIMMER_KUJIRACHAN_GSQ_BUILDS = Object.freeze(['GSQ-RCO-CHiPS-IQ2_XS', 'GSQ-RCO-CHiPS-IQ2_S', 'GSQ-RCO-CHiPS-IQ3_XXS', 'GSQ-RCO-CHiPS-IQ3_S']);
export const GLIMMER_KUJIRACHAN_UNSLOTH_BUILDS = Object.freeze(['CHiPS-NVFP4', 'CHiPS-UD-Q4_K_XL', 'CHiPS-UD-IQ4_XS', 'CHiPS-UD-Q5_K_XL', 'CHiPS-UD-Q6_K_XL', 'CHiPS-Q8_0', 'CHiPS-BF16']);
export const GLIMMER_UEP1UP_BUILDS = Object.freeze([
  'GSQ-RCO-JA-EN-IQ2_XS',
  'GSQ-RCO-JA-EN-IQ2_S',
  'GSQ-RCO-JA-EN-IQ3_XXS',
  'GSQ-RCO-JA-EN-IQ3_S',
  'JA-EN-IQ2_M',
  'JA-EN-Dyn-Q3_K_XL',
  'JA-EN-QAT-Q4_K',
  'JA-EN-Dyn-Q5_K_XL',
  'JA-EN-Q8_0',
]);
export const GLIMMER_MODELS = Object.freeze([
  ...GLIMMER_GSQ_BUILDS,
  ...GLIMMER_UNSLOTH_BUILDS,
  ...GLIMMER_META_BUILDS,
  ...GLIMMER_KUJIRACHAN_GSQ_BUILDS,
  ...GLIMMER_KUJIRACHAN_UNSLOTH_BUILDS,
  ...GLIMMER_UEP1UP_BUILDS,
]);

export const GLIMMER_DRAFT_KEY = 'glimmer_draft';
export const GLIMMER_VISION_KEY = 'glimmer_mmproj';
export const GLIMMER_VISION_DEVICE_KEY = 'glimmer_vision_device';
export const GLIMMER_DFLASH_FILE = 'dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf';
export const GLIMMER_VISION_FILE = 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf';
export const GLIMMER_VISION_BF16_FILE = 'mmproj-Muse-Glimmer-1.5-30B-BF16.gguf';

export const GLIMMER_GSQ_FILES = Object.freeze({
  'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf': Object.freeze({ bytes: 10_989_277_440, sha256: '06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484' }),
  'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf': Object.freeze({ bytes: 11_805_729_024, sha256: 'fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0' }),
  'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf': Object.freeze({ bytes: 12_627_774_976, sha256: '744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762' }),
  'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf': Object.freeze({ bytes: 13_442_362_880, sha256: '646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5' }),
  [GLIMMER_DFLASH_FILE]: Object.freeze({ bytes: 1_645_665_280, sha256: 'c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076' }),
  [GLIMMER_VISION_FILE]: Object.freeze({ bytes: 2_055_298_080, sha256: '8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107' }),
  [GLIMMER_VISION_BF16_FILE]: Object.freeze({ bytes: 3_852_786_720, sha256: 'e2d4f01783e217eae84af452d05ffbaf069dedd753752cdf75d47b3f607867a1' }),
});

export const GLIMMER_KUJIRACHAN_GSQ_FILES = Object.freeze({
  'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ2_XS.gguf': Object.freeze({ bytes: 10_989_277_440, sha256: '29dba02eb0254d6f3f31203004c1961c40b8b3cd32860460a404305ca7ca8d49' }),
  'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ2_S.gguf': Object.freeze({ bytes: 11_805_729_024, sha256: 'e416e2ecbc76f4e75605a26f7d73161e03eee2a91f6fa8a9fa88b0d9d1a3ab27' }),
  'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf': Object.freeze({ bytes: 12_627_774_976, sha256: '961ce9e42b80121d9f0889cfbec3fb326eeb12f9aedbcbc0e4e938cad37d6738' }),
  'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_S.gguf': Object.freeze({ bytes: 13_442_362_880, sha256: '3341dc172c6dd1cd41af4047879c8f92b1776d9c2665db05e97b04480f229316' }),
});

export const GLIMMER_KUJIRACHAN_UNSLOTH_FILES = Object.freeze({
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-NVFP4.gguf': Object.freeze({ bytes: 16_358_746_144, sha256: 'afdee0d7edcb1ed55942655ca9cbf9b0ad0456f0c4b507648c2736ba41d5e3ad' }),
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf': Object.freeze({ bytes: 15_686_273_120, sha256: 'a88ad0ccadd5717d4ae8f3fb6bfa00ab637ff9685d4470f2c94cead00754d08c' }),
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ4_XS.gguf': Object.freeze({ bytes: 15_678_766_368, sha256: 'fba4cde418354a15f7262489bec85e0cd5adc3b24093dc21a55031f3f5d910da' }),
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q5_K_XL.gguf': Object.freeze({ bytes: 21_777_060_128, sha256: '84d6f64385cf0d84ec3cd6f59af23678052dad8661a6ca276b2bcc968892897a' }),
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q6_K_XL.gguf': Object.freeze({ bytes: 26_245_435_936, sha256: '03637ad64d22ff7ca43658406ca9d4624d616faf1f23ce42c669898b27f7ec41' }),
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-Q8_0.gguf': Object.freeze({ bytes: 29_612_982_336, sha256: '2d34cdc58f9b7f3e890c85e1bbad0bc34fe0a77f764aeee965fb7389b89b550a' }),
  'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-BF16.gguf': Object.freeze({ bytes: 55_725_521_120, sha256: '8a352f151aae1acd5d1374f2dc4638635e9320432bc53083449d252f69f00124' }),
});

export const GLIMMER_UEP1UP_FILES = Object.freeze({
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ2_XS.gguf': Object.freeze({ bytes: 10_989_277_440, sha256: 'c21a1444a10fac25c0276890911037d27fede7dda5266285946a33a99e7e1983' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ2_S.gguf': Object.freeze({ bytes: 11_805_729_024, sha256: 'c312e0b958cdce894abad1a6cfe98d57cfad1fe8ed5152c9ade172180f868b76' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ3_XXS.gguf': Object.freeze({ bytes: 12_627_774_976, sha256: '4c3ba90bdb52161c325b2cf204aa009e43a5038f5b08d8c8bde09ba33be88661' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ3_S.gguf': Object.freeze({ bytes: 13_442_362_880, sha256: 'c1da6bd98905587ce47af227eed620987ab916b711ed73b6662eac7193a3957d' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-IQ2_M.gguf': Object.freeze({ bytes: 10_202_399_712, sha256: '05b6f457e0c25847f36dae2ac4f972f86914fe421a95fb229f4b053aae135473' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-Dyn-Q3_K_XL.gguf': Object.freeze({ bytes: 14_115_152_608, sha256: '607a9c94f5aa02fa7e5433af09d79833a0b83a3b1d0509321a18dbec9d9be71a' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-QAT-Q4_K.gguf': Object.freeze({ bytes: 15_686_273_440, sha256: '5341f49eb4c5988bb51ef06f052313a2b13e235976cebe159828a9abce381772' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-Dyn-Q5_K_XL.gguf': Object.freeze({ bytes: 21_777_060_576, sha256: 'a6a9ba2050d8adf0f8092ce79bf06deb22cec0064a6d85954f808904640c3fbb' }),
  'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-Q8_0.gguf': Object.freeze({ bytes: 29_612_982_752, sha256: '63d9cf41692ffb80a172f866e4294deffcce2a3776c43d7c41bb9c286d849ead' }),
});

export const GLIMMER_BUILD_FILES = Object.freeze({
  'GSQ-RCO-IQ2_XS': 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf',
  'GSQ-RCO-IQ2_S': 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf',
  'GSQ-RCO-IQ3_XXS': 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf',
  'GSQ-RCO-IQ3_S': 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf',
  'NVFP4': 'Muse-Glimmer-1.5-30B-NVFP4.gguf',
  'UD-Q4_K_XL': 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
  'UD-IQ4_XS': 'Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf',
  'UD-Q5_K_XL': 'Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf',
  'UD-Q6_K_XL': 'Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf',
  'Q8_0': 'Muse-Glimmer-1.5-30B-Q8_0.gguf',
  'BF16': 'Muse-Glimmer-1.5-30B-BF16.gguf',
  'INT4-Q4_K': 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
  'GSQ-RCO-CHiPS-IQ2_XS': 'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ2_XS.gguf',
  'GSQ-RCO-CHiPS-IQ2_S': 'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ2_S.gguf',
  'GSQ-RCO-CHiPS-IQ3_XXS': 'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf',
  'GSQ-RCO-CHiPS-IQ3_S': 'Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_S.gguf',
  'CHiPS-NVFP4': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-NVFP4.gguf',
  'CHiPS-UD-Q4_K_XL': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf',
  'CHiPS-UD-IQ4_XS': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-IQ4_XS.gguf',
  'CHiPS-UD-Q5_K_XL': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q5_K_XL.gguf',
  'CHiPS-UD-Q6_K_XL': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q6_K_XL.gguf',
  'CHiPS-Q8_0': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-Q8_0.gguf',
  'CHiPS-BF16': 'Muse-Glimmer-1.5-30B-CHiPS-Abliterated-BF16.gguf',
  'GSQ-RCO-JA-EN-IQ2_XS': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ2_XS.gguf',
  'GSQ-RCO-JA-EN-IQ2_S': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ2_S.gguf',
  'GSQ-RCO-JA-EN-IQ3_XXS': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ3_XXS.gguf',
  'GSQ-RCO-JA-EN-IQ3_S': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-GSQ-RCO-IQ3_S.gguf',
  'JA-EN-IQ2_M': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-IQ2_M.gguf',
  'JA-EN-Dyn-Q3_K_XL': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-Dyn-Q3_K_XL.gguf',
  'JA-EN-QAT-Q4_K': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-QAT-Q4_K.gguf',
  'JA-EN-Dyn-Q5_K_XL': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-Dyn-Q5_K_XL.gguf',
  'JA-EN-Q8_0': 'Muse-Glimmer-1.5-30B-JA-EN-Abliterated-Q8_0.gguf',
});

export function glimmerDownloadUrl(buildOrFile) {
  const filename = GLIMMER_BUILD_FILES[buildOrFile] ?? String(buildOrFile ?? '');
  if (filename in GLIMMER_GSQ_FILES) {
    return `https://huggingface.co/${GLIMMER_GSQ_REPO}/resolve/${GLIMMER_GSQ_REVISION}/${filename}`;
  }
  if (filename in GLIMMER_KUJIRACHAN_GSQ_FILES) {
    return `https://huggingface.co/${GLIMMER_KUJIRACHAN_GSQ_REPO}/resolve/${GLIMMER_KUJIRACHAN_GSQ_REVISION}/${filename}`;
  }
  if (filename in GLIMMER_KUJIRACHAN_UNSLOTH_FILES || /CHiPS-Abliterated-/i.test(filename)) {
    return `https://huggingface.co/${GLIMMER_KUJIRACHAN_UNSLOTH_REPO}/resolve/${GLIMMER_KUJIRACHAN_UNSLOTH_REVISION}/${filename}`;
  }
  if (filename in GLIMMER_UEP1UP_FILES || /JA-EN-Abliterated-/i.test(filename)) {
    return `https://huggingface.co/${GLIMMER_UEP1UP_REPO}/resolve/${GLIMMER_UEP1UP_REVISION}/${filename}`;
  }
  if (GLIMMER_UNSLOTH_BUILDS.some(b => GLIMMER_BUILD_FILES[b] === filename)) {
    return `https://huggingface.co/${GLIMMER_UNSLOTH_REPO}/resolve/${GLIMMER_UNSLOTH_REVISION}/${filename}`;
  }
  return `https://huggingface.co/${GLIMMER_META_REPO}/resolve/${GLIMMER_META_REVISION}/${filename}`;
}

export const GLIMMER_VISION_GIB = 1.91;
export const GLIMMER_DFLASH_GIB = 1.53;
export const GLIMMER_VISION_GPU_MIN_GB = 23.5;
export const GLIMMER_VISION_DEVICES = Object.freeze(['cpu', 'gpu']);
export const GLIMMER_KV_FORMATS = Object.freeze(['auto', 'fp16', 'q8_0', 'q5_0', 'q4_1', 'nvfp4', 'q4_0']);

export const GLIMMER_CONTEXTS = Object.freeze([4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]);
export const GLIMMER_DEFAULT_CONTEXT = 131072;
export const GLIMMER_PARALLEL_CHOICES = Object.freeze([1, 2, 4, 8, 16, 32, 64]);
export const GLIMMER_PARALLEL_MAX = 64;

export const GLIMMER_SAMPLING = Object.freeze({ temperature: 1.0, top_p: 0.95, top_k: 64 });
export const GLIMMER_EFFORTS = Object.freeze(['low', 'medium', 'high', 'xhigh']);
export const GLIMMER_DEFAULT_EFFORT = 'xhigh';

export const isGlimmer = config =>
  config?.arch === GLIMMER_ARCH ||
  /(^|[\\/:])strata-(?:glimmer|muse)(\.exe)?$/i.test(String(config?.exe ?? '')) ||
  config?.exe === `component:${GLIMMER_COMPONENT}` ||
  config?.exe === 'component:strata-muse';

export const isGlimmerFamily = family => family === GLIMMER_FAMILY;

export const isGlimmerInstance = instance =>
  instance?.arch === GLIMMER_ARCH ||
  /^(?:muse-glimmer|glimmer-)/i.test(String(instance?.model ?? instance?.apiModelId ?? instance?.modelId ?? ''));

export const isUnifiedCard = card =>
  !!card && (card.uma === true || Number(card.unified_gb) > 0 || String(card.vendor ?? '').toLowerCase() === 'apple');

export const glimmerPicturesCard = hardware =>
  [...(hardware?.gpus ?? [])]
    .filter(g => g && g.usable !== false)
    .sort((a, b) => (Number(b.vram_gb) || 0) - (Number(a.vram_gb) || 0))[0] ?? null;

/** Default Vision encoder placement: CPU on < 23.5 GiB discrete cards (< 22 GB cards), GPU on >= 23.5 GiB (24 GB+) or UMA; explicit cpu|gpu wins. */
export function glimmerVisionDevice(card, choice) {
  if (choice === 'cpu' || choice === 'gpu') return choice;
  if (isUnifiedCard(card)) return 'gpu';
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram >= GLIMMER_VISION_GPU_MIN_GB ? 'gpu' : 'cpu';
}

export const glimmerSavedVisionDevice = config =>
  GLIMMER_VISION_DEVICES.includes(config?.[GLIMMER_VISION_DEVICE_KEY]) ? config[GLIMMER_VISION_DEVICE_KEY] : null;

export function glimmerVisionShard(config) {
  if (!isGlimmer(config)) return null;
  const key = config?.[GLIMMER_VISION_KEY];
  if (typeof key === 'string' && key.length > 0) return key;
  if (!Array.isArray(config?.args)) return null;
  const at = config.args.indexOf('--mmproj');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}

export function withoutGlimmerVision(args) {
  const list = (Array.isArray(args) ? args : []).map(String);
  const out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--mmproj' || list[i] === '--vision-mode') {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}

export const glimmerPictureArgs = (file, device) => [
  '--mmproj',
  String(file),
  '--vision-mode',
  device === 'cpu' || device === 'gpu' ? device : 'auto',
];

export function glimmerVisionPatch(word, card) {
  if (word === 'no') return { [GLIMMER_VISION_KEY]: null, [GLIMMER_VISION_DEVICE_KEY]: null };
  if (word === 'cpu' || word === 'gpu') return { [GLIMMER_VISION_DEVICE_KEY]: word };
  if (word === 'yes') return { [GLIMMER_VISION_DEVICE_KEY]: glimmerVisionDevice(card, null) };
  return {};
}

export const glimmerMtpChoice = config =>
  config?.mtp === false ? 'off' : config?.mtp === true || !!config?.[GLIMMER_DRAFT_KEY] ? 'on' : 'auto';

export const glimmerMtpPatch = choice =>
  choice === 'off' ? { mtp: false, [GLIMMER_DRAFT_KEY]: null } : choice === 'on' ? { mtp: true } : { mtp: null };

export const glimmerEffortChoice = config => {
  const w = String(config?.reasoning_effort ?? '').toLowerCase();
  if (w === 'low' || w === 'minimal' || w === 'none' || w === 'off') return 'low';
  if (w === 'medium' || w === 'med') return 'medium';
  if (w === 'high') return 'high';
  return 'xhigh';
};

export const glimmerEffortPatch = choice => {
  const w = String(choice ?? '').toLowerCase();
  return { reasoning_effort: w === 'low' ? 'low' : w === 'medium' ? 'medium' : w === 'high' ? 'high' : null };
};

/** Map UI / chat reasoning level to ATEM reasoning effort word (low | medium | high | xhigh; default xhigh). */
export const glimmerEffortWord = level => {
  const key = String(level ?? 'xhigh').toLowerCase();
  if (key === 'off' || key === 'none' || key === 'minimal' || key === 'low') return 'low';
  if (key === 'medium' || key === 'med') return 'medium';
  if (key === 'high') return 'high';
  return 'xhigh';
};
