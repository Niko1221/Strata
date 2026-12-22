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

export const GLIMMER_GSQ_BUILDS = Object.freeze(['GSQ-RCO-IQ2_XS', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S']);
export const GLIMMER_UNSLOTH_BUILDS = Object.freeze(['NVFP4', 'UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16']);
export const GLIMMER_META_BUILDS = Object.freeze(['INT4-Q4_K']);
export const GLIMMER_MODELS = Object.freeze([...GLIMMER_GSQ_BUILDS, ...GLIMMER_UNSLOTH_BUILDS, ...GLIMMER_META_BUILDS]);

export const GLIMMER_DRAFT_KEY = 'glimmer_draft';
export const GLIMMER_VISION_KEY = 'glimmer_mmproj';
export const GLIMMER_VISION_DEVICE_KEY = 'glimmer_vision_device';
export const GLIMMER_ENGRAM_CORR_KEY = 'glimmer_engram_corr';
export const GLIMMER_DSV41_SHARD3_KEY = 'glimmer_dsv41_shard3';
export const GLIMMER_QSA_INDEX_KEY = 'glimmer_qsa_index';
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
});

export function glimmerDownloadUrl(buildOrFile) {
  const filename = GLIMMER_BUILD_FILES[buildOrFile] ?? String(buildOrFile ?? '');
  if (filename in GLIMMER_GSQ_FILES) {
    return `https://huggingface.co/${GLIMMER_GSQ_REPO}/resolve/${GLIMMER_GSQ_REVISION}/${filename}`;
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
