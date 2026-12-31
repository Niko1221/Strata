import { engineCards, sharesMemory } from './model-devices.mjs';
/**
 * Mistral 5 NemoChonk-Nano-95B-A7B (95.2B total, 6.7B active; Strata's own Ultra and Compact `.strata` packs) runs on its own engine program, strata-nemochonk (component
 * "strata-nemochonk", shape `nemochonk`), with the engine arch `nemochonk`. It is the fifth native `.strata` family (native-strata.mjs asks for all five at once). The names
 * here are the Python side's (terminal/strata_control/nemochonk_family.py); what is different from the other families:
 *  - the engine places the experts itself (everything on the card, the hot ones on the card and the rest in RAM, or part read from the SSD, as the launcher plans it:
 *    terminal/strata_control/nemochonk_fit.py, and the run config's engine flags are the launcher's, the app assumes none), so it starts on an 8 GB card too; there are no Flash-Next memory options and no K/V choice the menus offer;
 *  - the draft layer is the DMTP5 shard `NemoChonk-Nano-95B-A7B-DMTP5.strata` (1.00 GiB on disk; 0.35 GiB VRAM with Fast Partial-MTP), named by the run config's `nemochonk_dmtp5` (serve turns it into the engine's flags); ON by default in 0.2.36 on verified Fast Partial-MTP cards (mirrors `nemochonk_family.DRAFT_DEFAULT_ARCHES` / `nemochonk_fit.DMTP5_VRAM_GIB`);
 *  - pictures come from the Vision shard `NemoChonk-Nano-95B-A7B-Vision.strata` (1.62 GiB), named by the run config's `nemochonk_vision` (or a `--vision FILE` in its args);
 *  - reasoning has three levels, low / high (the model's default) / max; Off leaves the model-settings block out of the prompt (family.reasoning_level). The sampling contract of the
 *    model card (temperature 1.0, top_p 1.0, min_p 0.005, never a repetition penalty) is the server's default for this family, not the app's;
 *  - a tiered start fills its expert store before the engine says READY: the start may wait up to 30 minutes.
 */
export const NEMOCHONK_ARCH = 'nemochonk';
export const NEMOCHONK_FAMILY = 'nemochonk';
/** The official builds (nemochonk_family.OFFICIAL_BUILDS) and Kujirachan CHiPS-Abliterated .strata packs (nemochonk_family.CHIPS_BUILDS). */
export const NEMOCHONK_OFFICIAL_MODELS = Object.freeze(['Ultra', 'Compact']);
export const NEMOCHONK_CHIPS_MODELS = Object.freeze(['CHiPS-Ultra', 'CHiPS-Compact']);
export const NEMOCHONK_MODELS = ['Ultra', 'Compact', 'CHiPS-Ultra', 'CHiPS-Compact'];
export const NEMOCHONK_CHIPS_FILES = Object.freeze({
  'CHiPS-Ultra': 'NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Ultra.strata',
  'CHiPS-Compact': 'NemoChonk-Nano-95B-A7B-CHiPS-Abliterated-Compact.strata',
});
export const NEMOCHONK_CHIPS_SIZES = Object.freeze({
  'CHiPS-Ultra': 50_699_124_736,
  'CHiPS-Compact': 38_153_666_560,
});
/** Official ISTA-DASLab GSQ-RCO GGUF builds (unified ncx runtime; mirrors terminal/strata_control/nemochonk_family.py GSQRCO_*). */
export const NEMOCHONK_GSQRCO_MODELS = Object.freeze([
  'GSQ-RCO-IQ3_S',
  'GSQ-RCO-IQ3_XXS',
  'GSQ-RCO-IQ2_S',
  'GSQ-RCO-IQ2_XS',
  'GSQ-RCO-IQ2_XXS',
]);
export const NEMOCHONK_ALL_MODELS = Object.freeze([...NEMOCHONK_GSQRCO_MODELS, ...NEMOCHONK_MODELS]);
export const NEMOCHONK_GSQRCO_RELEASED = true;
export const NEMOCHONK_GSQRCO_FILES = Object.freeze({
  'GSQ-RCO-IQ3_S': 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf',
  'GSQ-RCO-IQ3_XXS': 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf',
  'GSQ-RCO-IQ2_S': 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf',
  'GSQ-RCO-IQ2_XS': 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf',
  'GSQ-RCO-IQ2_XXS': 'NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf',
});
export const NEMOCHONK_GSQRCO_SIZES = Object.freeze({
  'GSQ-RCO-IQ3_S': 39_965_122_144,
  'GSQ-RCO-IQ3_XXS': 37_009_231_456,
  'GSQ-RCO-IQ2_S': 34_051_706_464,
  'GSQ-RCO-IQ2_XS': 31_086_095_968,
  'GSQ-RCO-IQ2_XXS': 28_141_301_344,
});
/** True when `path` names one of the GSQ-RCO GGUF builds that run on the unified ncx runtime (not a companion or legacy community GGUF). */
export const isNemochonkGsqrcoPath = path => {
  const base = String(path ?? '').replace(/\\/g, '/').split('/').pop().toLowerCase();
  if (!base.endsWith('.gguf') || base.startsWith('mtp-') || base.startsWith('mmproj-')) return false;
  return Object.values(NEMOCHONK_GSQRCO_FILES).some(f => f.toLowerCase() === base) || (base.startsWith('nemochonk') && base.includes('gsq-rco'));
};
export const NEMOCHONK_TITLE = 'NemoChonk-Nano-95B-A7B';
export const NEMOCHONK_COMPONENT = 'strata-nemochonk';
/** The run config's keys for the two shards (nemochonk_family.DMTP5_CONFIG_KEY / VISION_CONFIG_KEY). */
export const NEMOCHONK_DMTP5_KEY = 'nemochonk_dmtp5';
export const NEMOCHONK_VISION_KEY = 'nemochonk_vision';
export const NEMOCHONK_DMTP5_FILE = 'NemoChonk-Nano-95B-A7B-DMTP5.strata';
export const NEMOCHONK_VISION_FILE = 'NemoChonk-Nano-95B-A7B-Vision.strata';
/** THE drafting default of the family (0.2.36: Fast Partial-MTP is ON by default on verified cards; mirrors nemochonk_family.DEFAULT_DMTP5_METAL and DRAFT_DEFAULT_ARCHES; nemochonk_family.DEFAULT_DMTP5 stays False for unknown discrete cards). Auto means this word. */
export const NEMOCHONK_DEFAULT_DMTP5 = true;
/** Fast Partial-MTP VRAM footprint in GiB (mirrors nemochonk_fit.DMTP5_VRAM_GIB / nemochonk_family.DRAFT_HOLD_DMTP5_GIB; the shard file on disk is 1.00 GiB, 1,075,544,064 bytes). */
export const NEMOCHONK_DMTP5_GIB = 0.35;
/** Is drafting on in a saved run config: the app's switch (mtp true) or the shard named in its key (the launcher writes the key only when drafting is on); mtp false is off; nothing is false (matches serve/nemochonk_kind.py). */
export const nemochonkDraftingOn = config => config?.mtp === false ? false : (config?.mtp === true || !!config?.[NEMOCHONK_DMTP5_KEY]);
/** The Draft layer choice of a saved run config as the menu says it: off (the app's own switch, mtp false), on (forced) or auto (the family default, resolved per hardware by Control). */
export const nemochonkMtpChoice = config => config?.mtp === false ? 'off' : config?.mtp === true ? 'on' : 'auto';
/** What to write into a run config for a choice: off = the app's switch false, on = switch true, auto = neither (keep nemochonk_dmtp5 on disk so Control's default stays active). */
export const nemochonkMtpPatch = choice => choice === 'off' ? { mtp: false } : choice === 'on' ? { mtp: true } : { mtp: null };
/** A start of this family may wait this long for READY (seconds; serve/nemochonk_kind.py READY_WINDOW_S; Control accepts at most 1800). */
export const NEMOCHONK_READY_S = 1800;
/** How long the engine may take to end when it is stopped (seconds, the run's --shutdown-timeout): it gives back its pinned expert memory, which takes longer than the 15 s the other models get. */
export const NEMOCHONK_DRAIN_S = 90;
/** The context sizes the family offers (nemochonk_family.CONTEXTS): 4K up to 1M; the app opens at 128K. */
export const NEMOCHONK_CONTEXTS = Object.freeze([4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]);
export const NEMOCHONK_DEFAULT_CONTEXT = 131072;
/** Conversations at once (nemochonk_family.PARALLEL_MAX): opt-in text batching on a single CUDA card. */
export const NEMOCHONK_PARALLEL_MAX = 4;

/** Recheck saved settings after GPU selection. A single slot also overrides stale engine flags. */
export function nemochonkParallelFor(config, hardware) {
  const args = Array.isArray(config?.args) ? config.args.map(String) : [];
  const mine = Array.isArray(config?.user_args) ? config.user_args.map(String) : [];
  const at = Math.max(args.lastIndexOf('--parallel'), args.lastIndexOf('--batch'));
  const override = Math.max(mine.lastIndexOf('--parallel'), mine.lastIndexOf('--batch'));
  if (config?.parallel == null && at < 0 && override < 0) return undefined;
  if (String(config.backend || 'cuda').toLowerCase() !== 'cuda' || !nemochonkIsPack(config)) return 1;
  const selected = config.gpu == null ? null : [config.gpu].flat().map(Number);
  if (selected && selected.length !== 1) return 1;
  const cards = (hardware?.gpus ?? []).filter((g, i) => g && g.usable !== false &&
    (!selected || selected.includes(Number(g.index ?? i))) &&
    ['nvidia', 'cuda'].includes(String(g.vendor ?? hardware?.engine_vendor ?? 'nvidia').toLowerCase()));
  const card = cards[0];
  if (cards.length !== 1 || card.unified || card.uma || card.unified_memory || card.unified_gb > 0) return 1;
  if (args.some((flag, i) => ['--peer-device', '--peer-auto', '--peer-pool'].includes(flag) ||
      (flag === '--gpus' && args[i + 1] !== '1') || (flag === '--gpu-ids' && !/^[0-9]+$/.test(args[i + 1])))) return 1;
  const n = Math.floor(Number(override >= 0 ? mine[override + 1] : config.parallel ?? args[at + 1]));
  return Number.isFinite(n) ? Math.max(1, Math.min(n, NEMOCHONK_PARALLEL_MAX)) : 1;
}
/** The model card's sampling contract: what a request that says nothing gets (the server applies it; the app only shows it). */
export const NEMOCHONK_SAMPLING = Object.freeze({ temperature: 1.0, top_p: 1.0, min_p: 0.005 });
export const isNemochonk = config => config?.arch === NEMOCHONK_ARCH || /(^|[\\/:])strata-nemochonk(\.exe)?$/i.test(String(config?.exe ?? '')) || config?.exe === 'component:strata-nemochonk';
export const isNemochonkFamily = family => family === NEMOCHONK_FAMILY;
/** A loaded instance (or a model id / API model id): NemoChonk-Nano-95B-A7B. */
export const isNemochonkInstance = instance => instance?.arch === NEMOCHONK_ARCH || /^nemochonk/i.test(String(instance?.model ?? instance?.apiModelId ?? instance?.modelId ?? ''));
/** The pictures shard of a NemoChonk run config: the key `nemochonk_vision`, else the `--mmproj` (the engine's own flag, what the launcher writes) or `--vision` <shard.strata> of its args; null when there is none. */
export function nemochonkVisionShard(config) {
  if (!isNemochonk(config)) return null;
  const key = config?.[NEMOCHONK_VISION_KEY];
  if (typeof key === 'string' && key.length > 0) return key;
  if (!Array.isArray(config?.args)) return null;
  const at = ['--mmproj', '--vision'].map(flag => config.args.indexOf(flag)).find(i => i >= 0) ?? -1;
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}
/** Strip `--mmproj FILE` / `--vision FILE` (and a `--vision-max-pixels N` picture size cap, a `--vision-device D`) from a NemoChonk args list: both belong to the picture reader. */
export function withoutNemochonkVision(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--mmproj' || list[i] === '--vision' || list[i] === '--vision-mode' || list[i] === '--vision-max-pixels' || list[i] === '--vision-device') {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}
/**
 * Where the pictures are read (owner rule 12-18): the Pixtral reader (the Vision shard, 1.62 GiB) runs on the processor and its RAM on a graphics card of LESS than 24 GB, on the card from 24 GB up,
 * and a unified-memory PC (Strix Halo, a Mac, DGX Spark) counts as 24 GB or more. The run config's `nemochonk_vision_device` (cpu | gpu; the launcher writes it) says it; a person's choice (the Image encoder
 * device menu: GPU or CPU) wins, Automatic follows the rule. Mirrors src/lib/nemochonk-pictures.ts (the Models page's note and fit figures); tests/nemochonk-vision-device.test.mjs pins both.
 */
export const NEMOCHONK_VISION_DEVICE_KEY = 'nemochonk_vision_device';
export const NEMOCHONK_VISION_DEVICES = Object.freeze(['cpu', 'gpu']);
export const NEMOCHONK_VISION_GIB = 1.62;
export const NEMOCHONK_VISION_GPU_MIN_GB = 0;
const REPORTED_SLACK_GB = 1.0;      // reporting slack for discrete VRAM floors
export const isUnifiedCard = sharesMemory;
/** The biggest usable card of a hardware report (the one the picture reader would run on). */
export function nemochonkPicturesCard(hardware, config) {
  const cards = engineCards(hardware?.gpus?.map((g,index) => ({ index, ...g })), hardware?.engine_vendor).filter(g => g.usable !== false);
  const main = Array.isArray(config?.gpu) ? config.gpu.at(-1) : config?.gpu;
  return cards.find(g => g.index === main) ?? cards.sort((a,b) => b.vram_gb - a.vram_gb)[0] ?? null;
}
/** "cpu" or "gpu": the choice (cpu / gpu) wins; Automatic (anything else): unified memory or any discrete GPU reads on the card (v0.2.47 dynamic elastic Vision); GPU-less systems fall back to cpu. */
export function nemochonkVisionDevice(card, choice) {
  if (choice === 'cpu' || choice === 'gpu') return choice;
  if (isUnifiedCard(card)) return 'gpu';
  const vram = Number(card?.vram_gb);
  return Number.isFinite(vram) && vram > 0 && vram >= NEMOCHONK_VISION_GPU_MIN_GB - REPORTED_SLACK_GB ? 'gpu' : 'cpu';
}
/** What the reader takes: RAM on the processor, video memory on the card. */
export const nemochonkVisionCost = device => device === 'cpu' ? { ram_gb: NEMOCHONK_VISION_GIB, vram_gb: 0 } : { ram_gb: 0, vram_gb: NEMOCHONK_VISION_GIB };
/** The run config's saved word (cpu | gpu) or null (nothing saved: the rule decides). */
export const nemochonkSavedVisionDevice = config => NEMOCHONK_VISION_DEVICES.includes(config?.[NEMOCHONK_VISION_DEVICE_KEY]) ? config[NEMOCHONK_VISION_DEVICE_KEY] : null;
/** The Read pictures word of a Load (yes | no | cpu | gpu) written into a NemoChonk run config: a picture reader on the card or the processor goes into `nemochonk_vision_device`, Automatic (yes) writes
 *  what the rule gives for this PC, no leaves the shard and the device word out of the start. Returns the config's changed keys (null = delete the key). */
export function nemochonkVisionPatch(word, card) {
  if (word === 'no') return { [NEMOCHONK_VISION_KEY]: null, [NEMOCHONK_VISION_DEVICE_KEY]: null };
  if (word === 'cpu' || word === 'gpu') return { [NEMOCHONK_VISION_DEVICE_KEY]: word };
  if (word === 'yes') return { [NEMOCHONK_VISION_DEVICE_KEY]: nemochonkVisionDevice(card, null) };
  return {};
}
/** A run config of one of Strata's own `.strata` packs or GSQ-RCO `.gguf` builds (both run on the unified ncx engine with `--vision FILE --vision-mode cpu|gpu`) as against a legacy community GGUF (the PR engine's `--mmproj FILE`). */
export const nemochonkIsPack = config => {
  const args = (Array.isArray(config?.args) ? config.args : []).map(String), at = args.indexOf('--model');
  if (at < 0 || at + 1 >= args.length) return false;
  return /\.strata$/i.test(args[at + 1]) || isNemochonkGsqrcoPath(args[at + 1]);
};
/** The picture-reader flags for a shard file: a pack gets `--vision FILE --vision-mode cpu|gpu`, a GGUF `--mmproj FILE`. */
export const nemochonkPictureArgs = (config, file, device) => nemochonkIsPack(config) ? ['--vision', String(file), ...(device === 'cpu' || device === 'gpu' ? ['--vision-mode', device] : [])] : ['--mmproj', String(file)];
/**
 * What a start with pictures on says about them, kept consistent: a pack names its reader as `--vision FILE --vision-mode D` (an older Strata wrote `--mmproj FILE`, which ncx does not read: it
 * becomes `--vision FILE`), a GGUF keeps `--mmproj`; the run config keys nemochonk_vision (the shard) and nemochonk_vision_device (cpu | gpu: the saved word, else the 40 GB rule for `card`) say the same,
 * as serve rebuilds the flags from them. Returns the keys to set on the config ({args, nemochonk_vision, nemochonk_vision_device}); {} when there is no shard.
 */
export function nemochonkVisionSync(config, card) {
  const shard = nemochonkVisionShard(config);
  if (!shard) return {};
  const device = nemochonkSavedVisionDevice(config) ?? nemochonkVisionDevice(card, null);
  const out = { [NEMOCHONK_VISION_KEY]: shard, [NEMOCHONK_VISION_DEVICE_KEY]: device };
  if (!Array.isArray(config.args)) return out;
  const list = config.args.map(String), args = [];
  const pack = nemochonkIsPack(config);
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--vision-mode') { if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++; continue; }
    if (pack && list[i] === '--mmproj' && i + 1 < list.length && !list[i + 1].startsWith('--')) { args.push('--vision', list[++i], '--vision-mode', device); continue; }
    args.push(list[i]);
    if (pack && list[i] === '--vision' && i + 1 < list.length && !list[i + 1].startsWith('--')) { args.push(list[++i], '--vision-mode', device); }
  }
  out.args = args;
  return out;
}
/** A NemoChonk run config with what the app writes in the one spelling: reasoning_effort max, never xhigh (serve maps only some words); xhigh is still read. */
export function nemochonkNormalized(config) {
  const w = String(config?.reasoning_effort ?? '').toLowerCase();
  return w === 'xhigh' || w === 'maximum' ? { ...config, reasoning_effort: 'max' } : config;
}
/**
 * The Computer use choice (owner rule 12-19 03:40: keep the whole card's memory and the RAM busy; only "Leave room for my work" holds RAM back): the same numbers as Qwen4 (qwen4.mjs RAM_RESERVE_*),
 * mirrored from strata_control/nemochonk_family.py (RAM_RESERVE_SYSTEM_MIB, RAM_RESERVE_WORK_FRACTION, VRAM_RESERVE_WORK_MIB; tests/nemochonk-reserve.test.mjs parses the Python).
 *  - Full performance (the default): all the card's memory for experts (no video-memory flag), the rest of the experts pinned in RAM, 2 GiB of RAM kept free;
 *  - Leave room for my work: 20 % of the RAM free (never under 5 or over 8 GiB, native-resources.mjs ramKeepGib), still no video-memory flag;
 *  - video memory is held back ONLY by the person's "GPU memory for other apps" number (the run config's vram_reserve_mib; the engine takes the card total less it as --vram-gib: the launcher computes it);
 *  - the person's own RAM reserve (Settings) wins over both.
 * The RAM goes to the engine start as STRATA_RAM_KEEP_GIB (native-resources.mjs withRamReserve), the key Qwen4 and the Flash-Next engine already use.
 */
export const NEMOCHONK_RAM_RESERVE_SYSTEM_MIB = 2048;
export const NEMOCHONK_RAM_RESERVE_WORK_FRACTION = 0.2;
export const NEMOCHONK_RAM_RESERVE_WORK_MIN_GIB = 5;
export const NEMOCHONK_RAM_RESERVE_WORK_MAX_GIB = 8;
export const NEMOCHONK_VRAM_RESERVE_WORK_MIB = 1536;
export const NEMOCHONK_VRAM_RESERVE_WORK_LARGE_MIB = 1024;
/** The profile the Models page opens on for this family: Full performance. */
export const NEMOCHONK_DEFAULT_PROFILE = 'performance';
/** The GiB of RAM the system keeps while NemoChonk runs: the person's own number first, else 2 GiB (Full performance, also when no choice was made) or 20 % of the RAM (Leave room for my work). */
export function nemochonkRamKeepGib(profile, ramGib, userGib = null) {
  const user = Number(userGib);
  if (userGib !== null && userGib !== undefined && Number.isSafeInteger(user) && user > 0) return user;
  if (String(profile ?? NEMOCHONK_DEFAULT_PROFILE).toLowerCase() !== 'work') return Math.ceil(NEMOCHONK_RAM_RESERVE_SYSTEM_MIB / 1024);
  const ram = Number(ramGib);
  return Math.min(NEMOCHONK_RAM_RESERVE_WORK_MAX_GIB, Math.max(NEMOCHONK_RAM_RESERVE_WORK_MIN_GIB, Math.ceil((Number.isFinite(ram) ? ram : 0) * NEMOCHONK_RAM_RESERVE_WORK_FRACTION)));
}
/** Display-aware MiB of video memory held back (#10666): explicit user number wins; "Leave room for my work" holds 1536 MiB on <= 16 GB display GPUs (1024 MiB above 16 GB; 0 on headless, UMA, or Metal); Full performance holds 0. */
export const nemochonkVramReserveMib = (profile, userMib = null, hardware = null, config = null) => {
  const user = Number(userMib);
  if (userMib !== null && userMib !== undefined && Number.isFinite(user) && user > 0) return Math.round(user);
  if (String(profile ?? NEMOCHONK_DEFAULT_PROFILE).toLowerCase() !== 'work') return 0;
  if (String(config?.backend ?? '').toLowerCase() === 'metal') return 0;
  const gpus = Array.isArray(hardware?.gpus) ? hardware.gpus : [];
  const raw = config?.gpu;
  const placement = Array.isArray(raw) ? raw : raw !== undefined && raw !== null ? [raw] : [0];
  const matched = gpus.filter(g => g && placement.includes(g.index));
  const placed = matched.length ? matched : gpus.filter(g => g && g.usable !== false);
  const headless = placed.length > 0 && placed.every(g => g?.drives_display === false);
  const shared = placed.length > 0 && placed.some(g => g?.uma === true || g?.unified === true || Number(g?.unified_gb) > 0);
  if (headless || shared) return 0;
  const mem = placed.map(g => Number(g?.vram_gb)).filter(n => Number.isFinite(n) && n > 0);
  const minVram = mem.length ? Math.min(...mem) : null;
  return minVram !== null && minVram > 16 ? NEMOCHONK_VRAM_RESERVE_WORK_LARGE_MIB : NEMOCHONK_VRAM_RESERVE_WORK_MIB;
};
/** Does the person's own RAM choice stand in this config (a --ram-keep-gib or STRATA_RAM_KEEP_GIB of theirs): then the profile adds nothing. */
export const nemochonkOwnRamKeep = config => (Array.isArray(config?.args) && config.args.map(String).includes('--ram-keep-gib')) || !!config?.env?.STRATA_RAM_KEEP_GIB;
/** The "Effort by default" of a saved NemoChonk run config as the settings screen says it (key `reasoning_effort`): off, low, high (also when absent: the model's default) or max. */
export const nemochonkEffortChoice = config => {
  const w = String(config?.reasoning_effort ?? '').toLowerCase();
  return w === 'none' || w === 'off' ? 'off' : w === 'low' || w === 'minimal' ? 'low' : w === 'max' || w === 'xhigh' ? 'max' : 'high';
};
/** What saving that setting writes: High is the model's default and leaves the key out (null removes it), Off is "none". */
export const nemochonkEffortPatch = choice => ({ reasoning_effort: choice === 'off' ? 'none' : choice === 'low' ? 'low' : choice === 'max' ? 'max' : null });
/** The reasoning word a NemoChonk request carries from the menu's level: Off (and nothing chosen yet means the model's own default, High) is none, Low is low, Medium and High are high, Max is max. */
export const nemochonkEffortWord = level => {
  const key = String(level ?? 'high').toLowerCase();
  if (key === 'off' || key === 'none') return 'none';
  if (key === 'low' || key === 'minimal') return 'low';
  if (key === 'max' || key === 'xhigh' || key === 'maximum') return 'max';
  return 'high';
};
