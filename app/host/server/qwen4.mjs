/**
 * Qwen Qwen4-35B-A3B (Strata's own `.strata` quantization in three builds: Compact, Balanced, Ultra) runs on the shape engine of the `q4_lite` geometry (component "strata-q4-lite",
 * run config exe "component:strata-q4-lite", arch `qwen4exp_q4_lite`), a compile of the Strata engine program. It is the fourth native `.strata` family after Hy4-Flash, Inkling-2-Mini
 * and Ling-3.2-Air (native-strata.mjs asks for all four at once). What is different from them:
 *  - three builds, picked by video memory (terminal/strata_control/qwen4_fit.py: Compact 12 to 16 GB, Balanced 24 GB, Ultra 32 GB or more), and a PLE table beside the model (Q4 by default,
 *    Q8_0 when the RAM allows);
 *  - the draft layer is the MTP sidecar `Qwen4-35B-A3B-MTP.strata`, named by the run config's `qwen4_mtp` (serve turns it into the engine's flags), Auto / On / Off like Ling's;
 *  - no Expert skip, and no tiers: the Models page shows the build, the PLE table and where the model lives;
 *  - thinking has four effort levels (Off, Low, High, X-High: QWEN4_EFFORTS), off unless asked for; the run config's key is `effort`, a request's `reasoning_effort` carries the level word.
 */
import { existsSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { parseSaved as parseRoles } from './gpu-roles.mjs';
import { capture as captureUserArgs, setFlag as setUserFlag, stamped as stampedUserArgs, groups, flagOf, merge } from './native-user-args.mjs';
export const QWEN4_ARCH = 'qwen4exp_q4_lite';
export const QWEN4_FAMILY = 'qwen4-35b-a3b';
export const QWEN4_COMPONENT = 'strata-q4-lite';
/** The builds (terminal/strata_control/qwen4_family.py BUILDS). */
export const QWEN4_MODELS = ['Compact', 'Balanced', 'Ultra'];
/** Unsloth's GGUF builds (owner, 2026-12-04: "all quants able to be picked"; qwen4_family.GGUF_BUILDS, the first is the default pick GGUF_BUILD), run by the same engine with the same flow for every quant. Never the recommended
 *  build, no PLE file of their own (shard 2 holds the table), the picture reader is mmproj-BF16.gguf; the host reads `--vision` and `--loop` from the args exactly as for the other builds. The model's name in a run config is
 *  qwen4-35b-a3b-ud-q4_k_xl / -ud-iq4_xs / -ud-iq3_xxs. */
export const QWEN4_GGUF_BUILDS = Object.freeze(['UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'UD-Q8_K_XL', 'UD-Q4_K_M', 'GSQ-RCO-IQ2_S', 'GSQ-RCO-Q2_K_XL', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S', 'GSQ-RCO-IQ3_XXS-abliterated', 'GSQ-RCO-IQ2_S-abliterated', 'UkisAI-GSQ-RCO-IQ2_S', 'UkisAI-GSQ-RCO-Q2_K_XL', 'UkisAI-GSQ-RCO-IQ3_XXS', 'UkisAI-GSQ-RCO-IQ3_S', 'GSQ-RCO-Q3_K_XXS', 'GSQ-RCO-Q3_K', 'GSQ-RCO-Q3_K_XL', 'GSQ-RCO-Q4_K_S']);
export const QWEN4_GGUF_BUILD = QWEN4_GGUF_BUILDS[0];
export const QWEN4_GGUF_TITLES = Object.freeze({ 'UD-Q4_K_XL': 'UD-Q4_K_XL (Unsloth GGUF)', 'UD-IQ4_XS': 'UD-IQ4_XS (Unsloth GGUF)', 'UD-IQ3_XXS': 'UD-IQ3_XXS (Unsloth GGUF)', 'UD-Q5_K_XL': 'UD-Q5_K_XL (Unsloth GGUF)', 'UD-Q6_K_XL': 'UD-Q6_K_XL (Unsloth GGUF)', 'UD-Q8_K_XL': 'UD-Q8_K_XL (Unsloth GGUF)', 'UD-Q4_K_M': 'UD-Q4_K_M (Unsloth GGUF)', 'GSQ-RCO-IQ2_S': 'GSQ-RCO-IQ2_S (ISTA-DASLab GGUF)', 'GSQ-RCO-Q2_K_XL': 'GSQ-RCO-Q2_K_XL (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_XXS': 'GSQ-RCO-IQ3_XXS (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_S': 'GSQ-RCO-IQ3_S (ISTA-DASLab GGUF)', 'GSQ-RCO-IQ3_XXS-abliterated': 'GSQ-RCO-IQ3_XXS uncensored (SC117 GGUF)', 'GSQ-RCO-IQ2_S-abliterated': 'GSQ-RCO-IQ2_S uncensored (SC117 GGUF)', 'UkisAI-GSQ-RCO-IQ2_S': 'UkisAI-GSQ-RCO-IQ2_S (Swift, UkisAI GGUF)', 'UkisAI-GSQ-RCO-Q2_K_XL': 'UkisAI-GSQ-RCO-Q2_K_XL (Swift, UkisAI GGUF)', 'UkisAI-GSQ-RCO-IQ3_XXS': 'UkisAI-GSQ-RCO-IQ3_XXS (Swift, UkisAI GGUF)', 'UkisAI-GSQ-RCO-IQ3_S': 'UkisAI-GSQ-RCO-IQ3_S (Swift, UkisAI GGUF)', 'GSQ-RCO-Q3_K_XXS': 'GSQ-RCO-Q3_K_XXS (ISTA-DASLab GGUF)', 'GSQ-RCO-Q3_K': 'GSQ-RCO-Q3_K (ISTA-DASLab GGUF)', 'GSQ-RCO-Q3_K_XL': 'GSQ-RCO-Q3_K_XL (ISTA-DASLab GGUF)', 'GSQ-RCO-Q4_K_S': 'GSQ-RCO-Q4_K_S (ISTA-DASLab GGUF)' });
export const QWEN4_GGUF_TITLE = QWEN4_GGUF_TITLES[QWEN4_GGUF_BUILD];
export const QWEN4_ALL_BUILDS = [...QWEN4_MODELS, ...QWEN4_GGUF_BUILDS];
/** The canonical GGUF build a model name means ("qwen4-35b-a3b-ud-iq4_xs" or "UD-IQ4_XS" -> "UD-IQ4_XS"), else null. */
export const qwen4GgufBuildOf = model => { const w = String(model ?? '').toLowerCase().replace(/^qwen4-35b-a3b-/, ''); return QWEN4_GGUF_BUILDS.find(b => b.toLowerCase() === w) ?? null; };
export const isQwen4GgufBuild = model => qwen4GgufBuildOf(model) !== null;
/** The run config's key for the MTP sidecar (qwen4_family.MTP_CONFIG_KEY) and its mode word (MTP_MODE_KEY): "auto" (also when absent) or "on"; no path = off. */
export const QWEN4_MTP_KEY = 'qwen4_mtp';
export const QWEN4_MTP_MODE_KEY = 'qwen4_mtp_mode';
export const QWEN4_MTP_MODES = ['auto', 'on', 'off'];
export const QWEN4_MTP_FILE = 'Qwen4-35B-A3B-MTP.strata';
/** The Draft layer choice of a saved Qwen4 run config as the menu says it: off (the app's own switch, mtp false), dflash2, on (forced) or auto. */
export const qwen4MtpChoice = config => config?.mtp === false ? 'off' : String(config?.drafting ?? '').toLowerCase() === 'dflash2' ? 'dflash2' : (config?.mtp === true || config?.[QWEN4_MTP_MODE_KEY] === 'on') ? 'on' : 'auto';
/** What to write into a run config for a choice: off = the app's switch false, on = switch true and mode on, dflash2 = opt-in DFlash2 drafter, auto = neither (the engine decides). */
export const qwen4MtpPatch = choice => choice === 'off' ? { mtp: false } : choice === 'on' ? { mtp: true, [QWEN4_MTP_MODE_KEY]: 'on' } : choice === 'dflash2' ? { drafting: 'dflash2', mtp: null, [QWEN4_MTP_MODE_KEY]: null } : { mtp: null, [QWEN4_MTP_MODE_KEY]: null };
/** Loop (2 steps), OFF by default (owner): the model's recurrent-depth adapter, a 147 MB file (terminal/strata_control/qwen4_family.py LOOP_FILE, LOOP_CONFIG_KEY, ENGINE_FILE_FLAGS["loop"],
 *  ENGINE_LOOP_STEPS_FLAG, ENGINE_LOOP_CODA_FLAG, ENGINE_LOOP_DIRECT_FLAG, LOOP_STEPS). Shown only for Qwen4-35B-A3B with Strata's own quantization. ON = the run config's `qwen4_loop` holds the file's path and
 *  the engine's arguments carry `--loop-adapter FILE --loop-passes 2 --loop-coda universal|compact` (Q4-LOOP's real flags; the coda is compact ONLY for the Compact build); OFF = none of them.
 *  The flag names are in this ONE table (and tests/qwen4-family.test.mjs pins them to qwen4_family.py). */
export const QWEN4_LOOP_FILE = 'Qwen4-35B-A3B-Loop.safetensors';
export const QWEN4_LOOP_KEY = 'qwen4_loop';
export const QWEN4_LOOP_STEPS = 2;
export const QWEN4_LOOP_DIRECT_KEY = 'loop_direct_t1';      // qwen4_family.LOOP_DIRECT_CONFIG_KEY
export const QWEN4_LOOP_FLAGS = Object.freeze({ file: '--loop-adapter', steps: '--loop-passes', coda: '--loop-coda', direct: '--loop-direct-t1' });
/** The standalone strata-q4-lite engine's own Loop spelling (the .strata builds): `--loop 2 --loop-file PATH`. */
export const QWEN4_STRATA_LOOP_FLAGS = Object.freeze({ passes: '--loop', file: '--loop-file' });
/** The `--loop-coda` of the model a run config names: compact ONLY for the Compact .strata build; universal for Balanced, Ultra and the GGUF build (qwen4_family.loop_coda). */
export const qwen4LoopCoda = model => /(^|[\\/])Qwen4-35B-A3B-Compact\.strata$/i.test(String(model ?? '')) ? 'compact' : 'universal';
export const QWEN4_LOOP_CHOICES = ['off', 'on'];
/** THE Loop table (mirrors terminal/strata_control/qwen4_family.py LOOP_READY; src/lib/qwen4.ts mirrors it once more; tests/qwen4-family.test.mjs parses the Python dict and pins the three together): is Loop supported for a
 *  SOURCE of the model ("strata" = the Compact / Balanced / Ultra .strata builds, "gguf" = UD-Q4_K_XL) on a BACKEND of the engine? Keyed 'source/backend'. False = shown as "coming soon" and disabled, a request for `on` is written
 *  as off (no key, no flags, no download) and a saved key is stripped at the next Load. Loop runs only on the qwen4exp engine: 'gguf/cuda' flips to true when Q4-LOOP merges. */
export const QWEN4_LOOP_READY = Object.freeze({ 'strata/cuda': true, 'strata/hip': true, 'strata/metal': true, 'gguf/cuda': true, 'gguf/hip': false, 'gguf/metal': true });
/** What the standalone strata-q4-lite engine (the .strata builds) takes today: mirrors terminal/strata_control/qwen4_family.py STRATA_BUILD_FLAG_READY (mtp, vision, loop); the GGUF build (UD-Q4_K_XL, the qwen4exp engine) has them all.
 *  False = "coming with the engine": the app writes no key, no flag, downloads no file for it. tests/qwen4-family.test.mjs parses the Python dict and pins this and src/lib/qwen4.ts to it. */
export const QWEN4_STRATA_READY = Object.freeze({ mtp: true, vision: false, loop: true, parallel: false });
/** What a .strata tier takes on a Mac (Metal): converted at install and run on `strata`, so the draft layer and pictures work; Loop is coming. Mirrors qwen4_family.py STRATA_METAL_READY (the host test pins the Python, this and src/lib/qwen4.ts). */
export const QWEN4_STRATA_METAL_READY = Object.freeze({ mtp: true, vision: true, loop: true });
/** The draft layer / pictures for a build on a backend: the GGUF build yes everywhere; a .strata tier by the standalone host's table (QWEN4_STRATA_READY), or on Metal by QWEN4_STRATA_METAL_READY. */
/** A .strata tier on Intel Arc runs on the main `strata` (one engine, owner 2026-12-14; UD-Q4_K_XL stays the recommendation): the draft layer and pictures are ON (the package holds the CPU picture reader; Control's own word, the catalog row's images, still wins), Loop is OFF as on the main route there. Mirrors qwen4_family.py STRATA_SYCL_READY (the host test pins the Python, this and src/lib/qwen4.ts). */
export const QWEN4_STRATA_SYCL_READY = Object.freeze({ mtp: true, vision: true, loop: false });
const qwen4StrataTable = (backend, table, metalTable) => String(backend ?? '').toLowerCase() === 'metal' ? metalTable : String(backend ?? '').toLowerCase() === 'sycl' ? QWEN4_STRATA_SYCL_READY : table;
export const qwen4MtpReady = (build, table = QWEN4_STRATA_READY, backend = undefined, metalTable = QWEN4_STRATA_METAL_READY) => isQwen4GgufBuild(build) ? true : ['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) && qwen4StrataTable(backend, table, metalTable).mtp === true;
/** Where a .strata tier READS pictures on the standalone host AND the app turns it on (0.2.29): CUDA only. CUDA was measured (RTX 5070, strata-q4-lite 0.1.76, Compact: pictures answered, decode unchanged until a picture is read; Control passes
 *  --vision-reserve-mib 0 on a card that cannot hold build + reader, qwen4_kind._with_vision_reserve). HIP reads pictures too, but the engine reserves card memory for the reader at START and Control sets no reserve flag there: an RX 7900 XT 20 GB, Ultra,
 *  rx7900 0.1.76 keeps 78.8% of the experts on the card instead of 97.3% and decodes 22.9 tok/s instead of 70.3, before any picture is sent. So HIP behaves as in 0.2.28 (no Read pictures offered, no --vision) until Control gives it the same reserve rule.
 *  The table above stays the default for a Control that does not say; Control's own word (the catalog row's `images`) is `engineReady`. */
export const QWEN4_STRATA_VISION_BACKENDS = Object.freeze({ cuda: true, hip: false });
export const qwen4VisionReady = (build, table = QWEN4_STRATA_READY, backend = undefined, metalTable = QWEN4_STRATA_METAL_READY, engineReady = undefined) => isQwen4GgufBuild(build) ? true : ['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) && (qwen4StrataTable(backend, table, metalTable).vision === true || (engineReady === true && QWEN4_STRATA_VISION_BACKENDS[String(backend || 'cuda').toLowerCase()] === true));
export const QWEN4_STRATA_COMING_LABEL = 'Draft layer (MTP) - coming with the engine';
export const QWEN4_STRATA_COMING_NOTE = 'Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now.';
/** The K/V cache format (mirrors qwen4_family.py KV_CHOICES / KV_DEFAULT / KV_READY / KV_BACKENDS and src/lib/qwen4.ts; the host test pins the three): which formats a build takes and which it starts with. */
export const QWEN4_KV_CHOICES = Object.freeze({ gguf: Object.freeze(['int8', 'fp16', 'k8v4', 'fp8', 'q4_0']), strata: Object.freeze(['int8', 'fp16', 'k8v4', 'fp8', 'q4_0']) });
export const QWEN4_KV_DEFAULT = Object.freeze({ gguf: 'int8', strata: 'int8' });

/** Optional formats are discovered on demand. A format-only v1 engine can run a single resident request. */
export function qwen4KvarnOptions(caps) {
  if (caps?.version !== 1 || !Array.isArray(caps.formats)) return [];
  const routes = Array.isArray(caps.routes) ? caps.routes : [];
  return Array.from({ length: 7 }, (_, i) => 'kvarn' + (i + 2)).filter(kv => caps.formats.includes(kv)).map(kv => ({
    kv,
    routes: routes.filter(row => Array.isArray(row?.formats) && row.formats.includes(kv)).map(row => ({
      streaming: row.streaming === true, batch: row.batch === true, split: row.split === true,
      mtp: row.mtp === true, loop: row.loop === true, pipeline_windows: row.pipeline_windows === true,
    })),
  }));
}

// A nonempty GPU list wins over saved roles (server_parts.engines.gpu_list).
function kvarnCards(cfg) {
  const cards = (Array.isArray(cfg.gpu) ? cfg.gpu : String(cfg.gpu ?? '').split(',')).filter(g => String(g).trim());
  return cards.length ? cards.map(id => String(id).trim()) : Object.entries(parseRoles(cfg.gpu_roles) ?? {}).filter(([, role]) => role !== 'off').map(([id]) => id);
}

/** The first explicit MTP choice sent to setup. Auto leaves the next setting in charge. */
export function installMtpChoice(args) {
  const word = [args.mtp, args.drafting, args.drafter].map(v => String(v ?? '').toLowerCase()).find(v => ['on', 'off', 'mtp'].includes(v));
  return word === 'off' ? 'off' : word ? 'on' : undefined;
}

// The native parser consumes these values as a separate token. Normalize before merging user overrides
// so both spellings of a flag have the same precedence in the checks and in Serve.
const KVARN_VALUE_FLAGS = new Set(['--pipeline-windows', '--layer-split', '--split-device', '--peer-device',
  '--adapt-async', '--expert-cache-device1', '--expert-cache-device2', '--expert-cache-device3',
  '--draft', '--mtp', '--spec', '--spec-min-p', '--max-context']);
function kvarnTokens(args) {
  return groups(args).flatMap(group => {
    const raw = flagOf(group), at = raw.indexOf('=');
    if (at < 0 || !KVARN_VALUE_FLAGS.has(raw.slice(0, at))) return group;
    const value = raw.slice(at + 1);
    if (!value || value.startsWith('--') || group.length !== 1) throw new Error('Expected one value for ' + raw.slice(0, at) + '.');
    return [raw.slice(0, at), value];
  });
}

// Capture edits against the original args_written before converting spellings, as buildConfig does on load.
function kvarnArgs(cfg) {
  const args = kvarnTokens(cfg.args), user = kvarnTokens(captureUserArgs(cfg));
  return { args, user, flags: groups(merge(args, user)) };
}

/** A pipeline route advertises capabilities, not the actual split or drafter. Setup may still choose both. */
export function qwen4KvarnPipeline(cfg, setup = null, baseDir = '.') {
  return checkKvarnPipeline(cfg, setup, baseDir, kvarnArgs(cfg).flags);
}
// Native split lists require ASCII digits. Number() alone would accept hex and exponents.
const decimal = value => /^\d+$/.test(value) && Number(value) <= 2147483647;
function pipelineList(value, key) {
  const items = value.split(',');
  if (!items.every(decimal)) throw new Error(key + ' needs a comma-separated list of decimal integers.');
  return items.map(Number);
}
function checkKvarnPipeline(cfg, setup, baseDir, flags) {
  const get = key => {
    const g = flags.findLast(g => flagOf(g) === key);
    return g && (g[1] ?? '');
  };
  const enabled = key => !['0', 'off', 'false', 'no', 'none'].includes(get(key) ?? '0');
  if (!enabled('--pipeline-windows')) return false;
  const mode = get('--pipeline-windows');
  if (!['1', '2'].includes(mode)) throw new Error('Choose --pipeline-windows 0, 1 or 2.');
  if (setup ? setup.loop === 'on' : qwen4LoopChoice(cfg) === 'on') throw new Error('Loop requires one request at a time without pipelined windows.');
  for (const g of flags) {
    if (KVARN_VALUE_FLAGS.has(flagOf(g)) && (g.length !== 2 || !g[1])) throw new Error('Expected one value for ' + flagOf(g) + '.');
  }
  if (get('--max-ctx') !== undefined || (get('--max-context') !== undefined && !decimal(get('--max-context')))) throw new Error('Use --max-context with a decimal token count.');
  if (flags.some(g => flagOf(g).startsWith('--batch-mtp='))) throw new Error('--batch-mtp takes no value.');
  const placement = setup ? { gpu: setup.gpuRoles ? undefined : setup.gpus ?? setup.gpu, gpu_roles: setup.gpuRoles } : cfg;
  const cards = kvarnCards(placement);
  const explicit = get('--layer-split');
  const splitDevice = get('--split-device');
  const devices = splitDevice === undefined ? undefined : pipelineList(splitDevice, '--split-device');
  const single = cards.length ? cards.length < 2 : placement.gpu_roles || (!setup && !explicit);
  if (single || get('--peer-device') !== undefined || !cards.every(decimal) || new Set(cards.map(Number)).size !== cards.length
      || devices?.some((id, i) => id < 1 || (cards.length && id >= cards.length) || devices.indexOf(id) !== i)) {
    throw new Error('Pipelined windows need a layer split across distinct GPUs.');
  }
  // Serve requires a saved cut for each later card. Only a raw --layer-split may use fewer visible cards.
  const cuts = explicit ?? (setup ? '' : String(cfg.layer_split ?? '').toLowerCase().split(',').map(s => s.trim()).join(','));
  const points = cuts && cuts !== 'auto' ? pipelineList(cuts, '--layer-split') : [];
  // q4_lite has 40 layers. SplitDrive holds up to eight stages.
  if (points.some((n, i) => n < 2 || n >= 40 || (i && n <= points[i - 1]))) throw new Error('The layer split must rise from 2 through 39.');
  const stages = points.length ? points.length + 1 : devices ? devices.length + 1 : cards.length;
  if (stages > 8) throw new Error('Pipelined windows support up to eight stages.');
  if (points.length && explicit === undefined && cards.length !== stages) throw new Error('The saved layer split needs one cut per GPU after the first.');
  if ((devices && devices.length + 1 !== stages) || (cards.length && stages > cards.length)) throw new Error('The pipeline layer split does not match the selected GPUs.');
  if (mode === '1' && stages > 2) throw new Error('--pipeline-windows 1 needs exactly two stages.');
  if (!['0', '1'].includes(get('--adapt-async') ?? '0')) throw new Error('Choose --adapt-async 0 or 1.');
  if (stages > 2 && enabled('--adapt-async')) throw new Error('Pipelined windows on three or more stages do not support --adapt-async.');
  if ([1, 2, 3].some(i => enabled('--expert-cache-device' + i))) throw new Error('Pipelined windows do not support remote expert caches.');
  // Serve replaces plain speculation with the sidecar's K. Native MTP uses kVerifyNarrowT (8), independently of lookup windows.
  const sidecar = cfg[QWEN4_MTP_KEY], k = cfg.qwen4_mtp_spec;
  const spec = sidecar ? (Number.isInteger(k) && k !== 0 ? k : 3) : get('--spec');
  const minP = get('--spec-min-p');
  if (!sidecar && minP !== undefined && (!/^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(minP) || !Number.isFinite(Number(minP)))) throw new Error('Choose a finite nonnegative --spec-min-p.');
  const disabled = setup ? installMtpChoice(setup) === 'off' || setup.drafting === 'dflash2'
    : cfg.mtp === false || String(cfg[QWEN4_MTP_MODE_KEY]).toLowerCase() === 'off' || cfg.drafting === 'dflash2'
      || !decimal(spec) || Number(spec) < 2 || Number(spec) > 8
      || (sidecar ? !statSync(resolve(baseDir, sidecar, 'dense.bin'), { throwIfNoEntry: false })?.isFile()
        : cfg.drafting === 'off' || !get('--mtp'));
  if (disabled || !['mtp', 'auto'].includes(get('--draft') ?? 'mtp')) throw new Error('Pipelined windows need MTP with --spec 2 through 8.');
  return true;
}

/** Validate both the requested setup and the eventual launch against one installed route. */
export function checkQwen4Kvarn(cfg, choice, options, baseDir = '.', setup = null) {
  if (cfg.exe !== 'component:' + QWEN4_COMPONENT || cfg.arch !== QWEN4_ARCH || (cfg.backend ?? 'cuda') !== 'cuda'
      || !isQwen4GgufBuild(qwen4BuildOfConfig(cfg)) || !/\.gguf$/i.test(qwen4ModelArg(cfg))) {
    throw new Error('KVarN needs a Qwen4 GGUF model with the installed CUDA engine.');
  }
  const loop = qwen4LoopChoice(cfg) === 'on';
  if (choice?.loop !== undefined && choice.loop !== loop) throw new Error('The prepared Loop setting differs from the chosen setting.');
  const adapter = loop && resolve(baseDir, cfg[QWEN4_LOOP_KEY]);
  if (loop && (!qwen4LoopReadyFor(cfg) || !statSync(adapter, { throwIfNoEntry: false })?.isFile())) throw new Error(QWEN4_LOOP_MISSING);
  const { kv, context, resident, parallel } = choice ?? {};
  const option = options.find(item => item.kv === kv);
  if (!option) throw new Error('The installed engine does not offer this KVarN format.');
  if (!Number.isInteger(context) || context < 1 || context > 1048576 || !Number.isInteger(resident) || resident < 0 || resident > context
      || !Number.isInteger(parallel) || parallel < 1 || parallel > QWEN4_PARALLEL_MAX) {
    throw new Error('Choose a valid resident window and number of concurrent requests.');
  }
  const { args, user, flags } = kvarnArgs(cfg);
  const flag = g => flagOf(g).split('=')[0];
  if (!loop && flags.some(g => QWEN4_ALL_LOOP_FLAGS.includes(flag(g)))) throw new Error(QWEN4_LOOP_MISSING);
  const has = key => flags.some(g => flag(g) === key);
  const ctx = flags.filter(g => ['--max-context', '--max-ctx'].includes(flag(g))).at(-1);
  if (Number(ctx?.[1] ?? ctx?.[0].split('=')[1]) !== context) throw new Error('The prepared model context differs from the selected context. Apply the new context first.');
  const required = [];
  if (resident > 0 && resident < context) {
    if (process.env.STRATA_KV_MAIN_OFF !== undefined || cfg.env?.STRATA_KV_MAIN_OFF !== undefined) throw new Error('STRATA_KV_MAIN_OFF disables the selected window.');
    required.push('streaming');
  }
  if (parallel > 1) required.push('batch');
  const pipeline = checkKvarnPipeline(cfg, setup, baseDir, flags);
  if (pipeline) required.push('pipeline_windows');
  if (loop) {
    if (parallel !== 1) throw new Error('Loop requires one request at a time without pipelined windows.');
    required.push('loop');
  }
  if (required.length) {
    const count = kvarnCards(cfg).length;
    if (pipeline || has('--layer-split') || (count > 1 && !has('--peer-device'))) required.push('split');
    const requested = setup && installMtpChoice(setup);
    const saved = cfg.mtp !== false && cfg[QWEN4_MTP_MODE_KEY] !== 'off' && (cfg[QWEN4_MTP_KEY] || has('--mtp') || has('--batch-mtp'));
    if (!loop && (pipeline || requested === 'on' || (requested !== 'off' && saved))) required.push('mtp');
    if (!option.routes.some(row => required.every(key => row[key] === true))) throw new Error('The engine does not support this KVarN combination (' + required.join(', ') + ').');
  }
  return { args, user, loop, adapter };
}

/** Apply an explicit Expert choice only to the launch copy, after user flags, GPU placement and drafting. */
export function qwen4KvarnLaunch(cfg, choice, options, baseDir = '.') {
  const { args, user, loop, adapter } = checkQwen4Kvarn(cfg, choice, options, baseDir);
  const { kv, resident, parallel } = choice;
  const replace = new Set(['--kv', '--kv-resident', '--kv-tail', '--kv-tail-tokens', '--kv-kvarn-iters', '--batch', '--parallel', '--slots', '--k', '--v']);
  // Serve supplies the adapter and plain speculation from the Loop key. Keep saved draft settings intact.
  if (loop) for (const key of [...QWEN4_ALL_LOOP_FLAGS, '--mtp', '--batch-mtp', '--spec', '--spec-min-p']) replace.add(key);
  const strip = args => groups(args).filter(g => !replace.has(flagOf(g).split('=')[0])).flat();
  const next = { ...cfg, parallel, args: [...strip(args), '--kv', kv, '--kv-resident', String(resident)] };
  if (loop) Object.assign(next, { [QWEN4_LOOP_KEY]: adapter, [QWEN4_MTP_KEY]: undefined, [QWEN4_MTP_MODE_KEY]: undefined, mtp: false, drafting: 'off' });
  if (cfg.user_args) next.user_args = strip(user);
  if (cfg.args_written) next.args_written = [...next.args];
  return next;
}
/** Per (source/format): does the engine take it today? Only a true is offered or written (every format is ready on both engines; the standalone host's crash is fixed by f-0226-q4-kvfix: qwen4_family.py KV_READY is the table, turn an entry off there and here together). */
export const QWEN4_KV_READY = Object.freeze({ 'gguf/fp16': true, 'gguf/int8': true, 'gguf/k8v4': true, 'gguf/q4_0': true, 'gguf/fp8': true, 'strata/fp16': true, 'strata/int8': true, 'strata/k8v4': true, 'strata/q4_0': true, 'strata/fp8': true });
export const QWEN4_KV_BACKENDS = Object.freeze({ fp8: Object.freeze(['cuda']) });
/** A backend whose engine has only some formats, for both sources: the Metal window stores K/V as int8 and nothing else, and --kv is ignored there (qwen4_family.py KV_BACKEND_CHOICES). */
export const QWEN4_KV_BACKEND_CHOICES = Object.freeze({ metal: Object.freeze(['int8']) });
export const QWEN4_KV_MAC_NOTE = 'On a Mac the context memory is int8 (the only format the Mac engine has).';
const kvSource = build => isQwen4GgufBuild(build) ? 'gguf' : 'strata';
const kvReady = (src, k) => QWEN4_KV_READY[`${src}/${k}`] === true;
export const qwen4KvChoices = (build, backend) => { const src = kvSource(build), be = String(backend || 'cuda').toLowerCase(); if (QWEN4_KV_BACKEND_CHOICES[be]) return [...QWEN4_KV_BACKEND_CHOICES[be]]; return QWEN4_KV_CHOICES[src].filter(k => kvReady(src, k) && (QWEN4_KV_BACKENDS[k] ?? [be]).includes(be)); };
/** int8 where the engine takes it, else fp16 (what the engine allocates without a flag): qwen4_family.kv_default. */
export const qwen4KvDefault = build => { const src = kvSource(build), word = QWEN4_KV_DEFAULT[src]; return kvReady(src, word) ? word : 'fp16'; };
export const qwen4KvPick = (build, backend, kv, auto) => { const list = qwen4KvChoices(build, backend); if (QWEN4_KV_BACKEND_CHOICES[String(backend || '').toLowerCase()]) return list[0]; return kv && list.includes(kv) ? kv : auto && list.includes(auto) ? auto : qwen4KvDefault(build); };
/** The Loop table's source of a build name: gguf for the three Unsloth quants, strata for the others. */
export const qwen4LoopSource = build => isQwen4GgufBuild(build) ? 'gguf' : 'strata';
/** Does the engine support Loop for this build on this backend (no backend means cuda; an unknown build or backend is false)? */
export const qwen4LoopReady = (build, backend, table = QWEN4_LOOP_READY) => {
  const b = String(build ?? '').toLowerCase(), be = String(backend || 'cuda').toLowerCase();
  if (['compact', 'balanced', 'ultra'].includes(b) && be === 'sycl') return QWEN4_STRATA_SYCL_READY.loop === true;
  return (['compact', 'balanced', 'ultra'].includes(b) || isQwen4GgufBuild(build)) && table[`${qwen4LoopSource(build)}/${be}`] === true;
};
/** The build name of a saved run config: from its model name (qwen4-35b-a3b-<build>), else from the model file it names (Qwen4-35B-A3B-<Build>.strata, or a .gguf trunk = UD-Q4_K_XL), else null. */
export function qwen4BuildOfConfig(config) {
  const named = /^qwen4-35b-a3b-(compact|balanced|ultra|ud-q4_k_xl|ud-iq4_xs|ud-iq3_xxs|ud-q5_k_xl|ud-q6_k_xl|ud-q8_k_xl|ud-q4_k_m|gsq-rco-iq2_s|gsq-rco-q2_k_xl|gsq-rco-iq3_xxs|gsq-rco-iq3_s|gsq-rco-iq3_xxs-abliterated|gsq-rco-iq2_s-abliterated|ukisai-gsq-rco-iq2_s|ukisai-gsq-rco-q2_k_xl|ukisai-gsq-rco-iq3_xxs|ukisai-gsq-rco-iq3_s|gsq-rco-q3_k_xxs|gsq-rco-q3_k|gsq-rco-q3_k_xl|gsq-rco-q4_k_s)$/i.exec(String(config?.model_name ?? ''));
  if (named) return { compact: 'Compact', balanced: 'Balanced', ultra: 'Ultra' }[named[1].toLowerCase()] ?? qwen4GgufBuildOf(named[1]);
  const file = String(qwen4ModelArg(config) ?? ''), strata = /Qwen4-35B-A3B-(Compact|Balanced|Ultra)\.strata$/i.exec(file);
  if (strata) return strata[1][0].toUpperCase() + strata[1].slice(1).toLowerCase();
  const trunk = /trunk40-(UD-IQ4_XS|UD-IQ3_XXS|UD-Q5_K_XL|UD-Q6_K_XL|UD-Q8_K_XL|UD-Q4_K_M|GSQ-RCO-IQ2_S|GSQ-RCO-Q2_K_XL|GSQ-RCO-IQ3_XXS|GSQ-RCO-IQ3_S|GSQ-RCO-IQ3_XXS-abliterated|GSQ-RCO-IQ2_S-abliterated|UkisAI-GSQ-RCO-IQ2_S|UkisAI-GSQ-RCO-Q2_K_XL|UkisAI-GSQ-RCO-IQ3_XXS|UkisAI-GSQ-RCO-IQ3_S|GSQ-RCO-Q3_K_XXS|GSQ-RCO-Q3_K|GSQ-RCO-Q3_K_XL|GSQ-RCO-Q4_K_S)\.gguf$/i.exec(file);       // the trunk view of a quant other than the default (qwen4_family.gguf_trunk_view)
  return /\.gguf$/i.test(file) ? (trunk ? qwen4GgufBuildOf(trunk[1]) : QWEN4_GGUF_BUILD) : null;
}
/** Loop is supported for the build and backend this run config names. */
export const qwen4LoopReadyFor = (config, table = QWEN4_LOOP_READY) => qwen4LoopReady(qwen4BuildOfConfig(config), config?.backend, table);
/** The sidecar and the picture reader are supported for the build this run config names. */
export const qwen4MtpReadyFor = (config, table = QWEN4_STRATA_READY) => qwen4MtpReady(qwen4BuildOfConfig(config), table, config?.backend);
/** AMD-ONE 0.2.33 (one engine on AMD): a .strata tier whose run config the move to the main engine converted (`--native <Tier>.gguf` and `--pack`) runs on the main `strata`, which reads pictures with the
 *  package's reader and reserves no card memory for it at start (the 0.2.33 AMD gate: code4217 read on the RX 7900 XT, RX 6700 XT, R9700 and Strix Halo; decode with pictures on = off).  A tier still on
 *  strata-q4-lite (`--model <Tier>.strata`: a card of no gated class, several requests at once, STRATA_QWEN4_ON_MAIN=0) keeps QWEN4_STRATA_VISION_BACKENDS.hip = false (the start-time reserve). */
export const qwen4MainRouteConfig = config => { const a = Array.isArray(config?.args) ? config.args.map(String) : []; return a.includes('--native') && a.includes('--pack'); };
export const qwen4VisionReadyFor = (config, table = QWEN4_STRATA_READY, engineReady = undefined) => qwen4VisionReady(qwen4BuildOfConfig(config), table, config?.backend, QWEN4_STRATA_METAL_READY, engineReady)
  || (engineReady === true && String(config?.backend ?? '').toLowerCase() === 'hip' && ['compact', 'balanced', 'ultra'].includes(String(qwen4BuildOfConfig(config) ?? '').toLowerCase()) && qwen4MainRouteConfig(config));
export const QWEN4_LOOP_COMING_LABEL = 'Loop (2 steps) - coming soon';
export const QWEN4_LOOP_COMING_NOTE = 'Coming soon: Loop (2 steps) needs engine support that is not in this release yet. It stays off for now.';
/** The Loop choice of a saved run config as the menu says it: on when the key names a file, else off. */
export const qwen4LoopChoice = config => typeof config?.[QWEN4_LOOP_KEY] === 'string' && config[QWEN4_LOOP_KEY] ? 'on' : 'off';
/** `args` without any Loop flag: --loop-adapter FILE, --loop-passes N, --loop-coda C and the bare --loop-direct-t1. */
export function withoutQwen4Loop(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === QWEN4_LOOP_FLAGS.direct) continue;
    if (list[i] === QWEN4_STRATA_LOOP_FLAGS.passes || list[i] === QWEN4_STRATA_LOOP_FLAGS.file) { if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++; continue; }
    if (list[i] === QWEN4_LOOP_FLAGS.file || list[i] === QWEN4_LOOP_FLAGS.steps || list[i] === QWEN4_LOOP_FLAGS.coda) { if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++; continue; }
    out.push(list[i]);
  }
  return out;
}
/** The args with Loop on (the four flags last, the coda by the model `model`) or off (none of them). */
/** A model file or name that is one of the owner's .strata builds (Compact, Balanced, Ultra: they run on the standalone strata-q4-lite), not the Unsloth GGUF and not unknown. */
export const qwen4StrataModel = model => { const b = qwen4BuildOfConfig({ args: ['--model', String(model ?? '')], model_name: String(model ?? '') }); return !!b && qwen4LoopSource(b) === 'strata'; };
/** A .strata tier on a Mac runs the qwen4exp `strata` (the GGUF spelling with the tier's coda), not the standalone strata-q4-lite (cuda / hip: the two flags only). */
/** Opt-in switch to run Qwen4 `.strata` tiers on the main `strata` engine on CUDA/HIP/SYCL (mirrors qwen4_family.py QWEN4_ON_MAIN_ENV and ENGINE_CAPABILITY_FLAGS["strata_on_main"]). Unset: NVIDIA and Intel always run the tiers on the main engine (one engine, owner 2026-12-14; 0 changes nothing there), AMD keeps strata-q4-lite; 1 puts an AMD tier on the main engine, 0 keeps strata-q4-lite. */
export const QWEN4_ON_MAIN_ENV = 'STRATA_QWEN4_ON_MAIN';
export const QWEN4_ON_MAIN_CAPABILITY = 'strata_on_main';
export const QWEN4_ON_MAIN_SWITCH = Object.freeze({
  id: 'qwen4_on_main',
  label: 'Use main strata engine',
  group: 'Serving',
  hint: 'Always use the main strata engine for Compact/Balanced/Ultra (sets STRATA_QWEN4_ON_MAIN=1). Only AMD needs it: on NVIDIA, Intel and Mac every tier runs on the main strata engine (one engine, 0.2.32).',
  default: 'off',
  env: Object.freeze({ [QWEN4_ON_MAIN_ENV]: '1' }),
});
/** Is the main engine on for this env / these engine capabilities?  The switch says it when it is set; with a declared capability and no switch this only says the engine CAN run it: whether a given tier does is the Control's rule (qwen4_family.main_route_default). */
export function qwen4OnMainEnabled(env = process.env, capabilities = null) {
  const raw = env?.[QWEN4_ON_MAIN_ENV];
  if (raw !== undefined && raw !== null && String(raw).trim() !== '') {
    return !['0', 'false', 'off', 'no'].includes(String(raw).trim().toLowerCase());
  }
  if (Array.isArray(capabilities)) return capabilities.map(String).includes(QWEN4_ON_MAIN_CAPABILITY);
  if (capabilities && typeof capabilities === 'object') {
    const val = capabilities[QWEN4_ON_MAIN_CAPABILITY];
    return val !== undefined && val !== null && !['', '0', 'false', 'off', 'no'].includes(String(val).trim().toLowerCase());
  }
  return false;
}
export const qwen4OnMainChoice = config => qwen4OnMainEnabled(config?.env ?? {});
export function qwen4OnMainPatch(on, prevEnv = {}) {
  const next = { ...(prevEnv ?? {}) };
  if (on) next[QWEN4_ON_MAIN_ENV] = '1';
  else delete next[QWEN4_ON_MAIN_ENV];
  return next;
}
export const qwen4StandaloneHost = (model, backend, onMain = false) => qwen4StrataModel(model) && String(backend ?? '').toLowerCase() !== 'metal' && !onMain;
export const qwen4LoopArgs = (args, path, model, backend = undefined) => path ? [...withoutQwen4Loop(args), QWEN4_LOOP_FLAGS.file, String(path), QWEN4_LOOP_FLAGS.steps, String(QWEN4_LOOP_STEPS), ...(qwen4StandaloneHost(model, backend) ? [] : [QWEN4_LOOP_FLAGS.coda, qwen4LoopCoda(model)])] : withoutQwen4Loop(args);
/** A run config with the Loop choice written: on = the key and the loop flags in "args" (the three with a value also in "user_args", so a later setup run or Load keeps them; never --loop-direct-t1), off = none of them. */
export function qwen4WithLoop(config, choice, path, ready = qwen4LoopReadyFor(config)) {
  const on = choice === 'on' && ready && !!path;
  let user = captureUserArgs(config);
  for (const flag of [QWEN4_STRATA_LOOP_FLAGS.passes, QWEN4_STRATA_LOOP_FLAGS.file, QWEN4_LOOP_FLAGS.direct]) user = setUserFlag(user, flag, null);      // the engine's own spelling (--loop N --loop-file F) and the server's flag are never the app's: Off, or On in the app's spelling, leaves none of them in "user_args"
  user = setUserFlag(user, QWEN4_LOOP_FLAGS.file, on ? path : null);
  user = setUserFlag(user, QWEN4_LOOP_FLAGS.steps, on ? QWEN4_LOOP_STEPS : null);
  const strata = qwen4StandaloneHost(qwen4ModelArg(config) ?? config?.model_name, config?.backend);      // the standalone strata-q4-lite (cuda / hip) takes the two flags only; a Mac tier runs `strata` with the coda: the engine picks the coda, the server sends loop_passes=1 for thinking off itself
  user = setUserFlag(user, QWEN4_LOOP_FLAGS.coda, on && !strata ? qwen4LoopCoda(qwen4ModelArg(config)) : null);
  const next = { ...config, args: withoutQwen4Loop(config.args) };      // never --loop-direct-t1: no engine takes it (the server bypasses the Loop for Effort Off itself)
  if (on) { next[QWEN4_LOOP_KEY] = String(path); next[QWEN4_LOOP_DIRECT_KEY] = true; } else { delete next[QWEN4_LOOP_KEY]; delete next[QWEN4_LOOP_DIRECT_KEY]; }      // the server's own option as a config key (thinking off: loop_passes=1)
  return stampedUserArgs(next, user);
}
const QWEN4_ALL_LOOP_FLAGS = Object.freeze([QWEN4_LOOP_FLAGS.file, QWEN4_LOOP_FLAGS.steps, QWEN4_LOOP_FLAGS.coda, QWEN4_LOOP_FLAGS.direct, QWEN4_STRATA_LOOP_FLAGS.passes, QWEN4_STRATA_LOOP_FLAGS.file]);
/** Does the run config carry a Loop flag, in "args" or in "user_args", in either spelling? */
export const qwen4HasLoopFlags = config => [config?.args, config?.user_args].some(list => Array.isArray(list) && list.some(a => QWEN4_ALL_LOOP_FLAGS.includes(String(a))));
/** Off is Off: a Qwen4 config whose Loop key is absent (Loop Off) and that still carries Loop flags (an older On, a setup run that put the app's own copy back, a hand edit) is written Off again: no key, no flag
 *  of either spelling in "args" or "user_args". A config with Loop on, or with no Loop flag, comes back unchanged (same object). */
export function qwen4WithoutStaleLoop(config) {
  return qwen4LoopChoice(config) === 'off' && qwen4HasLoopFlags(config) ? qwen4WithLoop(config, 'off', null) : config;
}
/** The Loop file a start can use: the path the run config names, else the file beside the model (when it is there), else null. */
export function qwen4LoopPath(config, baseDir) {
  const named = typeof config?.[QWEN4_LOOP_KEY] === 'string' && config[QWEN4_LOOP_KEY] ? config[QWEN4_LOOP_KEY] : null;
  if (named) return named;
  const model = qwen4ModelArg(config);
  if (!model) return null;
  const side = join(dirname(resolve(baseDir ?? '.', model)), QWEN4_LOOP_FILE);
  return existsSync(side) ? side : null;
}
export const QWEN4_LOOP_MISSING = 'The Loop file (147 MB) is not downloaded yet. Choose Loop (2 steps) on the Models page and press Download, then load the model.';
/** The model file a Qwen4 run config names (the engine's `--native` or `--model`), or null. */
export const qwen4ModelArg = config => {
  const list = Array.isArray(config?.args) ? config.args.map(String) : [];
  const at = list.findIndex(a => a === '--native' || a === '--model');
  return at >= 0 && at + 1 < list.length && !list[at + 1].startsWith('--') ? list[at + 1] : null;
};
/** A start of this family may wait this long for READY (seconds): the PLE table is read into memory first. */
export const QWEN4_READY_S = 900;
/** How long the engine may take to end when it is stopped (seconds, the run's --shutdown-timeout): the PLE table is released with it. */
export const QWEN4_DRAIN_S = 45;
export const isQwen4 = config => config?.arch === QWEN4_ARCH || String(config?.exe ?? '').split('/')[0] === `component:${QWEN4_COMPONENT}` || /(^|[\\/:])strata-q4-lite(\.exe)?$/i.test(String(config?.exe ?? ''));
export const isQwen4Family = family => family === QWEN4_FAMILY;
/** A loaded instance (or a model id / API model id): Qwen4-35B-A3B. */
export const isQwen4Instance = instance => instance?.arch === QWEN4_ARCH || /^qwen4-35b-a3b/i.test(String(instance?.model ?? instance?.apiModelId ?? ''));
/** Return the `--vision <shard.strata>` path from a Qwen4 run config's args, or null if absent. */
export function qwen4VisionShard(config) {
  if (!isQwen4(config) || !Array.isArray(config?.args)) return null;
  const at = config.args.indexOf('--vision');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}
/** Strip `--vision FILE` (and a picture size cap) from a Qwen4 args list: both belong to the picture reader. */
export function withoutQwen4Vision(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--vision' || list[i] === '--vision-device' || list[i] === '--vision-max-pixels') {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}
/** THE table of Qwen4's thinking levels (terminal/strata_control/qwen4_family.py EFFORTS, EFFORT_WORDS, EFFORT_CONFIG_KEY; tests/qwen4-family.test.mjs reads that file and pins the two together):
 *  four levels, never collapsed: a request carries reasoning_effort = off | low | high | xhigh as picked, the saved run config says it in the key "effort", and the chat template decides how
 *  serve passes each level (the app only sends the word; serve maps off to enable_thinking false). High is the model's own default (the template defaults to high), in the chat menu and in the saved
 *  config. The words medium and max are NEVER sent (the chat template raises on them): they are put on high and xhigh. */
export const QWEN4_EFFORTS = Object.freeze([
  Object.freeze({ id: 'off', label: 'Off' }),
  Object.freeze({ id: 'low', label: 'Low' }),
  Object.freeze({ id: 'high', label: 'High' }),
  Object.freeze({ id: 'xhigh', label: 'X-High' }),
]);
export const QWEN4_EFFORT_KEY = 'effort';
export const QWEN4_DEFAULT_EFFORT = 'high';
/** The menu's words of the chat (session preference "thinking"): Off, Low, High, X-High. */
export const QWEN4_EFFORT_MENU = Object.freeze(QWEN4_EFFORTS.map(e => e.label));
/** Any word a person, an older chat or a client may carry, as one of the four level ids (case, "x-high", "extra high", on / off / none, true / false; the levels the other models have are
 *  put on the nearest one: minimal is low, medium is high, max is xhigh). Anything unknown is the default. */
export const qwen4EffortWord = level => {
  const key = String(level ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (!key || key === 'undefined') return QWEN4_DEFAULT_EFFORT;
  if (key === 'off' || key === 'none' || key === 'false') return 'off';
  if (key === 'low' || key === 'minimal') return 'low';
  if (key === 'high' || key === 'medium' || key === 'on' || key === 'true') return 'high';
  if (key === 'xhigh' || key === 'extrahigh' || key === 'max') return 'xhigh';
  return QWEN4_DEFAULT_EFFORT;
};
/** The effort a saved Qwen4 run config says (key "effort"): one of the four ids, the default (high) when absent or unknown. */
export const qwen4EffortChoice = config => qwen4EffortWord(config?.[QWEN4_EFFORT_KEY]);
/** What saving the Effort setting writes into a run config: the level in `effort` and the plain switch beside it (setup and `strata launch` write the pair the same way). serve reads `thinking: "off"` as
 *  stronger than any `effort`, so an Effort saved as High must not leave an earlier `thinking: "off"` behind. null (the setting cleared) removes both. */
export const qwen4EffortPatch = level => level === null || level === undefined ? { [QWEN4_EFFORT_KEY]: null, thinking: null } : (word => ({ [QWEN4_EFFORT_KEY]: word, thinking: word === 'off' ? 'off' : 'on' }))(qwen4EffortWord(level));
/** Parallel requests on the .strata builds (strata-q4-lite --parallel N; mirrors qwen4_family.PARALLEL_*, the host test pins them).  0.2.27: the engine takes it (QWEN4_STRATA_READY.parallel).  The menu goes to 64, the DEFAULT is capped
 *  at 16 (a speed choice); the default is Q4-CORE's measured rule N0 = clamp(1 + floor((V - W - 0.625) / S(C)), 1, 16) (qwen4ParallelDefault).  Loop on = one request at a time. */
export const QWEN4_PARALLEL_CHOICES = Object.freeze([1, 2, 4, 8, 16, 32, 64]);
export const QWEN4_PARALLEL_MAX = 64;
export const QWEN4_PARALLEL_DEFAULT_CAP = 16;
export const QWEN4_PARALLEL_EXPERT_GIB = Object.freeze({ compact: 8.0, balanced: 18.2, ultra: 23.3 });
export const QWEN4_PARALLEL_ENGINE_FLOOR_GIB = 0.625;
export const QWEN4_PARALLEL_SLOT_BASE_GIB = 0.105;
export const QWEN4_PARALLEL_SLOT_MIN_KV_GIB = 0.078;
export const QWEN4_PARALLEL_SLOT_KV_GIB_PER_K = 0.0107;
export const QWEN4_PARALLEL_FREE_BY_CARD = Object.freeze([[12, 9.0], [24, 20.5], [48, 43.6]]);
/** Is the Parallel choice offered: a .strata tier (not the GGUF build) on NVIDIA or AMD (a Mac runs `strata`), once the engine takes the flag. */
export const qwen4ParallelOffered = (build, backend = undefined, table = QWEN4_STRATA_READY) => ['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) && String(backend ?? 'cuda').toLowerCase() !== 'metal' && table.parallel === true;
/** The card's free GiB after the trunk (qwen4_family.parallel_free_gib). */
export function qwen4ParallelFreeGib(vramGb) {
  const gb = Number(vramGb) || 0;
  if (gb <= 0) return 0;
  const pts = QWEN4_PARALLEL_FREE_BY_CARD;
  if (gb < pts[0][0]) return Math.max(0, gb - 3.0);
  for (let i = 0; i + 1 < pts.length; i++) if (gb <= pts[i + 1][0]) return pts[i][1] + (pts[i + 1][1] - pts[i][1]) * (gb - pts[i][0]) / (pts[i + 1][0] - pts[i][0]);
  return pts[pts.length - 1][1] + (gb - pts[pts.length - 1][0]) * 0.96;
}
/** S(C): the GiB one more slot takes at a planned context of ctx tokens (qwen4_family.parallel_slot_gib). */
export const qwen4ParallelSlotGib = ctx => QWEN4_PARALLEL_SLOT_BASE_GIB + Math.max(QWEN4_PARALLEL_SLOT_MIN_KV_GIB, QWEN4_PARALLEL_SLOT_KV_GIB_PER_K * ((Number(ctx) || 131072) / 1024));
/** The default number of requests for a card of vramGb at a planned context (1 while Loop is on, for a build that is not offered, an AMD card (not measured) or an unknown card). */
export function qwen4ParallelDefault(build, vramGb, ctx = undefined, loopOn = false, backend = undefined, table = QWEN4_STRATA_READY) {
  if (loopOn || !qwen4ParallelOffered(build, backend, table) || String(backend ?? 'cuda').toLowerCase() !== 'cuda') return 1;
  const w = QWEN4_PARALLEL_EXPERT_GIB[String(build ?? '').toLowerCase()], v = qwen4ParallelFreeGib(vramGb);
  if (w === undefined || !(v > 0)) return 1;
  return Math.max(1, Math.min(QWEN4_PARALLEL_DEFAULT_CAP, 1 + Math.floor((v - w - QWEN4_PARALLEL_ENGINE_FLOOR_GIB) / qwen4ParallelSlotGib(ctx))));
}
/** The run config's number of requests for a Qwen4 start: the saved `parallel` (the Settings field, the Terminal's --parallel) clamped to 1..PARALLEL_MAX where the .strata build runs slots and Loop is off; undefined (= remove the key) otherwise, so one request at a time. */
export function qwen4ParallelFor(config, table = QWEN4_STRATA_READY) {
  if (!qwen4ParallelOffered(qwen4BuildOfConfig(config), config?.backend, table) || qwen4LoopChoice(config) === 'on') return undefined;
  const n = Math.floor(Number(config?.parallel));
  return Number.isFinite(n) && n >= 1 ? Math.min(n, QWEN4_PARALLEL_MAX) : undefined;        // an explicit 1 stays (one request at a time); nothing saved = the measured default at the start
}

/** The RAM the system keeps while a Qwen4 model runs (owner rule, 0.2.26): 2 GiB for "Full performance", 20 % of the physical RAM for "Leave room for my work", the person's own RAM reserve (Settings) over both.
 *  Mirrors qwen4_family.py RAM_RESERVE_* / qwen4_ram_reserve_mib (the host test parses the Python and pins the numbers). The flag is strata-q4-lite's (cuda / hip); the qwen4exp `strata` (the UD GGUF builds, a Mac tier) has none yet. */
export const QWEN4_RAM_RESERVE_FLAG = '--ram-reserve-mib';
export const QWEN4_RAM_RESERVE_SYSTEM_MIB = 2048;
export const QWEN4_RAM_RESERVE_WORK_FRACTION = 0.2;
/** FALSE for the released engines (strata-q4-lite 0.1.74 exits 2 on `--ram-reserve-mib`; it is new in the engine head): nothing is added to any engine start. The Control (qwen4_family.engine_has) turns it on by the installed engine's version; flip this with the engines that take it. */
export const QWEN4_RAM_RESERVE_READY = Object.freeze({ strata: false });
export const QWEN4_RAM_RESERVE_WORK_HINT = 'Keeps 20% of memory free for other programs.';
export const QWEN4_RAM_RESERVE_PERFORMANCE_HINT = 'Keeps 2 GB of memory free for the system.';
export const qwen4RamReserveHint = profile => String(profile ?? '').toLowerCase() === 'performance' ? QWEN4_RAM_RESERVE_PERFORMANCE_HINT : QWEN4_RAM_RESERVE_WORK_HINT;
export function qwen4RamReserveMib(profile, ramGib, userGib = null) {
  const user = Number(userGib);
  if (userGib !== null && userGib !== undefined && Number.isFinite(user) && user > 0) return Math.round(user * 1024);
  if (String(profile ?? '').toLowerCase() === 'performance') return QWEN4_RAM_RESERVE_SYSTEM_MIB;
  const ram = Number(ramGib);
  return Number.isFinite(ram) && ram > 0 ? Math.round(ram * 1024 * QWEN4_RAM_RESERVE_WORK_FRACTION) : 0;
}
/** The args of a Qwen4 run config for a Load: `--ram-reserve-mib N` for the standalone strata-q4-lite when its engine takes the flag; the args unchanged for the qwen4exp `strata` and before the flag is ready. */
export function qwen4RamReserveArgs(config, profile, ramGib, userGib = null, ready = QWEN4_RAM_RESERVE_READY) {
  const list = (Array.isArray(config?.args) ? config.args : []).map(String);
  if (!ready?.strata || !qwen4StandaloneHost(qwen4ModelArg(config) ?? config?.model_name, config?.backend)) return list;
  const mib = qwen4RamReserveMib(profile, ramGib, userGib);
  if (!(mib > 0)) return list;
  const out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === QWEN4_RAM_RESERVE_FLAG) { if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++; continue; }
    out.push(list[i]);
  }
  return [...out, QWEN4_RAM_RESERVE_FLAG, String(mib)];
}

/** The video memory the system keeps while a Qwen4 model runs (0.2.28, the VRAM side of the Computer use choice): "Leave room for my work" keeps QWEN4_VRAM_RESERVE_WORK_MIB free for the person's other programs,
 *  "Full performance" leaves the engine's own default (640 MB; the Windows display-card rule of serve adds its 1536 on top of nothing). The person's own number (the settings field "GPU memory for other apps")
 *  wins over both. strata-q4-lite (the .strata builds, cuda / hip): `--vram-reserve MB`; the qwen4exp `strata` (the UD GGUF builds): its `--vram-reserve-mib`, whose value is raised when it is smaller; a Mac: none.
 *  Mirrors qwen4_family.py VRAM_RESERVE_WORK_MIB (the host test parses the Python and pins the number). */
export const QWEN4_VRAM_RESERVE_WORK_MIB = 2048;
export const QWEN4_VRAM_RESERVE_FLAGS = Object.freeze({ strata: '--vram-reserve', gguf: '--vram-reserve-mib' });
export const qwen4VramReserveMib = (profile, userMib = null) => {
  const user = Number(userMib);
  if (userMib !== null && userMib !== undefined && Number.isFinite(user) && user > 0) return Math.round(user);
  return String(profile ?? '').toLowerCase() === 'work' ? QWEN4_VRAM_RESERVE_WORK_MIB : 0;
};
/** The args of a Qwen4 run config for a Load with the video-memory reserve of the Computer use choice (userMib: the settings field, MiB). A flag already in the args that asks for at least as much stays. */
export function qwen4VramReserveArgs(config, profile, userMib = null) {
  const list = (Array.isArray(config?.args) ? config.args : []).map(String);
  const backend = String(config?.backend ?? '').toLowerCase();
  const mib = qwen4VramReserveMib(profile, userMib);
  if (!(mib > 0) || backend === 'metal') return list;
  const gguf = isQwen4GgufBuild(qwen4BuildOfConfig(config));
  if (!gguf && !qwen4StandaloneHost(qwen4ModelArg(config) ?? config?.model_name, backend)) return list;
  const flag = gguf ? QWEN4_VRAM_RESERVE_FLAGS.gguf : QWEN4_VRAM_RESERVE_FLAGS.strata;
  const at = list.findIndex(a => a === flag || a === '--vram-reserve' || a === '--vram-reserve-mib');
  if (at >= 0) {
    const have = Number(list[at + 1]);
    if (Number.isFinite(have) && have >= mib && !(userMib > 0)) return list;               // the config already keeps at least this much: unchanged
    const out = list.slice();
    out[at] = flag;
    out[at + 1] = String(mib);
    return out;
  }
  return [...list, flag, String(mib)];
}
