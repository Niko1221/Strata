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
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { capture as captureUserArgs, setFlag as setUserFlag, stamped as stampedUserArgs } from './native-user-args.mjs';
export const QWEN4_ARCH = 'qwen4exp_q4_lite';
export const QWEN4_FAMILY = 'qwen4-35b-a3b';
export const QWEN4_COMPONENT = 'strata-q4-lite';
/** The builds (terminal/strata_control/qwen4_family.py BUILDS). */
export const QWEN4_MODELS = ['Compact', 'Balanced', 'Ultra'];
/** Unsloth's GGUF builds (owner, 2026-12-04: "all quants able to be picked"; qwen4_family.GGUF_BUILDS, the first is the default pick GGUF_BUILD), run by the same engine with the same flow for every quant. Never the recommended
 *  build, no PLE file of their own (shard 2 holds the table), the picture reader is mmproj-BF16.gguf; the host reads `--vision` and `--loop` from the args exactly as for the other builds. The model's name in a run config is
 *  qwen4-35b-a3b-ud-q4_k_xl / -ud-iq4_xs / -ud-iq3_xxs. */
export const QWEN4_GGUF_BUILDS = Object.freeze(['UD-Q4_K_XL', 'UD-IQ4_XS', 'UD-IQ3_XXS']);
export const QWEN4_GGUF_BUILD = QWEN4_GGUF_BUILDS[0];
export const QWEN4_GGUF_TITLES = Object.freeze({ 'UD-Q4_K_XL': 'UD-Q4_K_XL (Unsloth GGUF)', 'UD-IQ4_XS': 'UD-IQ4_XS (Unsloth GGUF)', 'UD-IQ3_XXS': 'UD-IQ3_XXS (Unsloth GGUF)' });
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
/** The Draft layer choice of a saved Qwen4 run config as the menu says it: off (the app's own switch, mtp false), on (forced) or auto. */
export const qwen4MtpChoice = config => config?.mtp === false ? 'off' : (config?.mtp === true || config?.[QWEN4_MTP_MODE_KEY] === 'on') ? 'on' : 'auto';
/** What to write into a run config for a choice: off = the app's switch false, on = switch true and mode on, auto = neither (the engine decides). */
export const qwen4MtpPatch = choice => choice === 'off' ? { mtp: false } : choice === 'on' ? { mtp: true, [QWEN4_MTP_MODE_KEY]: 'on' } : { mtp: null, [QWEN4_MTP_MODE_KEY]: null };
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
export const QWEN4_STRATA_READY = Object.freeze({ mtp: true, vision: false, loop: true });
/** What a .strata tier takes on a Mac (Metal): converted at install and run on `strata`, so the draft layer and pictures work; Loop is coming. Mirrors qwen4_family.py STRATA_METAL_READY (the host test pins the Python, this and src/lib/qwen4.ts). */
export const QWEN4_STRATA_METAL_READY = Object.freeze({ mtp: true, vision: true, loop: true });
/** The draft layer / pictures for a build on a backend: the GGUF build yes everywhere; a .strata tier by the standalone host's table (QWEN4_STRATA_READY), or on Metal by QWEN4_STRATA_METAL_READY. */
const qwen4StrataTable = (backend, table, metalTable) => String(backend ?? '').toLowerCase() === 'metal' ? metalTable : table;
export const qwen4MtpReady = (build, table = QWEN4_STRATA_READY, backend = undefined, metalTable = QWEN4_STRATA_METAL_READY) => isQwen4GgufBuild(build) ? true : ['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) && qwen4StrataTable(backend, table, metalTable).mtp === true;
export const qwen4VisionReady = (build, table = QWEN4_STRATA_READY, backend = undefined, metalTable = QWEN4_STRATA_METAL_READY) => isQwen4GgufBuild(build) ? true : ['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) && qwen4StrataTable(backend, table, metalTable).vision === true;
export const QWEN4_STRATA_COMING_LABEL = 'Draft layer (MTP) - coming with the engine';
export const QWEN4_STRATA_COMING_NOTE = 'Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now.';
/** The K/V cache format (mirrors qwen4_family.py KV_CHOICES / KV_DEFAULT / KV_READY / KV_BACKENDS and src/lib/qwen4.ts; the host test pins the three): which formats a build takes and which it starts with. */
export const QWEN4_KV_CHOICES = Object.freeze({ gguf: Object.freeze(['int8', 'fp16', 'k8v4', 'fp8', 'q4_0']), strata: Object.freeze(['int8', 'fp16', 'k8v4', 'fp8', 'q4_0']) });
export const QWEN4_KV_DEFAULT = Object.freeze({ gguf: 'int8', strata: 'int8' });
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
export const qwen4LoopReady = (build, backend, table = QWEN4_LOOP_READY) => (['compact', 'balanced', 'ultra'].includes(String(build ?? '').toLowerCase()) || isQwen4GgufBuild(build)) && table[`${qwen4LoopSource(build)}/${String(backend || 'cuda').toLowerCase()}`] === true;
/** The build name of a saved run config: from its model name (qwen4-35b-a3b-<build>), else from the model file it names (Qwen4-35B-A3B-<Build>.strata, or a .gguf trunk = UD-Q4_K_XL), else null. */
export function qwen4BuildOfConfig(config) {
  const named = /^qwen4-35b-a3b-(compact|balanced|ultra|ud-q4_k_xl|ud-iq4_xs|ud-iq3_xxs)$/i.exec(String(config?.model_name ?? ''));
  if (named) return { compact: 'Compact', balanced: 'Balanced', ultra: 'Ultra' }[named[1].toLowerCase()] ?? qwen4GgufBuildOf(named[1]);
  const file = String(qwen4ModelArg(config) ?? ''), strata = /Qwen4-35B-A3B-(Compact|Balanced|Ultra)\.strata$/i.exec(file);
  if (strata) return strata[1][0].toUpperCase() + strata[1].slice(1).toLowerCase();
  const trunk = /trunk40-(UD-IQ4_XS|UD-IQ3_XXS)\.gguf$/i.exec(file);       // the trunk view of a quant other than the default (qwen4_family.gguf_trunk_view)
  return /\.gguf$/i.test(file) ? (trunk ? qwen4GgufBuildOf(trunk[1]) : QWEN4_GGUF_BUILD) : null;
}
/** Loop is supported for the build and backend this run config names. */
export const qwen4LoopReadyFor = (config, table = QWEN4_LOOP_READY) => qwen4LoopReady(qwen4BuildOfConfig(config), config?.backend, table);
/** The sidecar and the picture reader are supported for the build this run config names. */
export const qwen4MtpReadyFor = (config, table = QWEN4_STRATA_READY) => qwen4MtpReady(qwen4BuildOfConfig(config), table, config?.backend);
export const qwen4VisionReadyFor = (config, table = QWEN4_STRATA_READY) => qwen4VisionReady(qwen4BuildOfConfig(config), table, config?.backend);
/** The engine of this run config takes a bare `--vision` and reads pictures with the config's "vision" section (strata-vision with the mmproj), as for Flash-Next: the GGUF builds
 *  (qwen4_family.gguf_engine_args, the `strata` program's `--vision` is a switch) and a .strata tier on a Mac (metal_engine_args). Only the standalone strata-q4-lite takes `--vision FILE`. */
export const qwen4VisionInSection = config => isQwen4(config) && (isQwen4GgufBuild(qwen4BuildOfConfig(config)) || String(config?.backend ?? '').toLowerCase() === 'metal');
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
export const qwen4StandaloneHost = (model, backend) => qwen4StrataModel(model) && String(backend ?? '').toLowerCase() !== 'metal';
export const qwen4LoopArgs = (args, path, model, backend = undefined) => path ? [...withoutQwen4Loop(args), QWEN4_LOOP_FLAGS.file, String(path), QWEN4_LOOP_FLAGS.steps, String(QWEN4_LOOP_STEPS), ...(qwen4StandaloneHost(model, backend) ? [] : [QWEN4_LOOP_FLAGS.coda, qwen4LoopCoda(model)])] : withoutQwen4Loop(args);
/** A run config with the Loop choice written: on = the key and the loop flags in "args" (the three with a value also in "user_args", so a later setup run or Load keeps them; never --loop-direct-t1), off = none of them. */
export function qwen4WithLoop(config, choice, path, ready = qwen4LoopReadyFor(config)) {
  const on = choice === 'on' && ready && !!path;
  let user = setUserFlag(captureUserArgs(config), QWEN4_LOOP_FLAGS.file, on ? path : null);
  user = setUserFlag(user, QWEN4_LOOP_FLAGS.steps, on ? QWEN4_LOOP_STEPS : null);
  const strata = qwen4StandaloneHost(qwen4ModelArg(config) ?? config?.model_name, config?.backend);      // the standalone strata-q4-lite (cuda / hip) takes the two flags only; a Mac tier runs `strata` with the coda: the engine picks the coda, the server sends loop_passes=1 for thinking off itself
  user = setUserFlag(user, QWEN4_LOOP_FLAGS.coda, on && !strata ? qwen4LoopCoda(qwen4ModelArg(config)) : null);
  const next = { ...config, args: withoutQwen4Loop(config.args) };      // never --loop-direct-t1: no engine takes it (the server bypasses the Loop for Effort Off itself)
  if (on) { next[QWEN4_LOOP_KEY] = String(path); next[QWEN4_LOOP_DIRECT_KEY] = true; } else { delete next[QWEN4_LOOP_KEY]; delete next[QWEN4_LOOP_DIRECT_KEY]; }      // the server's own option as a config key (thinking off: loop_passes=1)
  return stampedUserArgs(next, user);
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
