/**
 * inclusionAI Ling-3.2-Air (104B-A7.4B, Strata's SQ-96 build) runs on its own engine program, strata-ling32 (component "strata-ling32", shape `ling32`), with the engine
 * arch `ling32`. It is the third native `.strata` family after Hy4-Flash and Inkling-2-Mini (native-strata.mjs asks for all three at once). What is different from them:
 *  - the engine places the experts itself (tier A, B or C by the PC's video memory, RAM and disk; terminal/strata_control/ling32_fit.py); there are no Flash-Next memory options;
 *  - the context memory (a latent cache of 16 KiB a token) has no K/V choice;
 *  - the draft layer is the MTP sidecar `Ling-3.2-Air-MTP.strata`, named by the run config's `ling32_mtp` (serve turns it into `--mtp FILE --spec mtp --spec-adaptive`);
 *  - thinking is OFF unless asked for (the run config's `thinking`, a request's `enable_thinking` or `reasoning_effort`: any level is on, none / off is off);
 *  - a tiered start fills its expert store before the engine says READY: the start may wait up to 30 minutes.
 */
export const LING32_ARCH = 'ling32';
export const LING32_FAMILY = 'ling-3.2-air';
/** The one build (terminal/strata_control/ling32_family.py: the only Ling file). */
export const LING32_MODELS = ['SQ-96'];
/** The run config's key for the MTP sidecar (ling32_family.MTP_CONFIG_KEY). */
export const LING32_MTP_KEY = 'ling32_mtp';
/** The run config's word next to the path (L32-TERM, ling32_family.MTP_MODE_KEY): "auto" (also when absent: the ENGINE decides at start, `--mtp-auto`) or "on" (forced, `--mtp`); no path = off. */
export const LING32_MTP_MODE_KEY = 'ling32_mtp_mode';
export const LING32_MTP_MODES = ['auto', 'on', 'off'];
/** The Draft layer choice of a saved Ling run config as the menu says it: off (the app's own switch, mtp false), on (forced) or auto. */
export const ling32MtpChoice = config => config?.mtp === false ? 'off' : (config?.mtp === true || config?.[LING32_MTP_MODE_KEY] === 'on') ? 'on' : 'auto';
/** What to write into a run config for a choice: off = the app's switch false, on = switch true and mode on, auto = neither (the engine decides). */
export const ling32MtpPatch = choice => choice === 'off' ? { mtp: false } : choice === 'on' ? { mtp: true, [LING32_MTP_MODE_KEY]: 'on' } : { mtp: null, [LING32_MTP_MODE_KEY]: null };
export const LING32_MTP_FILE = 'Ling-3.2-Air-MTP.strata';
/** A start of this family may wait this long for READY (seconds, serve/ling32_kind.py READY_WINDOW_S; Control accepts at most 1800). */
export const LING32_READY_S = 1800;
/** How long the engine may take to end when it is stopped (seconds, the run's --shutdown-timeout): it gives back about 77 GB of pinned memory, which took more than the 15 s plus the 8 s of grace the other models get
 *  (found by the real-model run: a reload after a settings change failed with "server_stop_deadline_expired" after 23 s). */
export const LING32_DRAIN_S = 90;
export const isLing32 = config => config?.arch === LING32_ARCH || /(^|[\\/:])strata-ling32(\.exe)?$/i.test(String(config?.exe ?? '')) || config?.exe === 'component:strata-ling32';
export const isLing32Family = family => family === LING32_FAMILY;
/** A loaded instance (or a model id / API model id): Ling-3.2-Air. */
export const isLing32Instance = instance => instance?.arch === LING32_ARCH || /^ling-3\.2-air/i.test(String(instance?.model ?? instance?.apiModelId ?? ''));
/** Return the `--vision <shard.strata>` path from a Ling-3.2-Air run config's args, or null if absent. */
export function ling32VisionShard(config) {
  if (!isLing32(config) || !Array.isArray(config?.args)) return null;
  const at = config.args.indexOf('--vision');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}
/** Strip `--vision FILE`, the `--vision-device auto|cpu|gpu` choice and the `--vision-max-pixels N` picture size cap (the Terminal adds it for a picture reader on the processor) from a Ling-3.2-Air args list: all of them belong to the picture reader. */
export function withoutLing32Vision(args) {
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
/** The reasoning word a Ling request carries from the menu's thinking level: Off (and nothing chosen yet) is none, every other level is "high" (the model has no levels: any level thinks). */
export const ling32EffortWord = level => {
  const key = String(level ?? 'off').toLowerCase();
  return key === 'off' || key === 'none' || key === 'undefined' || key === '' ? 'none' : 'high';
};
