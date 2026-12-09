/**
 * Tencent Hy4-Flash runs on its own engine program in two forms, and this is the one test the app's settings code asks for both:
 *  - the Strata-quantized `.strata` builds on the engine program strata-hy4 (the component "strata-hy4", arch `hy4flash`);
 *  - AngelSlim's GGUF builds (arch `hy4-flash`) on the Hy4-Flash GGUF engine built into the Strata engine of the NVIDIA CUDA 13 packages (NVIDIA only).
 * Neither takes any of the Flash-Next options the app writes for the Strata engine (--vram-reserve-mib, --pool-workers, --resident-budget-gib, --batch, --mtp <pack>, --spec ...)
 * and the engine refuses a flag it does not know. The run config says which one it is with its arch (terminal/serve/hy4_kind.py is the Python side for the `.strata` form,
 * terminal/strata_control/hy4_flash.py for the GGUF form).
 */
export const HY4_ARCH = 'hy4flash';
export const HY4_GGUF_ARCH = 'hy4-flash';
export const HY4_FAMILY = 'hy4-flash';
/** AngelSlim's GGUF builds (terminal/strata_control/hy4_gguf.py): the full build and the one with a quarter of the experts pruned (less RAM). */
export const HY4_GGUF_MODELS = ['Q4_K_M_MTP_Q8_0', 'Q4_K_M_MTP_Q8_0_Prune25'];
export const isHy4Gguf = config => config?.arch === HY4_GGUF_ARCH;
export const isHy4 = config => config?.arch === HY4_ARCH || isHy4Gguf(config) || /(^|[\\/:])strata-hy4(\.exe)?$/i.test(String(config?.exe ?? ''));
export const isHy4Family = family => family === HY4_FAMILY;
export const isHy4GgufModel = model => HY4_GGUF_MODELS.some(m => m.toLowerCase() === String(model ?? '').toLowerCase());
/** Return the picture reader file from a Hy4-Flash run config's args: `--vision <shard.strata>` (the `.strata` builds) or `--vision-shard <mmproj.gguf>` (the GGUF builds), or null if absent. */
export function hy4VisionShard(config) {
  if (!isHy4(config) || !Array.isArray(config?.args)) return null;
  const at = config.args.indexOf(isHy4Gguf(config) ? '--vision-shard' : '--vision');
  if (at < 0 || at + 1 >= config.args.length) return null;
  const val = config.args[at + 1];
  return typeof val === 'string' && val.length > 0 && !val.startsWith('--') ? val : null;
}
/** Strip the picture reader flag and its following non-flag path from a Hy4-Flash args list (`--vision` of a `.strata` build, `--vision-shard` of a GGUF build). */
export function withoutHy4Vision(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  for (let i = 0; i < list.length; i++) {
    if (list[i] === '--vision' || list[i] === '--vision-shard') {
      if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++;
      continue;
    }
    out.push(list[i]);
  }
  return out;
}
/** A Hy4-Flash GGUF start without its speculative drafter: the built-in MTP (`--mtp`, `--draft-tokens N`) or the external Dfly (`--draft dfly`, `--draft-model F`, `--draft-max N`). */
export function withoutHy4GgufDrafting(args) {
  const list = (Array.isArray(args) ? args : []).map(String), out = [];
  const takes = new Set(['--draft-tokens', '--draft', '--draft-model', '--draft-max']);
  for (let i = 0; i < list.length; i++) {
    const a = list[i];
    if (a === '--mtp') continue;
    if (takes.has(a)) { if (i + 1 < list.length && !list[i + 1].startsWith('--')) i++; continue; }
    out.push(a);
  }
  return out;
}
