/** The NemoChonk expert placement, in the app's words. The engine (engine/src/nemochonk/nemochonk_main.cpp) takes
 *  --vram-experts N, --reserve-mib M, --ram-budget M, --nvme-dir DIR and --print-placement; the shared knapsack
 *  planner (engine/src/plan/knapsack_profile.cpp) saves its placement profile as knapsack_profile.bin beside the
 *  model on the first load and reads it back later (STRATA_KNAPSACK_REFRESH=1 computes it again).
 *  Pure (no React, no files): the host test reads the same lines the component shows. */
export const NEMOCHONK_FAMILY = 'nemochonk';
export const KNAPSACK_PROFILE_FILE = 'knapsack_profile.bin';
export const KNAPSACK_REFRESH_ENV = 'STRATA_KNAPSACK_REFRESH';
/** The engine options of a NemoChonk start, in the engine's own order. */
export const PLACEMENT_FLAGS = ['--vram-experts', '--reserve-mib', '--ram-budget', '--nvme-dir', '--print-placement'] as const;

export interface MoePlacementInput {
  family?: string | null;
  engineUsable?: boolean | null;
  profilePresent?: boolean | null;    // whether knapsack_profile.bin is beside the model; null: the app cannot look
  refresh?: boolean;                  // STRATA_KNAPSACK_REFRESH is set for this start
  flags?: readonly string[] | null;    // the placement options the start passes, as the engine words them
}

export interface MoePlacementSummary { title: string; lines: string[] }

/** The placement card of the NemoChonk family, or null: another family, or no local engine to run it. */
export function moePlacementSummary(input: MoePlacementInput): MoePlacementSummary | null {
  if (input.family !== NEMOCHONK_FAMILY || input.engineUsable !== true) return null;
  const lines: string[] = [];
  const flags = (input.flags ?? []).map(String).filter(Boolean);
  if (flags.length) lines.push(`This start passes: ${flags.join(' ')}`);
  lines.push('Experts go to the graphics card first, then RAM, then an NVMe folder, then the CPU lane: --vram-experts, --reserve-mib, --ram-budget and --nvme-dir set each budget.');
  if (input.refresh) lines.push(`The placement profile is computed again on this load (${KNAPSACK_REFRESH_ENV}=1).`);
  else if (input.profilePresent === true) lines.push(`Reusing the saved placement profile (${KNAPSACK_PROFILE_FILE} beside the model).`);
  else if (input.profilePresent === false) lines.push(`The first load computes the placement profile once and saves it as ${KNAPSACK_PROFILE_FILE} beside the model; later loads reuse it.`);
  else lines.push(`The first load computes the placement profile once and saves it as ${KNAPSACK_PROFILE_FILE} beside the model; later loads reuse it (${KNAPSACK_REFRESH_ENV}=1 computes it again).`);
  return { title: 'NemoChonk experts', lines };
}

/** The placement options in an argument list (a run config's args or user_args), as the engine words them:
 *  `--vram-experts 12 --nvme-dir D:/a --print-placement`. */
export function placementFlagWords(args: readonly string[] | null | undefined): string[] {
  const list = (args ?? []).map(String);
  const out: string[] = [];
  for (let i = 0; i < list.length; i += 1) {
    const flag = list[i];
    if (!(PLACEMENT_FLAGS as readonly string[]).includes(flag)) continue;
    if (flag === '--print-placement') { out.push(flag); continue; }
    const value = list[i + 1];
    if (value !== undefined && !value.startsWith('--')) { out.push(`${flag} ${value}`); i += 1; }
    else out.push(flag);
  }
  return out;
}

/** Whether a local engine can run NemoChonk here: its catalog row is available, a NemoChonk model is installed
 *  (it needed one), or the Strata engine itself is usable (its main entry carries the family). */
export function localEnginePresent(input: { catalogAvailable?: boolean | null; installedModel?: boolean; engineUsable?: boolean | null }): boolean {
  return input.catalogAvailable === true || input.installedModel === true || input.engineUsable === true;
}
