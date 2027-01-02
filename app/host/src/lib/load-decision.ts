import type { ModelReadiness } from './native';

/** A host inspection has priority over legacy settings-epoch hints.
 * Unchanged runs stay local. Missing extras need a separate action. */
export interface LoadInstalled {
  ready?: boolean;
  readiness?: ModelReadiness;
  visionPrepared?: boolean;
  settings_epoch?: { refresh?: boolean } | null;
  context?: number | null;
  images?: string | null;
  kv?: string | null;
  lowRamMode?: string | null;
  draftLayer?: boolean | null;
  q4Loop?: string | null;
  /** Control's word for a Qwen4 .strata model that runs on strata-q4-lite and that the route rule now sends to the main engine (strata_control/qwen4_move.py): `ok` = the free disk and the picture reader allow the one-time move now. */
  move?: { ok?: boolean; note?: string | null; minutes?: number; pictures_dropped?: boolean } | null;
  q4Ple?: string | null;
}
export interface LoadChoices {
  context: number;
  vision: string;
  kv: string;
  lowRam: string;
  lingMtp: string;
  q4Loop: string;
  imagesOffered: boolean;         // the selected version reads pictures at all
  picturesByLoad: boolean;        // this family can use a previously prepared projector
  isLingSelected: boolean;
  isQ4Selected: boolean;
  q4Own: boolean;                 // a Qwen4 .strata tier (it has the Loop choice)
  tunedKv?: string;
  tunedLowRam?: string;
  q4Ple?: string;                 // the word table (PLE) the page shows for a kquants build or GSQ-RCO-IQ3_S (absent elsewhere): another table than the saved one prepares again (setup fetches only the missing table)
}
/**
 * One engine (owner, 2026-12-14): the FIRST Load of a model that Control says moves to the main engine (`installed.move.ok`) is not a plain load: it answers `install` (one job with progress: the one-time move, then the
 * model runs on the main engine); the Load after it is a plain `load` again (the move is gone from the row).  A move that the disk or the engine package does not allow now (`move` present, `ok` false) leaves the model on
 * strata-q4-lite: the decision stays `load`, no job, and the page says why in one line (moveNote).
 */
export function movesToMain(installed: LoadInstalled | undefined): boolean {
  return !!installed?.move?.ok;
}
/** The one plain line the Models page shows when the move is wanted but not possible now (short disk, no picture reader): Control's own sentence, or null. */
export function moveNote(installed: LoadInstalled | undefined): string | null {
  return installed?.move && !installed.move.ok && installed.move.note ? installed.move.note : null;
}
/** The move is the ONLY reason this Load is not a plain load: nothing the person changed on the page asks for a new setup, so the move job (not the whole setup) runs and the model loads on the main engine. */
export function movesOnly(installed: LoadInstalled | undefined, c: LoadChoices): boolean {
  return movesToMain(installed) && loadsAsIs({ ...installed, move: null, readiness: undefined }, c);
}
export function loadsAsIs(installed: LoadInstalled | undefined, c: LoadChoices): boolean {
  return !!installed?.ready && (installed.readiness ? installed.readiness.action === 'load' : !installed.settings_epoch?.refresh)
    && !movesToMain(installed) && c.context === installed.context
    && (!c.imagesOffered || c.vision === 'no' || (installed.visionPrepared !== false &&
        ((!!installed.images && installed.images !== 'off') || (installed.visionPrepared === true && c.picturesByLoad && !c.isQ4Selected))))
    && (!installed.kv || c.kv === installed.kv || c.kv === c.tunedKv)
    && (c.lowRam === (installed.lowRamMode ?? 'auto') || c.lowRam === c.tunedLowRam)
    && !((c.isLingSelected || c.isQ4Selected) && c.lingMtp === 'on' && installed.draftLayer === false)
    && !(c.q4Own && c.q4Loop === 'on' && installed.q4Loop !== 'on')
    && !(c.q4Ple !== undefined && c.q4Ple !== (installed.q4Ple ?? 'default'));
}

/**
 * True when an installed model's requested changes are purely runtime configuration parameters
 * (conversation context, KV cache format, low-RAM mode, resource profile, drafter toggle, etc.)
 * that can be saved directly into the run config and applied on reload without re-preparing weight files (#12262).
 */
export function canApplyRuntimeSettings(installed: LoadInstalled | undefined, c: LoadChoices): boolean {
  return !!installed?.ready && (installed.readiness ? installed.readiness.action === 'load' : !installed.settings_epoch?.refresh)
    && !movesToMain(installed)
    && (!c.imagesOffered || c.vision === 'no' || (installed.visionPrepared !== false &&
        ((!!installed.images && installed.images !== 'off') || (installed.visionPrepared === true && c.picturesByLoad && !c.isQ4Selected))))
    && !((c.isLingSelected || c.isQ4Selected) && c.lingMtp === 'on' && installed.draftLayer === false)
    && !(c.q4Own && c.q4Loop === 'on' && installed.q4Loop !== 'on')
    && !(c.q4Ple !== undefined && c.q4Ple !== (installed.q4Ple ?? 'default'));
}
